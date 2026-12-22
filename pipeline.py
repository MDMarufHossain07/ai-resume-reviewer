"""
Pipeline orchestration with LangGraph.

Two graphs live here:

1. REWRITE GRAPH -- rewrites one resume bullet, with the hallucination
   guardrail as explicit graph structure rather than nested if-statements:

       START -> generate -> verify --(clean)----------------------> accept -> END
                              |  ^
                              |  +---- correct <--(violations, retries left)
                              +--(violations, no retries left / correction unparseable)--> fallback -> END

   verify_rewrite() is deterministic (no LLM), so a rewrite only reaches the
   user if it passes that check; otherwise the user gets the original bullet
   back with an explanation.

2. ANALYSIS GRAPH -- the full /analyze flow:

       START --(job description given?)--> chunk_jd -> retrieve_candidates -> judge_requirements --+
             |                                                                                      v
             +--(no job description)--------------------------------------------------------> rewrite_bullets -> summarize -> END

Why LangGraph instead of plain functions: each step is a node with typed
state, every branch (including every failure path) is a named edge you can
test in isolation, and the graph can be printed as a diagram -- run
`python pipeline.py` to see both.

LangChain is used only where it adds a standard interface: ChatOllama for
the model (see llm_engine.py) and a BaseRetriever for the best-practices
knowledge base (below).
"""

import json
import logging
from typing import Literal, TypedDict

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from jd_matcher import chunk_job_description, retrieve_requirement_candidates
from knowledge_base import query_best_practices
from llm_engine import (
    BulletRewrite,
    RequirementJudgment,
    _rewrite_bullet_once,
    correct_rewrite,
    fallback_rewrite,
    judge_all_requirements,
    verify_rewrite,
)
from resume_parser import is_weak_bullet

logger = logging.getLogger(__name__)

# How many targeted correction attempts a rewrite gets after failing
# verification, before falling back to the original bullet.
MAX_CORRECTIONS = 1


# --- LangChain retriever over the best-practices knowledge base ---
class BestPracticesRetriever(BaseRetriever):
    """
    Exposes the ChromaDB best-practices collection (knowledge_base.py) as a
    standard LangChain retriever. It delegates to query_best_practices(), so
    the embedding model, collection and distance metric are exactly the ones
    the knowledge base was built with.
    """

    k: int = 3

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [Document(page_content=text) for text in query_best_practices(query, k=self.k)]


best_practices_retriever = BestPracticesRetriever(k=3)


# =====================================================================
# 1. Rewrite graph
# =====================================================================
class RewriteState(TypedDict, total=False):
    original: str
    snippets: list[str]
    candidate: BulletRewrite  # latest rewrite produced by the model
    violations: list[str]  # verify_rewrite() result for `candidate`
    corrections_used: int
    correction_failed: bool  # the correction response couldn't be parsed
    result: BulletRewrite  # final output


def _generate(state: RewriteState) -> RewriteState:
    candidate = _rewrite_bullet_once(state["original"], state["snippets"])
    return {"candidate": candidate, "corrections_used": 0, "correction_failed": False}


def _verify(state: RewriteState) -> RewriteState:
    violations = verify_rewrite(state["original"], state["candidate"].improved)
    if violations:
        logger.warning(f"rewrite graph: rewrite failed content check: {violations}")
        logger.debug(f"rewrite graph: rejected rewrite was: {state['candidate'].improved}")
    return {"violations": violations}


def _route_after_verify(state: RewriteState) -> Literal["accept", "correct", "fallback"]:
    if not state["violations"]:
        return "accept"
    if state["corrections_used"] < MAX_CORRECTIONS:
        return "correct"
    return "fallback"


def _correct(state: RewriteState) -> RewriteState:
    try:
        candidate = correct_rewrite(
            state["original"],
            state["candidate"].improved,
            state["violations"],
            state["snippets"],
        )
    except (json.JSONDecodeError, ValidationError) as e:
        logger.error(f"rewrite graph: correction attempt failed to parse ({e}); falling back to original bullet")
        return {"correction_failed": True, "corrections_used": state["corrections_used"] + 1}
    return {"candidate": candidate, "corrections_used": state["corrections_used"] + 1}


def _route_after_correct(state: RewriteState) -> Literal["verify", "fallback"]:
    return "fallback" if state.get("correction_failed") else "verify"


def _accept(state: RewriteState) -> RewriteState:
    return {"result": state["candidate"]}


def _fallback(state: RewriteState) -> RewriteState:
    violations_text = "; ".join(state["violations"])
    if state.get("correction_failed") or state["corrections_used"] == 0:
        result = fallback_rewrite(
            state["original"],
            applied_advice="Automatic rewrite could not be safely verified; showing original unchanged.",
            reasoning=f"Verification failed: {violations_text}",
        )
    else:
        logger.error(
            f"rewrite graph: correction still has violations ({state['violations']}); falling back to original bullet"
        )
        result = fallback_rewrite(
            state["original"],
            applied_advice="Automatic rewrite could not be safely verified after retry; showing original unchanged.",
            reasoning=f"Remaining issues: {violations_text}",
        )
    return {"result": result}


def build_rewrite_graph():
    graph = StateGraph(RewriteState)
    graph.add_node("generate", _generate)
    graph.add_node("verify", _verify)
    graph.add_node("correct", _correct)
    graph.add_node("accept", _accept)
    graph.add_node("fallback", _fallback)

    graph.add_edge(START, "generate")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges("verify", _route_after_verify, ["accept", "correct", "fallback"])
    graph.add_conditional_edges("correct", _route_after_correct, ["verify", "fallback"])
    graph.add_edge("accept", END)
    graph.add_edge("fallback", END)
    return graph.compile()


rewrite_graph = build_rewrite_graph()


def rewrite_bullet(original_bullet: str, best_practice_snippets: list[str]) -> BulletRewrite:
    """
    Public entry point for bullet rewriting: runs the rewrite graph. Returns
    either a rewrite that passed verify_rewrite(), or the original bullet
    unchanged with an explanation.
    """
    final_state = rewrite_graph.invoke({"original": original_bullet, "snippets": best_practice_snippets})
    return final_state["result"]


# =====================================================================
# 2. Analysis graph
# =====================================================================
class NoRequirementsError(ValueError):
    """Raised when a job description was given but no requirements could be parsed from it."""


class AnalysisState(TypedDict, total=False):
    resume_bullets: list[str]
    job_description: str | None
    jd_chunks: list[str]
    requirement_candidates: list[dict]
    requirement_judgments: list[RequirementJudgment] | None
    bullet_rewrites: list[BulletRewrite]
    summary: dict


def _route_start(state: AnalysisState) -> Literal["chunk_jd", "rewrite_bullets"]:
    return "chunk_jd" if state.get("job_description") else "rewrite_bullets"


def _chunk_jd(state: AnalysisState) -> AnalysisState:
    jd_chunks = chunk_job_description(state["job_description"])
    if not jd_chunks:
        raise NoRequirementsError("Could not parse any requirements from the job description.")
    return {"jd_chunks": jd_chunks}


def _retrieve_candidates(state: AnalysisState) -> AnalysisState:
    candidates = retrieve_requirement_candidates(state["jd_chunks"], state["resume_bullets"], k=2)
    return {"requirement_candidates": candidates}


def _judge_requirements(state: AnalysisState) -> AnalysisState:
    return {"requirement_judgments": judge_all_requirements(state["requirement_candidates"])}


def _rewrite_bullets(state: AnalysisState) -> AnalysisState:
    # Only send weak bullets to the (slow) LLM for rewriting. Strong bullets
    # are passed through unchanged -- this is a cheap, LLM-free filter that
    # meaningfully cuts down on the number of expensive rewrite calls for a
    # full resume, since not every bullet actually needs rewriting.
    bullet_rewrites = []
    for bullet in state["resume_bullets"]:
        if is_weak_bullet(bullet):
            snippets = [doc.page_content for doc in best_practices_retriever.invoke(bullet)]
            bullet_rewrites.append(rewrite_bullet(bullet, snippets))
        else:
            bullet_rewrites.append(
                BulletRewrite(
                    original=bullet,
                    improved=bullet,
                    applied_advice="Already strong -- no rewrite needed.",
                    reasoning="",
                )
            )
    return {"bullet_rewrites": bullet_rewrites}


def _summarize(state: AnalysisState) -> AnalysisState:
    resume_bullets = state["resume_bullets"]
    requirement_judgments = state.get("requirement_judgments")

    summary = {
        "total_bullets": len(resume_bullets),
        "bullets_rewritten": sum(1 for b in resume_bullets if is_weak_bullet(b)),
        "bullets_already_strong": sum(1 for b in resume_bullets if not is_weak_bullet(b)),
    }

    # Bullet quality component: what fraction of bullets were already strong
    bullet_quality_score = round(100 * summary["bullets_already_strong"] / summary["total_bullets"])

    if requirement_judgments:
        summary["requirements_yes"] = sum(1 for j in requirement_judgments if j.match == "yes")
        summary["requirements_partial"] = sum(1 for j in requirement_judgments if j.match == "partial")
        summary["requirements_no"] = sum(1 for j in requirement_judgments if j.match == "no")
        summary["total_requirements"] = len(requirement_judgments)

        # Requirement coverage component: yes=1 point, partial=0.5, no=0
        points = summary["requirements_yes"] + 0.5 * summary["requirements_partial"]
        requirement_match_score = round(100 * points / summary["total_requirements"])

        summary["requirement_match_score"] = requirement_match_score
        summary["bullet_quality_score"] = bullet_quality_score
        # Overall score blends both components equally when a JD was provided
        summary["resume_fit_score"] = round((requirement_match_score + bullet_quality_score) / 2)
    else:
        # No JD provided -- score is just the bullet quality component
        summary["bullet_quality_score"] = bullet_quality_score
        summary["resume_fit_score"] = bullet_quality_score

    return {"summary": summary}


def build_analysis_graph():
    graph = StateGraph(AnalysisState)
    graph.add_node("chunk_jd", _chunk_jd)
    graph.add_node("retrieve_candidates", _retrieve_candidates)
    graph.add_node("judge_requirements", _judge_requirements)
    graph.add_node("rewrite_bullets", _rewrite_bullets)
    graph.add_node("summarize", _summarize)

    graph.add_conditional_edges(START, _route_start, ["chunk_jd", "rewrite_bullets"])
    graph.add_edge("chunk_jd", "retrieve_candidates")
    graph.add_edge("retrieve_candidates", "judge_requirements")
    graph.add_edge("judge_requirements", "rewrite_bullets")
    graph.add_edge("rewrite_bullets", "summarize")
    graph.add_edge("summarize", END)
    return graph.compile()


analysis_graph = build_analysis_graph()


def run_analysis(resume_bullets: list[str], job_description: str | None = None) -> AnalysisState:
    """
    Runs the full analysis graph. Returns the final state, including
    requirement_judgments (None if no job description was given),
    bullet_rewrites and summary. Raises NoRequirementsError if a job
    description was given but no requirements could be parsed from it.
    """
    final_state = analysis_graph.invoke({"resume_bullets": resume_bullets, "job_description": job_description})
    final_state.setdefault("requirement_judgments", None)
    return final_state


if __name__ == "__main__":
    # Print both graphs as Mermaid diagrams (paste into https://mermaid.live
    # or a GitHub README to render them).
    print("--- Rewrite graph ---")
    print(rewrite_graph.get_graph().draw_mermaid())
    print("--- Analysis graph ---")
    print(analysis_graph.get_graph().draw_mermaid())
