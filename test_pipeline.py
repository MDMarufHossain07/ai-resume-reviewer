"""
Tests for the LangGraph pipeline (pipeline.py).

The LLM calls are replaced with fakes, so these tests run without Ollama
and check only the graph wiring: that every route through the rewrite graph
(accept, correct-then-accept, correct-then-fallback, unparseable correction)
and the analysis graph (with / without a job description) does what it
should.

Run with:  pytest test_pipeline.py -v
"""

import json

import pytest

import pipeline
from llm_engine import BulletRewrite, RequirementJudgment

ORIGINAL = "Was responsible for managing the weekly sales reports."
CLEAN = "Managed the weekly sales reports."  # passes verify_rewrite
FABRICATED = "Managed the weekly sales reports, cutting errors by 40%."  # invents a number
SNIPPETS = ["Start bullets with a strong action verb."]


def _rewrite(improved: str) -> BulletRewrite:
    return BulletRewrite(original=ORIGINAL, improved=improved, applied_advice="advice", reasoning="why")


@pytest.fixture
def calls():
    """Records how many times each fake LLM step was called."""
    return {"generate": 0, "correct": 0}


def _patch_llm(monkeypatch, calls, first: str, corrected: str | None = None, correction_raises: bool = False):
    def fake_generate(original, snippets):
        calls["generate"] += 1
        return _rewrite(first)

    def fake_correct(original, previous_improved, violations, snippets):
        calls["correct"] += 1
        assert violations, "correction should only run when there are violations"
        if correction_raises:
            raise json.JSONDecodeError("bad json", "", 0)
        return _rewrite(corrected)

    monkeypatch.setattr(pipeline, "_rewrite_bullet_once", fake_generate)
    monkeypatch.setattr(pipeline, "correct_rewrite", fake_correct)


# --- Rewrite graph ---
def test_clean_rewrite_is_accepted_without_correction(monkeypatch, calls):
    _patch_llm(monkeypatch, calls, first=CLEAN)
    result = pipeline.rewrite_bullet(ORIGINAL, SNIPPETS)
    assert result.improved == CLEAN
    assert calls == {"generate": 1, "correct": 0}


def test_failed_rewrite_is_corrected_then_accepted(monkeypatch, calls):
    _patch_llm(monkeypatch, calls, first=FABRICATED, corrected=CLEAN)
    result = pipeline.rewrite_bullet(ORIGINAL, SNIPPETS)
    assert result.improved == CLEAN
    assert calls == {"generate": 1, "correct": 1}


def test_correction_that_still_fails_falls_back_to_original(monkeypatch, calls):
    _patch_llm(monkeypatch, calls, first=FABRICATED, corrected=FABRICATED)
    result = pipeline.rewrite_bullet(ORIGINAL, SNIPPETS)
    assert result.improved == ORIGINAL
    assert "after retry" in result.applied_advice
    assert result.reasoning.startswith("Remaining issues:")
    assert "40%" in result.reasoning
    assert calls == {"generate": 1, "correct": pipeline.MAX_CORRECTIONS}


def test_unparseable_correction_falls_back_to_original(monkeypatch, calls):
    _patch_llm(monkeypatch, calls, first=FABRICATED, correction_raises=True)
    result = pipeline.rewrite_bullet(ORIGINAL, SNIPPETS)
    assert result.improved == ORIGINAL
    assert result.applied_advice == "Automatic rewrite could not be safely verified; showing original unchanged."
    assert result.reasoning.startswith("Verification failed:")
    assert calls == {"generate": 1, "correct": 1}


def test_no_corrections_allowed_goes_straight_to_fallback(monkeypatch, calls):
    monkeypatch.setattr(pipeline, "MAX_CORRECTIONS", 0)
    _patch_llm(monkeypatch, calls, first=FABRICATED)
    result = pipeline.rewrite_bullet(ORIGINAL, SNIPPETS)
    assert result.improved == ORIGINAL
    assert calls == {"generate": 1, "correct": 0}


# --- Analysis graph ---
WEAK = "Was responsible for helping with reports."
STRONG = "Built ETL pipelines in Python and SQL processing 2TB of data daily."


@pytest.fixture
def fake_analysis(monkeypatch):
    """Replaces retrieval + LLM steps in the analysis graph; records what ran."""
    ran = []

    def fake_retrieve(jd_chunks, resume_bullets, k=2):
        ran.append("retrieve")
        return [{"requirement": c, "candidates": []} for c in jd_chunks]

    def fake_judge(candidates):
        ran.append("judge")
        matches = ["yes", "partial", "no"]
        return [
            RequirementJudgment(requirement=c["requirement"], match=matches[i % 3])
            for i, c in enumerate(candidates)
        ]

    def fake_rewrite(bullet, snippets):
        ran.append("rewrite")
        return BulletRewrite(original=bullet, improved=bullet + " (rewritten)")

    monkeypatch.setattr(pipeline, "retrieve_requirement_candidates", fake_retrieve)
    monkeypatch.setattr(pipeline, "judge_all_requirements", fake_judge)
    monkeypatch.setattr(pipeline, "rewrite_bullet", fake_rewrite)
    monkeypatch.setattr(pipeline, "query_best_practices", lambda text, k=3: ["tip"] * k)
    return ran


def test_analysis_without_jd_skips_requirement_judgment(fake_analysis):
    result = pipeline.run_analysis([WEAK, STRONG], job_description=None)
    assert "judge" not in fake_analysis
    assert result["requirement_judgments"] is None
    assert result["summary"]["resume_fit_score"] == result["summary"]["bullet_quality_score"] == 50
    assert "requirement_match_score" not in result["summary"]


def test_analysis_only_rewrites_weak_bullets(fake_analysis):
    result = pipeline.run_analysis([WEAK, STRONG])
    rewrites = result["bullet_rewrites"]
    assert fake_analysis.count("rewrite") == 1
    assert rewrites[0].improved == WEAK + " (rewritten)"
    assert rewrites[1].improved == STRONG
    assert rewrites[1].applied_advice == "Already strong -- no rewrite needed."


def test_analysis_with_jd_judges_requirements_and_scores(monkeypatch, fake_analysis):
    monkeypatch.setattr(pipeline, "chunk_job_description", lambda jd: ["Req A", "Req B", "Req C"])
    result = pipeline.run_analysis([WEAK, STRONG], job_description="some JD")
    assert fake_analysis.index("judge") < fake_analysis.index("rewrite")
    summary = result["summary"]
    assert (summary["requirements_yes"], summary["requirements_partial"], summary["requirements_no"]) == (1, 1, 1)
    assert summary["requirement_match_score"] == 50  # (1 + 0.5) / 3
    assert summary["resume_fit_score"] == 50  # (50 + 50) / 2


def test_analysis_with_unparseable_jd_raises(monkeypatch, fake_analysis):
    monkeypatch.setattr(pipeline, "chunk_job_description", lambda jd: [])
    with pytest.raises(pipeline.NoRequirementsError):
        pipeline.run_analysis([WEAK], job_description="nothing useful")
    assert fake_analysis == []


def test_best_practices_retriever_returns_documents(monkeypatch):
    monkeypatch.setattr(pipeline, "query_best_practices", lambda text, k=3: [f"tip {i}" for i in range(k)])
    docs = pipeline.BestPracticesRetriever(k=2).invoke("any bullet")
    assert [d.page_content for d in docs] == ["tip 0", "tip 1"]
