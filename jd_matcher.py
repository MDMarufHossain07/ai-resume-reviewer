"""
Job Description Matcher
- Chunks a job description into individual requirements/responsibilities
- Embeds them into a temporary, in-memory ChromaDB collection (ephemeral --
  unlike the best-practices knowledge base, a JD is only relevant for the
  current session, so we don't want old JDs persisting on disk and
  polluting future runs)
- Given resume text, retrieves which JD requirements it best matches,
  along with distance scores so we can judge what a "good match" looks like
  before hard-coding any gap-detection threshold
"""

import re
import chromadb
from chromadb.utils import embedding_functions

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-en-v1.5"
)

# Common closing-boilerplate phrases found in real job postings that aren't
# actual requirements -- e.g. equal-opportunity encouragement lines like
# "you don't meet all the requirements but still think this is a fit?"
BOILERPLATE_PHRASES = [
    "don't meet all the requirements",
    "do not meet all the requirements",
    "look forward to receiving your application",
    "look forward to your application",
    "we look forward to hearing from you",
    "equal opportunity employer",
]


def _is_boilerplate(chunk: str) -> bool:
    lower = chunk.lower()
    return any(phrase in lower for phrase in BOILERPLATE_PHRASES)

# --- Generic placeholder JD for testing (swap for a real posting later) ---
SAMPLE_JD = """
Data Engineer

Responsibilities:
- Design, build, and maintain scalable ETL/ELT pipelines using Python and SQL.
- Develop and optimize data models within a cloud-based data warehouse.
- Collaborate with data analysts and data scientists to ensure data quality and availability.
- Implement data validation and monitoring to catch pipeline failures early.
- Work with orchestration tools such as Airflow to schedule and manage workflows.
- Optimize query performance and troubleshoot bottlenecks in large-scale datasets.
- Document data pipelines and maintain data lineage for auditability.

Requirements:
- 3+ years of experience in a data engineering or similar role.
- Strong proficiency in Python and SQL.
- Experience with cloud platforms such as AWS, Azure, or GCP.
- Familiarity with distributed data processing frameworks (e.g. Spark).
- Experience with workflow orchestration tools (e.g. Airflow, Dagster).
- Understanding of data warehousing concepts and dimensional modeling.
- Strong communication skills and ability to work cross-functionally.
"""


HEADER_LINES = {
    "full job description", "job description", "overview", "about the role",
    "responsibilities", "requirements", "qualifications", "about us",
    "what you'll do", "what we're looking for", "who you are",
    "here you will especially", "tasks", "profile", "your tasks", "your profile",
}

# Common abbreviations whose periods would otherwise be mistaken for
# sentence-ending punctuation by the splitter below
_ABBREVIATIONS = ["e.g.", "i.e.", "etc.", "vs.", "approx."]


def chunk_job_description(jd_text: str) -> list[str]:
    """
    Splits a JD into individual requirement/responsibility chunks.
    Handles bullet markers (-, *, •) and filters out header/intro lines
    (e.g. 'Full job description', 'Overview', 'Responsibilities:').

    Real job postings often mix clean bullet lists with prose paragraphs
    (an "Overview" blurb, for example). A whole paragraph on one line would
    otherwise become a single giant "requirement" that's really several
    unrelated claims mashed together -- so any chunk containing multiple
    sentences gets split into individual sentences, giving more atomic,
    judgeable requirement statements.
    """
    lines = jd_text.split("\n")
    raw_chunks = []
    for line in lines:
        stripped = line.strip()
        stripped = re.sub(r"^[-*•]\s*", "", stripped)

        if not stripped:
            continue
        if stripped.lower().strip(":") in HEADER_LINES:
            continue
        if len(stripped) < 20 or stripped.endswith(":"):
            continue
        raw_chunks.append(stripped)

    # Split any multi-sentence chunk into individual sentences. Abbreviations
    # like "e.g." are protected first so their periods aren't mistaken for
    # sentence boundaries (otherwise "platforms, e.g. Databricks, Snowflake"
    # gets incorrectly split into two fragments at "e.g.").
    chunks = []
    for chunk in raw_chunks:
        protected = chunk
        for abbr in _ABBREVIATIONS:
            protected = protected.replace(abbr, abbr.replace(".", "\u0000"))

        sentences = re.split(r"(?<=[.!?])\s+", protected)
        for sentence in sentences:
            sentence = sentence.replace("\u0000", ".").strip()
            if len(sentence) >= 20 and not _is_boilerplate(sentence):
                chunks.append(sentence)

    return chunks


def build_jd_collection(jd_chunks: list[str]):
    """
    Creates a fresh, in-memory (ephemeral) ChromaDB collection for this JD.
    Ephemeral = not saved to disk, gone when the process ends -- appropriate
    since each analysis request may involve a different job description.
    """
    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(
        name="job_description",
        embedding_function=embedding_fn,
    )
    collection.add(
        ids=[f"jd_{i}" for i in range(len(jd_chunks))],
        documents=jd_chunks,
    )
    return collection


def query_jd_matches(resume_text: str, collection, k: int = 3):
    """
    Given a piece of resume text, returns the top-k most relevant JD
    requirements along with their distance scores (lower = more similar).
    """
    results = collection.query(query_texts=[resume_text], n_results=k)
    matches = list(zip(results["documents"][0], results["distances"][0]))
    return matches


def build_resume_collection(resume_bullets: list[str]):
    """
    Same idea as build_jd_collection, but for resume bullets -- an ephemeral
    collection we can query JD requirements against, to find which
    requirements have NO good match anywhere in the resume (i.e. gaps).
    """
    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(
        name="resume_bullets",
        embedding_function=embedding_fn,
    )
    collection.add(
        ids=[f"resume_{i}" for i in range(len(resume_bullets))],
        documents=resume_bullets,
    )
    return collection


# Empirically chosen based on observed distances: strong/partial matches sit
# below ~0.35, unrelated content sits at ~0.42+. This threshold will likely
# need retuning once tested against more real resumes and JDs -- treat it
# as a starting point, not a fixed constant.
GAP_THRESHOLD = 0.38


def find_resume_gaps(jd_chunks: list[str], resume_bullets: list[str], threshold: float = GAP_THRESHOLD):
    """
    For each JD requirement, finds its single best-matching resume bullet.
    If even the best match exceeds the distance threshold, the requirement
    is flagged as a gap -- nothing in the resume adequately addresses it.
    """
    resume_collection = build_resume_collection(resume_bullets)
    gaps = []
    addressed = []

    for jd_chunk in jd_chunks:
        result = resume_collection.query(query_texts=[jd_chunk], n_results=1)
        best_doc = result["documents"][0][0]
        best_distance = result["distances"][0][0]

        if best_distance > threshold:
            gaps.append({"requirement": jd_chunk, "best_distance": best_distance, "closest_resume_bullet": best_doc})
        else:
            addressed.append({"requirement": jd_chunk, "best_distance": best_distance, "matched_bullet": best_doc})

    return {"addressed": addressed, "gaps": gaps}


def retrieve_requirement_candidates(jd_chunks: list[str], resume_bullets: list[str], k: int = 2):
    """
    For each JD requirement, retrieves the top-k most plausible resume
    bullets (by embedding similarity) -- but does NOT decide whether the
    requirement is actually addressed. That judgment is deliberately left
    to the LLM, since embedding distance alone can't reliably distinguish
    "same general topic" from "this specific requirement is genuinely
    demonstrated" (e.g. a bullet about ETL pipelines sits close to almost
    any data-engineering requirement in embedding space, even ones it
    doesn't actually fulfill).
    """
    resume_collection = build_resume_collection(resume_bullets)
    results = []

    for jd_chunk in jd_chunks:
        result = resume_collection.query(query_texts=[jd_chunk], n_results=k)
        candidates = list(zip(result["documents"][0], result["distances"][0]))
        results.append({"requirement": jd_chunk, "candidates": candidates})

    return results


if __name__ == "__main__":
    jd_chunks = chunk_job_description(SAMPLE_JD)
    print(f"--- Parsed {len(jd_chunks)} JD requirement chunks ---")
    for i, chunk in enumerate(jd_chunks, 1):
        print(f"[{i}] {chunk}")

    collection = build_jd_collection(jd_chunks)

    test_bullets = [
        "Built and maintained ETL pipelines in Python and SQL, processing over 2TB of data daily.",
        "Used Tableau to create dashboards for executive reporting.",
        "Managed a team of 5 customer service representatives.",
    ]

    for bullet in test_bullets:
        print(f"\n=== Resume bullet: '{bullet}' ===")
        matches = query_jd_matches(bullet, collection, k=3)
        for doc, distance in matches:
            print(f"  distance={distance:.4f} | {doc}")

    print("\n\n--- Retrieved candidates per requirement (for LLM to judge) ---")
    candidate_results = retrieve_requirement_candidates(jd_chunks, test_bullets, k=2)

    for item in candidate_results:
        print(f"\nRequirement: {item['requirement']}")
        for doc, distance in item["candidates"]:
            print(f"  [{distance:.4f}] {doc}")
