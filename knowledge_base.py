"""
Knowledge Base for RAG
- A small curated corpus of resume best-practice snippets
- Embeds them with a local sentence-transformers model (BAAI/bge-small-en-v1.5)
- Stores them in a persistent ChromaDB collection
- Provides a query function to retrieve the most relevant snippets for a
  given piece of resume text (e.g. one section at a time)
"""

import chromadb
from chromadb.utils import embedding_functions

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "resume_best_practices"

# Local embedding model -- runs on CPU, no API key needed, downloads once (~130MB)
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-en-v1.5"
)

# --- The knowledge base itself ---
# Each entry: id, category (useful for filtering later), and the actual text.
# Keep each snippet focused on ONE piece of advice -- this keeps retrieval precise.
BEST_PRACTICES = [
    {
        "id": "bp_001",
        "category": "quantification",
        "text": "Resume bullets should quantify impact wherever possible. "
                "'Managed a team' is weak. 'Managed a team of 8, reducing project "
                "turnaround time by 30%' is strong because it shows scale and result.",
    },
    {
        "id": "bp_002",
        "category": "quantification",
        "text": "If a candidate cannot find a number for an achievement, they can "
                "still show scope: frequency (daily/weekly), size (budget, team, "
                "user base), or before/after comparison, instead of leaving it vague.",
    },
{
        "id": "bp_003",
        "category": "action_verbs",
        "text": "Phrases like 'was responsible for', 'responsible for', and "
                "'helped with' are weak and passive. Replace 'was responsible for "
                "managing the team' with a strong action verb instead, such as "
                "'Led', 'Managed', 'Directed', 'Built', 'Reduced', or 'Negotiated', "
                "placed at the start of the bullet.",
    },
    {
        "id": "bp_004",
        "category": "action_verbs",
        "text": "Avoid repeating the same action verb across multiple bullets in "
                "one resume (e.g. 'Managed' five times). Vary verbs to reflect the "
                "actual variety of the work performed.",
    },
    {
        "id": "bp_005",
        "category": "structure",
        "text": "The strongest resume bullets follow a 'did X, measured by Y, by "
                "doing Z' structure: the action, the quantified result, and the "
                "method or tool used to achieve it.",
    },
    {
        "id": "bp_006",
        "category": "structure",
        "text": "Resume bullets should describe outcomes and impact, not just "
                "day-to-day duties. A duty-focused bullet describes what the job "
                "was; an impact-focused bullet describes what changed because of it.",
    },
    {
        "id": "bp_007",
        "category": "ats_formatting",
        "text": "Applicant Tracking Systems (ATS) often fail to parse text inside "
                "tables, text boxes, headers/footers, or multi-column layouts. "
                "Critical information should be in the main body text, single column.",
    },
    {
        "id": "bp_008",
        "category": "ats_formatting",
        "text": "Resumes saved as images or with heavy graphical design elements "
                "(icons instead of text, creative templates) risk being unreadable "
                "by ATS software, which extracts plain text.",
    },
    {
        "id": "bp_009",
        "category": "ats_formatting",
        "text": "Standard section headings (Experience, Education, Skills) are "
                "more reliably parsed by ATS software than creative or unconventional "
                "section names.",
    },
    {
        "id": "bp_010",
        "category": "keywords",
        "text": "Resumes should mirror the exact terminology used in the job "
                "description for key skills and tools, since ATS keyword matching "
                "is often literal (e.g. 'JavaScript' vs 'JS' may not match).",
    },
    {
        "id": "bp_011",
        "category": "keywords",
        "text": "Keyword-stuffing (listing skills the candidate does not "
                "genuinely have experience with) is a common mistake that backfires "
                "in interviews when the candidate cannot speak to those skills.",
    },
    {
        "id": "bp_012",
        "category": "length",
        "text": "For candidates with under 10 years of experience, a resume "
                "should generally be one page. Two pages is acceptable for senior "
                "or highly experienced candidates, but rarely more.",
    },
    {
        "id": "bp_013",
        "category": "common_mistakes",
        "text": "A common resume mistake is listing responsibilities identically "
                "across multiple roles, which suggests no career progression. Each "
                "role's bullets should reflect growth in scope or seniority.",
    },
    {
        "id": "bp_014",
        "category": "common_mistakes",
        "text": "Including an objective statement like 'Seeking a challenging role "
                "to utilize my skills' is outdated and adds no value. A brief, "
                "specific professional summary is more effective if included at all.",
    },
    {
        "id": "bp_015",
        "category": "common_mistakes",
        "text": "Typos, inconsistent date formats, and inconsistent verb tense "
                "(mixing past and present tense within the same role) are common "
                "red flags that suggest carelessness to reviewers.",
    },
    {
        "id": "bp_016",
        "category": "skills_section",
        "text": "A skills section is most useful when it separates categories "
                "(e.g. Languages, Tools, Cloud Platforms) rather than listing "
                "everything in one undifferentiated block.",
    },
    {
        "id": "bp_017",
        "category": "skills_section",
        "text": "Listing overly generic soft skills (e.g. 'hard worker', "
                "'team player') without evidence in the experience section carries "
                "little weight; these should be demonstrated through bullets instead.",
    },
    {
        "id": "bp_018",
        "category": "tailoring",
        "text": "A resume tailored to a specific job posting should reorder or "
                "emphasize the most relevant experience first, rather than using "
                "one static resume for every application.",
    },
    {
        "id": "bp_019",
        "category": "tailoring",
        "text": "When a job description emphasizes specific tools or "
                "methodologies, a resume should surface direct experience with "
                "those exact tools near the top of the relevant section, not buried.",
    },
    {
        "id": "bp_020",
        "category": "summary_section",
        "text": "An effective professional summary (2-3 sentences) states years "
                "of experience, core specialization, and a standout achievement or "
                "differentiator, rather than restating the job title alone.",
    },
]


def get_collection():
    """Get or create the persistent ChromaDB collection for best practices."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )
    return collection


def build_knowledge_base():
    """Embed and store all BEST_PRACTICES entries. Safe to re-run (upserts)."""
    collection = get_collection()
    collection.upsert(
        ids=[entry["id"] for entry in BEST_PRACTICES],
        documents=[entry["text"] for entry in BEST_PRACTICES],
        metadatas=[{"category": entry["category"]} for entry in BEST_PRACTICES],
    )
    print(f"Knowledge base built: {len(BEST_PRACTICES)} entries in '{COLLECTION_NAME}'")


def query_best_practices(text: str, k: int = 3) -> list[str]:
    """
    Given a piece of resume text (e.g. one section), return the top-k
    most relevant best-practice snippets.
    """
    collection = get_collection()
    results = collection.query(query_texts=[text], n_results=k)
    return results["documents"][0]  # list of top-k matching snippet texts


if __name__ == "__main__":
    build_knowledge_base()

    # Quick sanity test: query with a weak, duty-focused bullet
    test_text = "Was responsible for managing the team and helping with reports."
    matches = query_best_practices(test_text, k=3)

    print(f"\n--- Test query: '{test_text}' ---")
    for i, match in enumerate(matches, 1):
        print(f"\n[{i}] {match}")
