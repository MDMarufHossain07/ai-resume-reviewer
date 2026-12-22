# AI Resume Reviewer

An AI-powered resume reviewer built with **DeepSeek-R1 + RAG**, orchestrated with **LangGraph**, running entirely locally and free — no API keys, no cloud costs, no data leaving your machine.

Upload a resume, optionally paste a job description, and get:
- A gap analysis against specific job requirements (not just keyword matching — an LLM judges whether each requirement is *genuinely* demonstrated)
- Grounded bullet-point rewrites, backed by a retrieved knowledge base of resume best practices
- A combined "Resume Fit Score"

## Why this is RAG, not just an LLM wrapper

Rather than just asking an LLM "review this resume," the system retrieves two kinds of external context before reasoning:
1. **A curated knowledge base** of resume best practices (quantification, action verbs, ATS formatting, common mistakes) — retrieved per bullet via embedding similarity, so feedback is grounded in specific, relevant advice rather than generic opinion.
2. **The job description itself**, chunked into individual requirements — retrieved against resume content to narrow down candidates before the LLM makes the final judgment call on whether each requirement is actually met.

Embedding similarity alone reliably confuses "same general topic" with "this specific requirement is demonstrated" (e.g. a bullet about generic ETL work will sit close to almost any data-engineering requirement, even ones it doesn't actually address). The LLM step exists specifically to make that judgment call with more precision than vector distance can offer alone.

## Architecture

```
                 Streamlit (UI)
                       |
                       v
                   FastAPI
                       |
        ---------------------------------
        |                               |
  Resume Parser                    RAG + LLM Engine
  (PyMuPDF + OCR                        |
   fallback, section         -----------------------
   splitting, bullet         |                     |
   extraction)          ChromaDB              DeepSeek-R1
                    (best-practices +        (via local Ollama)
                     JD requirement          - judges JD requirement
                     embeddings,               coverage (yes/partial/no)
                     BAAI/bge-small-en)       - rewrites weak bullets,
                                                grounded in retrieved advice
                                              - verified against a
                                                deterministic anti-
                                                hallucination check
```

### Pipeline orchestration (LangGraph)

The analysis flow and the rewrite guardrail are LangGraph state graphs ([pipeline.py](pipeline.py)). Every branch, including every failure path, is a named edge that is tested on its own ([test_pipeline.py](test_pipeline.py)).

**Analysis graph:** the job-description branch is skipped entirely when no JD is given.

```mermaid
graph TD;
    START([start]) -. JD given .-> chunk_jd;
    START -. no JD .-> rewrite_bullets;
    chunk_jd --> retrieve_candidates --> judge_requirements --> rewrite_bullets;
    rewrite_bullets --> summarize --> END([end]);
```

**Rewrite graph** (runs once per weak bullet): a rewrite only reaches the user if it passes the deterministic check; otherwise the original bullet is returned with an explanation.

```mermaid
graph TD;
    START([start]) --> generate --> verify;
    verify -. clean .-> accept --> END([end]);
    verify -. violations, retries left .-> correct;
    correct -. parsed .-> verify;
    correct -. unparseable .-> fallback;
    verify -. violations, no retries left .-> fallback --> END;
```

LangChain is used only where it adds a standard interface: `ChatOllama` for the model (so swapping models is a one-line change in [llm_engine.py](llm_engine.py)) and a `BaseRetriever` over the best-practices knowledge base. Prompts and JSON parsing stay hand-written, because the eval cases were tuned against them. Run `python pipeline.py` to print both graphs.

## Features

- **PDF parsing** with automatic OCR fallback for scanned/image-based resumes (PyMuPDF + Tesseract)
- **Section & bullet extraction** that handles line-wrapped text, multi-column templates, and filters out job-title/date lines
- **Best-practices retrieval** — a 20-entry curated knowledge base covering quantification, action verbs, ATS formatting, and common mistakes
- **JD gap analysis** — chunks a pasted job description into individual requirements and judges each one on a 3-way scale (fully addressed / partially addressed / gap), with reasoning shown for each call
- **Grounded bullet rewriting** — only rewrites bullets flagged as weak (passive phrasing, overly terse), keeping the tool fast for bullets that don't need changing
- **Anti-hallucination guardrails** — a deterministic (non-LLM) verification layer checks every rewrite for fabricated numbers, invented outcomes, unearned authority claims (e.g. "collaborated with" becoming "led"), and dropped content. If a rewrite fails verification twice, the tool falls back to showing the original bullet unchanged rather than risk shipping a fabricated claim.
- **Resume Fit Score** — a transparent, explainable heuristic (JD requirement coverage + bullet quality), explicitly labeled as *not* a real ATS score, since actual ATS algorithms are proprietary and this makes no claim to replicate them

## Tech stack

| Component | Tool | Why |
|---|---|---|
| Frontend | Streamlit | Fast to build, good for a project like this |
| Backend | FastAPI | Clean async API layer between UI and the ML pipeline |
| PDF parsing | PyMuPDF + pytesseract | Text-layer extraction with OCR fallback |
| Embeddings | `BAAI/bge-small-en-v1.5` (via `sentence-transformers`) | Runs locally on CPU, no API key |
| Vector store | ChromaDB | Local, persistent for the knowledge base; ephemeral for per-session job descriptions |
| LLM | DeepSeek-R1 7B (via Ollama) | Local reasoning model, no API cost |
| Orchestration | LangGraph | Generate → verify → correct → fallback loop and the analysis flow as explicit, testable state graphs |
| LLM / retriever interface | LangChain (`langchain-ollama`, `langchain-core`) | Standard model and retriever interfaces; the model can be swapped without touching the pipeline |

Every component runs locally — no external API calls, no usage costs.

## Setup

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/download) installed
- Tesseract OCR installed (only needed for scanned-PDF fallback) — [Windows build](https://github.com/UB-Mannheim/tesseract/wiki)

### Installation

```bash
git clone https://github.com/MDMarufHossain07/ai-resume-reviewer.git
cd ai-resume-reviewer

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt

ollama pull deepseek-r1:7b
```

### Running

You need two processes running simultaneously, in separate terminals:

```bash
# Terminal 1 -- backend
uvicorn api:app --reload

# Terminal 2 -- frontend
streamlit run streamlit_app.py
```

Streamlit should open automatically at `http://localhost:8501`.

### Testing

```bash
# Unit tests -- no Ollama needed (the LLM is mocked in the pipeline tests)
pytest test_resume_parser.py test_jd_matcher.py test_verify_rewrite.py test_pipeline.py

# Eval harness -- runs the real model against known failure cases (needs Ollama)
python run_eval.py
```

## Known limitations

Being upfront about these rather than glossing over them:

- **Latency**: local 7B inference is slow, especially CPU-bound. A full analysis with a job description can take several minutes. The tool only sends bullets flagged as weak to the LLM for rewriting (a cheap heuristic filters out ones that don't need it) to reduce this, but it's still not fast.
- **The "Resume Fit Score" is a custom heuristic**, not a real ATS score — real applicant tracking systems use proprietary algorithms this project has no visibility into.
- **Anti-hallucination guardrails catch the failure modes we've specifically tested for** (fabricated numbers/credentials, authority overclaims, banned embellishment words, low content overlap) but are not exhaustive — subtle unstated additions can still occasionally slip through.
- **Resume parsing heuristics** (section splitting, bullet extraction) are tuned against a handful of real-world resume templates and may not generalize perfectly to every format.
- **Smaller/faster models** (e.g. `deepseek-r1:1.5b`) were tested for speed but produced unreliable JSON (unescaped quotes, dropped required fields) — `7b` is the current default for reliability.
- **LLM judgments have inherent run-to-run variance**: temperature is set to 0.0 to minimize this, but the same resume and job description can still occasionally produce somewhat different verdicts between runs, since the underlying model is generative rather than a fixed rule-based classifier. This is a known tradeoff of using an LLM as a judge rather than deterministic scoring.

## License

MIT
