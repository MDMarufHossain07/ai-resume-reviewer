"""
FastAPI backend for the AI Resume Reviewer.

Endpoints:
- GET  /health   -- basic sanity check
- POST /upload   -- accepts a PDF resume, returns parsed sections + bullets
- POST /analyze  -- accepts resume bullets (+ optional job description),
                     returns JD gap analysis and/or rewritten bullets
"""

import os
import shutil
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from resume_parser import extract_resume_text, split_into_sections, extract_bullets
from llm_engine import RequirementJudgment, BulletRewrite
from pipeline import run_analysis, NoRequirementsError

# IMPORTANT: configure_logging() must run AFTER the imports above, not
# before. Importing knowledge_base/jd_matcher is what first pulls in
# chromadb -> sentence_transformers -> huggingface_hub, and huggingface_hub
# sets its own logger's level as part of its internal setup the first time
# it's imported. If we configure our logging BEFORE that import happens,
# huggingface_hub's own setup silently overwrites the level we set,
# undoing our suppression of its noisy rate-limit reminder.
from logging_config import configure_logging
configure_logging()

app = FastAPI(title="AI Resume Reviewer")


# --- Request/response schemas ---
class UploadResponse(BaseModel):
    sections: dict[str, str]
    bullets: list[str]  # bullets extracted from the Experience section specifically
    extraction_method: str
    warning: str | None


class AnalyzeRequest(BaseModel):
    resume_bullets: list[str]
    job_description: str | None = None  # optional -- if omitted, skip JD gap analysis


class AnalyzeResponse(BaseModel):
    requirement_judgments: list[RequirementJudgment] | None  # None if no JD was provided
    bullet_rewrites: list[BulletRewrite]
    summary: dict


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_resume(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Save the uploaded file to a temp path -- extract_resume_text expects a file path
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = extract_resume_text(tmp_path)
        sections = split_into_sections(result["text"])

        # Pull bullets from whichever section looks like the Experience section
        experience_text = ""
        for key in sections:
            if "experience" in key.lower():
                experience_text += sections[key] + "\n"
        bullets = extract_bullets(experience_text)

        return UploadResponse(
            sections=sections,
            bullets=bullets,
            extraction_method=result["method"],
            warning=result["warning"],
        )
    finally:
        os.unlink(tmp_path)  # clean up the temp file regardless of success/failure


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_resume(request: AnalyzeRequest):
    if not request.resume_bullets:
        raise HTTPException(status_code=400, detail="At least one resume bullet is required.")

    # The whole flow (JD parsing -> requirement judgment -> bullet rewriting
    # -> scoring) runs as a LangGraph graph -- see pipeline.py.
    try:
        result = run_analysis(request.resume_bullets, request.job_description)
    except NoRequirementsError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return AnalyzeResponse(
        requirement_judgments=result["requirement_judgments"],
        bullet_rewrites=result["bullet_rewrites"],
        summary=result["summary"],
    )
