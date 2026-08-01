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

from resume_parser import extract_resume_text, split_into_sections, extract_bullets, is_weak_bullet
from knowledge_base import query_best_practices
from jd_matcher import chunk_job_description, retrieve_requirement_candidates
from llm_engine import judge_all_requirements, rewrite_bullet, RequirementJudgment, BulletRewrite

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

    requirement_judgments = None
    if request.job_description:
        jd_chunks = chunk_job_description(request.job_description)
        if not jd_chunks:
            raise HTTPException(status_code=400, detail="Could not parse any requirements from the job description.")
        candidates = retrieve_requirement_candidates(jd_chunks, request.resume_bullets, k=2)
        requirement_judgments = judge_all_requirements(candidates)

    # Only send weak bullets to the (slow) LLM for rewriting. Strong bullets
    # are passed through unchanged -- this is a cheap, LLM-free filter that
    # meaningfully cuts down on the number of expensive rewrite calls for a
    # full resume, since not every bullet actually needs rewriting.
    bullet_rewrites = []
    for bullet in request.resume_bullets:
        if is_weak_bullet(bullet):
            snippets = query_best_practices(bullet, k=3)
            rewrite = rewrite_bullet(bullet, snippets)
            bullet_rewrites.append(rewrite)
        else:
            bullet_rewrites.append(
                BulletRewrite(
                    original=bullet,
                    improved=bullet,
                    applied_advice="Already strong -- no rewrite needed.",
                    reasoning="",
                )
            )

    summary = {
        "total_bullets": len(request.resume_bullets),
        "bullets_rewritten": sum(1 for b in request.resume_bullets if is_weak_bullet(b)),
        "bullets_already_strong": sum(1 for b in request.resume_bullets if not is_weak_bullet(b)),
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

    return AnalyzeResponse(
        requirement_judgments=requirement_judgments,
        bullet_rewrites=bullet_rewrites,
        summary=summary,
    )
