"""
Resume Parser
- Extracts text from PDF using PyMuPDF
- Falls back to OCR (pytesseract) if the PDF has no real text layer (scanned image)
- Splits extracted text into sections (Experience, Education, Skills, Projects, etc.)
"""

import re
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io

# --- Windows only: point pytesseract to the installed Tesseract binary ---
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

MIN_TEXT_LENGTH_THRESHOLD = 50  # below this, assume it's a scanned/image PDF


def extract_text_pymupdf(pdf_path: str) -> str:
    """Extract text directly from PDF text layer."""
    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text += page.get_text()
    return text.strip()


def extract_text_ocr(pdf_path: str) -> str:
    """Fallback: render each page as an image and OCR it."""
    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=300)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text += pytesseract.image_to_string(img)
    return text.strip()


def extract_resume_text(pdf_path: str) -> dict:
    """
    Returns:
        {
            "text": full extracted text,
            "method": "text_layer" | "ocr",
            "warning": optional string if something looks off
        }
    """
    text = extract_text_pymupdf(pdf_path)
    method = "text_layer"
    warning = None

    if len(text) < MIN_TEXT_LENGTH_THRESHOLD:
        # Likely a scanned/image-based PDF -> try OCR
        ocr_text = extract_text_ocr(pdf_path)
        if len(ocr_text) > len(text):
            text = ocr_text
            method = "ocr"
        if len(text) < MIN_TEXT_LENGTH_THRESHOLD:
            warning = (
                "Very little text could be extracted from this PDF. "
                "It may be a low-quality scan or an unusual format."
            )

    return {"text": text, "method": method, "warning": warning}


# Common resume section headers (expand this list as you test with more real resumes)
SECTION_HEADERS = [
    "summary", "objective", "profile",
    "experience", "work experience", "professional experience", "employment history",
    "education", "academic background",
    "skills", "technical skills", "core competencies",
    "projects", "personal projects",
    "certifications", "certificates",
    "publications",
    "languages",
    "awards", "achievements",
]


def _looks_like_header(stripped: str) -> bool:
    """
    A line is treated as a section header if EITHER:
    (a) it matches a known header keyword from SECTION_HEADERS, OR
    (b) it looks like a short, all-caps standalone label (common in templates
        that use custom section names like "LEADERSHIP", "COMMUNICATION", "AWARDS").

    Heuristic (b) guards against false positives by requiring:
    - short line (<= 30 chars)
    - 1-4 words
    - no digits (dates, phone numbers, addresses would get excluded)
    - no ending punctuation (sentences end in . or , typically)
    - mostly uppercase letters (allowing for the odd lowercase "of"/"and")
    """
    lower = stripped.lower().strip(":").strip()
    if lower in SECTION_HEADERS:
        return True

    if not stripped or len(stripped) > 30:
        return False
    if stripped[-1] in ".,;":
        return False
    if any(ch.isdigit() for ch in stripped):
        return False

    words = stripped.split()
    if not (1 <= len(words) <= 4):
        return False

    letters = [ch for ch in stripped if ch.isalpha()]
    if not letters:
        return False
    upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)

    return upper_ratio > 0.9


def split_into_sections(text: str) -> dict:
    """
    Scans line by line and starts a new section whenever a line looks like
    a header (see _looks_like_header). Content before the first detected
    header goes into a 'header' bucket (contact info, summary, etc.).

    The very first non-empty line is treated as the candidate's name and
    pulled out separately, rather than being run through header detection.
    This is because resume convention puts the name on line 1, and without
    this special case it's indistinguishable from a real section header
    (both are short, all-caps or title-case, and punctuation-free) --
    which previously caused the name line to swallow all subsequent content
    (contact info, summary) under a section confusingly labeled with the
    candidate's name instead of a real section like 'header' or 'summary'.
    """
    lines = text.split("\n")
    sections = {}
    name = None
    current_section = "header"
    sections[current_section] = []

    started_body = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        if not started_body:
            # First non-empty line of the whole document -> treat as name
            name = stripped
            started_body = True
            continue

        if _looks_like_header(stripped):
            current_section = stripped.lower().strip(":").strip()
            sections[current_section] = []
        else:
            sections[current_section].append(stripped)

    result = {section: "\n".join(content) for section, content in sections.items() if content}
    if name:
        result = {"name": name, **result}
    return result


def _looks_like_title_or_date_line(line: str) -> bool:
    """
    Detects lines that are job titles, company names, or date ranges rather
    than actual achievement bullets -- e.g. "Senior Leasing Agent | Rivertown
    Properties, Rivertown, NY" or "January 2022 - Present" or "Data Engineer
    RWE Supply & Trading GmbH" (title-case company line with no separator).
    """
    if "|" in line:  # common "Title | Company, Location" pattern
        return True
    # Date range pattern: a 4-digit year or "Present", combined with a short line
    has_year_or_present = bool(re.search(r"\b(19|20)\d{2}\b", line)) or "Present" in line
    if has_year_or_present and len(line) < 60:
        return True

    # Title-Case line with no sentence-ending punctuation: job title/company
    # lines are typically capitalized on nearly every word ("Data Engineer
    # RWE Supply & Trading GmbH"), while real bullets are normal sentences
    # with plenty of lowercase function words ("develop", "using", "for").
    words = line.split()
    if len(words) >= 2 and not line.rstrip().endswith((".", ",", ";", ":")):
        capitalized = sum(1 for w in words if w[:1].isupper())
        cap_ratio = capitalized / len(words)
        if cap_ratio > 0.7 and len(line) < 80:
            return True

    return False


def extract_bullets(section_text: str) -> list[str]:
    """
    Splits a resume section's text (e.g. the Experience section) into
    individual bullet-like achievement lines.

    Two things this handles that a naive line-split doesn't:
    1. Job title / company / date lines (e.g. "Senior Leasing Agent |
       Rivertown Properties" or "January 2022 - Present") are filtered out
       entirely -- they're headers, not achievements.
    2. PDF text extraction preserves every VISUAL line break, including ones
       that are just a long sentence wrapping onto the next line of the page.
       Only lines starting with an actual bullet marker (-, *, •, ●) begin a
       new bullet; everything else is treated as a continuation of the
       previous bullet and joined onto it with a space.
    """
    lines = section_text.split("\n")
    bullets = []
    current = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        if _looks_like_title_or_date_line(stripped):
            # Finalize whatever bullet we were building, then skip this line entirely
            if current:
                bullets.append(current.strip())
                current = None
            continue

        starts_new_bullet = bool(re.match(r"^[-*•●]", stripped))
        cleaned = re.sub(r"^[-*•●]\s*", "", stripped)

        if starts_new_bullet:
            if current:
                bullets.append(current.strip())
            current = cleaned
        else:
            # Continuation of a wrapped line -- join onto the current bullet
            if current:
                current += " " + cleaned
            else:
                # No bullet marker was ever seen (e.g. plain-paragraph-style
                # resume with no bullet symbols) -- start one anyway
                current = cleaned

    if current:
        bullets.append(current.strip())

    # Final filter: drop anything that's still too short to be a real bullet
    return [b for b in bullets if len(b) >= 20]


PASSIVE_PHRASES = [
    "was responsible for", "responsible for", "helped with", "assisted in",
    "assisted with", "duties included", "in charge of", "worked on",
]


def is_weak_bullet(bullet: str, min_word_count: int = 8) -> bool:
    """
    Cheap, LLM-free heuristic to flag a bullet as likely needing a rewrite.
    Used to avoid sending every bullet to the (slow) LLM -- only bullets
    that actually look weak get the expensive rewrite treatment.

    Flags a bullet as weak if it either:
    - Opens with (or contains) a passive/vague phrase like "was responsible
      for" or "helped with", OR
    - Is unusually short/terse (likely too vague to be a strong bullet)

    This intentionally does NOT flag "has no number" as weak on its own --
    plenty of genuinely solid bullets don't have a number, and flagging on
    that basis alone would send nearly every bullet to the LLM, defeating
    the point of this filter.
    """
    lower = bullet.lower()
    if any(phrase in lower for phrase in PASSIVE_PHRASES):
        return True
    if len(bullet.split()) < min_word_count:
        return True
    return False


if __name__ == "__main__":
    # Quick manual test
    result = extract_resume_text("sample_resume.pdf")
    print(f"--- Extraction method: {result['method']} ---")
    if result["warning"]:
        print(f"WARNING: {result['warning']}")
    print(f"--- Extracted {len(result['text'])} characters ---\n")

    sections = split_into_sections(result["text"])
    for name, content in sections.items():
        print(f"\n=== SECTION: {name.upper()} ===")
        print(content[:300], "..." if len(content) > 300 else "")
