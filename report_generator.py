"""
Generates a downloadable PDF report from the /analyze response.
Built entirely in-memory (io.BytesIO) so Streamlit can serve it directly
via st.download_button without writing a file to disk first.
"""

import io
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

# Text labels + colors for each match level. Plain text rather than emoji --
# built-in PDF fonts don't reliably include emoji glyphs (same reason the
# pdf skill warns against Unicode sub/superscripts -- missing glyphs render
# as solid black boxes).
MATCH_LABELS = {
    "yes": ("MATCH", "#1a7f37"),
    "partial": ("PARTIAL", "#9a6700"),
    "no": ("GAP", "#cf222e"),
}


def _p(text: str, style) -> Paragraph:
    """Paragraph helper that escapes XML-special characters (&, <, >) in
    dynamic content, since reportlab Paragraphs parse a small XML-like markup
    and unescaped user/resume text (e.g. 'R&D') would break rendering."""
    return Paragraph(escape(text), style)


def generate_pdf_report(analyze_data: dict) -> bytes:
    """
    Builds a PDF report from the analyze_data dict returned by /analyze.
    Returns raw PDF bytes, ready to hand to Streamlit's download_button.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    styles = getSampleStyleSheet()
    story = []

    # --- Title ---
    story.append(Paragraph("AI Resume Reviewer - Analysis Report", styles["Title"]))
    story.append(Paragraph(datetime.now().strftime("Generated on %B %d, %Y at %I:%M %p"), styles["Normal"]))
    story.append(Spacer(1, 20))

    # --- Resume Fit Score ---
    summary = analyze_data.get("summary", {})
    fit_score = summary.get("resume_fit_score")
    if fit_score is not None:
        score_style = ParagraphStyle("ScoreStyle", parent=styles["Heading1"], fontSize=26, spaceAfter=4)
        story.append(Paragraph(f"Resume Fit Score: {fit_score}%", score_style))

        caveat_style = ParagraphStyle("Caveat", parent=styles["Normal"], fontSize=9, textColor=colors.grey)
        story.append(_p(
            "This is a custom heuristic (requirement coverage + bullet quality), NOT a real ATS "
            "score -- actual applicant tracking systems use proprietary algorithms with no public visibility.",
            caveat_style,
        ))
        story.append(Spacer(1, 18))

    # --- Job requirement analysis ---
    judgments = analyze_data.get("requirement_judgments")
    if judgments:
        story.append(Paragraph("Job Requirement Analysis", styles["Heading2"]))
        story.append(Spacer(1, 8))

        req_style = ParagraphStyle("ReqStyle", parent=styles["Normal"], spaceAfter=2)
        reasoning_style = ParagraphStyle(
            "Reasoning", parent=styles["Normal"], fontSize=9, textColor=colors.grey,
            leftIndent=14, spaceAfter=10,
        )

        for j in judgments:
            label, color_hex = MATCH_LABELS.get(j["match"], ("?", "#000000"))
            requirement_text = escape(j["requirement"])
            story.append(Paragraph(f'<font color="{color_hex}"><b>[{label}]</b></font> {requirement_text}', req_style))
            if j.get("reasoning"):
                story.append(_p(j["reasoning"], reasoning_style))

        story.append(Spacer(1, 16))

    # --- Bullet rewrites ---
    rewrites = analyze_data.get("bullet_rewrites", [])
    if rewrites:
        story.append(Paragraph("Bullet Rewrites", styles["Heading2"]))
        story.append(Spacer(1, 8))

        orig_style = ParagraphStyle("Orig", parent=styles["Normal"], textColor=colors.grey, spaceAfter=2)
        improved_style = ParagraphStyle("Improved", parent=styles["Normal"], spaceAfter=2)
        advice_style = ParagraphStyle(
            "Advice", parent=styles["Normal"], fontSize=9, textColor=colors.grey,
            fontName="Helvetica-Oblique", spaceAfter=12,
        )

        for r in rewrites:
            story.append(Paragraph(f"<b>Original:</b> {escape(r['original'])}", orig_style))
            story.append(Paragraph(f"<b>Improved:</b> {escape(r['improved'])}", improved_style))
            if r.get("applied_advice"):
                story.append(_p(r["applied_advice"], advice_style))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
