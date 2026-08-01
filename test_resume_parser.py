"""
Tests for resume_parser.extract_bullets() and is_weak_bullet() -- covers
the parsing bugs found during real-world testing: job title/company lines
being mistaken for bullets, PDF line-wrapping breaking sentences across
multiple "bullets", and the heuristic that decides which bullets are weak
enough to send to the (slow) LLM for rewriting.

Run with:
    pytest test_resume_parser.py -v
"""

import pytest
from resume_parser import extract_bullets, is_weak_bullet, split_into_sections


class TestExtractBullets:
    def test_job_title_with_pipe_is_filtered(self):
        text = """Senior Leasing Agent | Rivertown Properties, Rivertown, NY
- Manage a portfolio of 70+ residential units, overseeing leasing and tenant relations.
- Conduct property showings and process rental applications."""
        bullets = extract_bullets(text)
        assert not any("rivertown properties" in b.lower() for b in bullets)
        assert len(bullets) == 2

    def test_date_range_line_is_filtered(self):
        text = """January 2022 - Present
- Manage a portfolio of 70+ residential units, overseeing leasing and tenant relations."""
        bullets = extract_bullets(text)
        assert not any("2022" in b for b in bullets)

    def test_title_case_company_line_without_pipe_is_filtered(self):
        # Real case found during testing: German-CV-style job title/company
        # line with no pipe separator and no date on the same line
        text = """Data Engineer RWE Supply & Trading GmbH
- Design, develop, and optimize ETL/ELT pipelines in Azure Databricks using Spark.
- Optimize Databricks Jobs and Spark workloads on AWS infrastructure."""
        bullets = extract_bullets(text)
        assert not any("rwe supply" in b.lower() for b in bullets)
        assert len(bullets) == 2

    def test_line_wrapped_sentence_is_joined(self):
        # Real case found during testing: a bullet that wraps across two
        # visual lines in the PDF should be joined, not split into two bullets
        text = """- Collaborate with marketing team to develop property listings and promotional campaigns,
increasing occupancy by 20% in 12 months."""
        bullets = extract_bullets(text)
        assert len(bullets) == 1
        assert "20%" in bullets[0]
        assert "increasing occupancy" in bullets[0].lower()

    def test_normal_bullet_is_kept_intact(self):
        text = "- Built and maintained ETL pipelines in Python and SQL, processing 2TB of data daily."
        bullets = extract_bullets(text)
        assert len(bullets) == 1
        assert "2TB" in bullets[0]

    def test_short_fragments_are_dropped(self):
        text = """- Managed team
- Built and maintained ETL pipelines in Python and SQL, processing 2TB of data daily."""
        bullets = extract_bullets(text)
        # "Managed team" is under the 20-char minimum and should be dropped
        assert not any(b == "Managed team" for b in bullets)


class TestIsWeakBullet:
    def test_passive_phrase_is_flagged_weak(self):
        assert is_weak_bullet("Was responsible for managing the team and helping with reports.")

    def test_helped_with_is_flagged_weak(self):
        assert is_weak_bullet("Helped with onboarding new employees and scheduling.")

    def test_short_bullet_is_flagged_weak(self):
        assert is_weak_bullet("Facilitated tenant communications.")

    def test_strong_bullet_is_not_flagged(self):
        assert not is_weak_bullet(
            "Built and maintained ETL pipelines in Python and SQL, processing 2TB of data daily."
        )

    def test_bullet_with_no_number_is_not_automatically_weak(self):
        # Important: NOT having a number should not alone be enough to flag
        # weak, otherwise nearly every bullet gets sent to the slow LLM call
        assert not is_weak_bullet(
            "Design, develop, and optimize ETL/ELT pipelines in Azure Databricks using Spark and Delta Lake."
        )


class TestSplitIntoSections:
    def test_name_is_extracted_separately(self):
        text = """JANE M. PARKER
Rental Ats Resume
456 Oakwood Lane, Apt 12C, NY 10021
PROFESSIONAL EXPERIENCE
Senior Leasing Agent | Rivertown Properties"""
        sections = split_into_sections(text)
        assert sections.get("name") == "JANE M. PARKER"
        assert "jane m. parker" not in sections.get("header", "").lower()

    def test_custom_section_headers_are_detected(self):
        text = """KRISTI
COMMUNICATION
I have received several awards for outstanding communication skills.
LEADERSHIP
I received the Outstanding Nursing Student award."""
        sections = split_into_sections(text)
        assert "communication" in sections
        assert "leadership" in sections


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
