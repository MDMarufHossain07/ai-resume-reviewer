"""
Tests for llm_engine.verify_rewrite() -- the deterministic, non-LLM
verification layer that checks bullet rewrites for the specific failure
patterns discovered during real-world testing of this project.

Run with:
    pytest test_verify_rewrite.py -v
"""

import pytest
from llm_engine import verify_rewrite


class TestFabricatedNumbers:
    """The highest-priority check -- catches invented statistics, which was
    the single most damaging real failure found during testing (a rewrite
    that invented '30%' and '25%' that weren't in the original bullet)."""

    def test_clean_rewrite_no_numbers_involved(self):
        original = "Enabled business and implemented Self-Service Analytics frameworks."
        improved = "Implemented Self-Service Analytics frameworks to enable business growth."
        assert verify_rewrite(original, improved) == []

    def test_fabricated_percentage_is_caught(self):
        original = "Enabled business and implemented Self-Service Analytics frameworks."
        improved = "Led the implementation of Self-Service Analytics frameworks, increasing adoption by 30%."
        violations = verify_rewrite(original, improved)
        assert any("30%" in v for v in violations)

    def test_preserved_original_number_is_fine(self):
        original = "Collaborate with marketing team, increasing occupancy by 20% in 12 months."
        improved = "Partner with the marketing team, increasing occupancy by 20% in 12 months."
        violations = verify_rewrite(original, improved)
        assert not any("20%" in v or "12" in v for v in violations)

    def test_multiple_fabricated_numbers_all_caught(self):
        original = "Managed the team and helped with reports."
        improved = "Led a team of 8, reducing turnaround time by 30% and cutting costs by 15%."
        violations = verify_rewrite(original, improved)
        joined = " ".join(violations)
        assert "8" in joined and "30%" in joined and "15%" in joined


class TestBannedEmbellishmentWords:
    def test_streamlined_is_caught(self):
        original = "Perform background and credit checks."
        improved = "Implement a streamlined background and credit check process."
        violations = verify_rewrite(original, improved)
        assert any("streamlined" in v for v in violations)

    def test_efficiently_is_caught(self):
        original = "Assisted with move-ins and move-outs."
        improved = "Managed move-in and move-out operations efficiently."
        violations = verify_rewrite(original, improved)
        assert any("efficiently" in v for v in violations)

    def test_clean_rewrite_has_no_banned_words(self):
        original = "Was responsible for managing the team and helping with reports."
        improved = "Led the team and managed reporting responsibilities."
        violations = verify_rewrite(original, improved)
        assert violations == []


class TestAuthorityOverclaim:
    def test_collaborate_to_led_is_caught(self):
        original = "Collaborate with marketing team to develop property listings."
        improved = "Led the marketing team to develop property listings."
        violations = verify_rewrite(original, improved)
        assert any("authority" in v for v in violations)

    def test_assisted_to_managed_is_caught(self):
        original = "Assisted with move-ins and move-outs."
        improved = "Managed move-in and move-out operations."
        violations = verify_rewrite(original, improved)
        assert any("authority" in v for v in violations)

    def test_collaborate_to_partnered_is_fine(self):
        original = "Collaborate with marketing team to develop property listings."
        improved = "Partner with the marketing team to develop property listings."
        violations = verify_rewrite(original, improved)
        assert not any("authority" in v for v in violations)

    def test_no_support_phrase_in_original_is_unaffected(self):
        # "Manage" isn't a support phrase, so an authority verb here is fine
        original = "Manage a portfolio of 70+ residential units."
        improved = "Oversee a portfolio of 70+ residential units."
        violations = verify_rewrite(original, improved)
        assert not any("authority" in v for v in violations)


class TestContentOverlap:
    def test_dropping_most_content_is_caught(self):
        original = "Assisted with move-ins and move-outs, inspections, and rent collection processes."
        improved = "Managed operations by implementing streamlined procedures."
        violations = verify_rewrite(original, improved)
        assert any("dropped or replaced" in v for v in violations)

    def test_faithful_restructure_passes_overlap_check(self):
        original = "Manage a portfolio of 70+ residential units, overseeing leasing and tenant relations."
        improved = "Oversee a portfolio of 70+ residential units, managing leasing and tenant relations."
        violations = verify_rewrite(original, improved)
        assert not any("dropped or replaced" in v for v in violations)


class TestMultipleViolationsAtOnce:
    def test_rewrite_with_several_problems_reports_all(self):
        original = "Collaborate with marketing team to develop property listings."
        improved = "Led the marketing team to implement a comprehensive strategy, boosting sales by 40%."
        violations = verify_rewrite(original, improved)
        # Should catch: fabricated number, banned word, AND authority overclaim
        assert len(violations) >= 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
