"""
Tests for jd_matcher.chunk_job_description() -- covers the specific parsing
bugs found and fixed during real-world testing: header/intro lines leaking
through as fake requirements, abbreviations breaking sentence splitting,
and JD closing-boilerplate lines.

Run with:
    pytest test_jd_matcher.py -v
"""

import pytest
from jd_matcher import chunk_job_description


class TestHeaderFiltering:
    def test_full_job_description_header_is_filtered(self):
        jd = """Full job description
Overview
We are seeking a dynamic and highly organized Leasing Manager to lead operations.
Responsibilities
Manage the entire leasing cycle, including marketing available units and touring."""
        chunks = chunk_job_description(jd)
        assert not any("full job description" in c.lower() for c in chunks)
        assert not any(c.lower().strip() == "overview" for c in chunks)

    def test_here_you_will_especially_is_filtered(self):
        jd = """Tasks
As a Data Engineer, you develop stable and scalable data solutions.
Here you will especially
Processing large amounts of data over complex data routes and systems."""
        chunks = chunk_job_description(jd)
        assert not any("here you will especially" in c.lower() for c in chunks)

    def test_real_requirement_after_header_is_kept(self):
        jd = """Responsibilities
Manage the entire leasing cycle, including marketing available units."""
        chunks = chunk_job_description(jd)
        assert any("manage the entire leasing cycle" in c.lower() for c in chunks)


class TestAbbreviationSplitting:
    def test_eg_does_not_break_sentence(self):
        jd = "Relevant experience in handling modern data platforms, e.g. Databricks, Snowflake, BigQuery."
        chunks = chunk_job_description(jd)
        # Should be ONE chunk, not split at "e.g."
        assert len(chunks) == 1
        assert "databricks" in chunks[0].lower()
        assert "snowflake" in chunks[0].lower()

    def test_ie_does_not_break_sentence(self):
        jd = "Must have strong analytical skills, i.e. the ability to interpret complex datasets."
        chunks = chunk_job_description(jd)
        assert len(chunks) == 1

    def test_genuinely_separate_sentences_still_split(self):
        jd = "Design scalable data pipelines. Ensure high availability and performance."
        chunks = chunk_job_description(jd)
        assert len(chunks) == 2


class TestBoilerplateFiltering:
    def test_dont_meet_all_requirements_line_is_filtered(self):
        jd = """Manage the entire leasing cycle, including marketing available units.
You don't meet all the requirements, but still think the position is a perfect fit for you?
Then we look forward to receiving your application."""
        chunks = chunk_job_description(jd)
        assert not any("don't meet all the requirements" in c.lower() for c in chunks)
        assert not any("look forward to receiving your application" in c.lower() for c in chunks)

    def test_real_requirement_not_accidentally_filtered(self):
        jd = "Strong knowledge of landlord-tenant law and Fair Housing regulations is required."
        chunks = chunk_job_description(jd)
        assert len(chunks) == 1


class TestGeneralChunking:
    def test_short_lines_are_filtered(self):
        jd = """Requirements:
Yes
Manage the entire leasing cycle, including marketing available units and tours."""
        chunks = chunk_job_description(jd)
        assert not any(c.lower() == "yes" for c in chunks)

    def test_bullet_markers_are_stripped(self):
        jd = "- Manage the entire leasing cycle, including marketing available units."
        chunks = chunk_job_description(jd)
        assert len(chunks) == 1
        assert not chunks[0].startswith("-")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
