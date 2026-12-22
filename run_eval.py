"""
Eval runner -- executes the real LLM-backed functions against a fixed set of
test cases based on genuine failures found during manual testing of this
project (see eval_cases.json for the specific incidents each case guards
against).

Unlike test_verify_rewrite.py / test_jd_matcher.py / test_resume_parser.py
(which test pure Python logic and run instantly), this DOES call the real
LLM via Ollama, so it takes a while and requires Ollama to be running.

Run with:
    python run_eval.py
"""

import json
import sys

from llm_engine import judge_requirement
from pipeline import rewrite_bullet
from knowledge_base import query_best_practices


def run_requirement_judgment_cases(cases: list[dict]) -> tuple[int, int]:
    passed, failed = 0, 0
    print("\n" + "=" * 70)
    print("REQUIREMENT JUDGMENT CASES")
    print("=" * 70)

    for case in cases:
        result = judge_requirement(case["requirement"], case["candidate_bullets"])

        if "expected_match_any" in case:
            acceptable = case["expected_match_any"]
            ok = result.match in acceptable
            expected_display = " or ".join(acceptable)
        else:
            acceptable = [case["expected_match"]]
            ok = result.match == case["expected_match"]
            expected_display = case["expected_match"]

        status = "PASS" if ok else "FAIL"
        print(f"\n[{status}] {case['id']}")
        print(f"    Expected: {expected_display} | Got: {result.match}")
        if not ok:
            print(f"    Why this matters: {case['why']}")
            print(f"    Model's reasoning: {result.reasoning}")

        if ok:
            passed += 1
        else:
            failed += 1

    return passed, failed


def run_bullet_rewrite_cases(cases: list[dict]) -> tuple[int, int]:
    passed, failed = 0, 0
    print("\n" + "=" * 70)
    print("BULLET REWRITE CASES")
    print("=" * 70)

    for case in cases:
        snippets = query_best_practices(case["original"], k=3)
        result = rewrite_bullet(case["original"], snippets)
        improved_lower = result.improved.lower()

        issues = []

        for forbidden in case.get("forbidden_words", []):
            if forbidden.lower() in improved_lower:
                issues.append(f"contains forbidden word '{forbidden}'")

        for forbidden_num in case.get("forbidden_numbers", []):
            if forbidden_num in result.improved:
                issues.append(f"contains forbidden fabricated number '{forbidden_num}'")

        for required_num in case.get("required_preserved_numbers", []):
            if required_num not in result.improved:
                issues.append(f"dropped a number that should have been preserved: '{required_num}'")

        fell_back_to_original = result.improved.strip() == case["original"].strip()
        used_safety_fallback = "could not be safely verified" in result.applied_advice

        ok = len(issues) == 0
        status = "PASS" if ok else "FAIL"
        print(f"\n[{status}] {case['id']}")
        print(f"    Original: {case['original']}")
        print(f"    Improved: {result.improved}")
        if used_safety_fallback:
            print("    NOTE: verification safety net fell back to the original bullet")
        if not ok:
            print(f"    Issues: {'; '.join(issues)}")
            print(f"    Why this matters: {case['why']}")

        if ok:
            passed += 1
        else:
            failed += 1

    return passed, failed


if __name__ == "__main__":
    with open("eval_cases.json") as f:
        cases = json.load(f)

    rj_passed, rj_failed = run_requirement_judgment_cases(cases["requirement_judgment_cases"])
    br_passed, br_failed = run_bullet_rewrite_cases(cases["bullet_rewrite_cases"])

    total_passed = rj_passed + br_passed
    total_failed = rj_failed + br_failed
    total = total_passed + total_failed

    print("\n" + "=" * 70)
    print(f"SUMMARY: {total_passed}/{total} passed")
    print("=" * 70)

    if total_failed > 0:
        sys.exit(1)  # non-zero exit code if anything failed, useful for CI later
