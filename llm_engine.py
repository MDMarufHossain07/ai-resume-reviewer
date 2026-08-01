"""
LLM Engine
- Calls DeepSeek-R1 (via local Ollama) to make judgment calls that pure
  embedding similarity can't reliably make (e.g. "does this resume bullet
  ACTUALLY demonstrate this specific requirement, or just share domain
  vocabulary?")
- Strips the <think>...</think> reasoning trace that R1 emits before its
  answer
- Validates the response against a Pydantic schema, retrying once with a
  correction prompt if the model doesn't return valid JSON
"""

import re
import json
import logging
from typing import Literal
from openai import OpenAI
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", timeout=1800.0)  # 30 min -- local 7B inference on large batches can genuinely take a while
MODEL_NAME = "deepseek-r1:7b"  # 1.5b produced malformed JSON (unescaped quotes, dropped fields on retry) -- not worth the speed tradeoff


# --- Output schema ---
class RequirementJudgment(BaseModel):
    requirement: str
    match: Literal["yes", "partial", "no"]
    evidence: str | None = None  # the resume bullet that supports the judgment, if any
    reasoning: str = ""  # brief explanation; optional since weaker/smaller models sometimes omit it


def strip_think_tags(text: str) -> str:
    """Removes <think>...</think> reasoning blocks that DeepSeek-R1 emits before its answer."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def strip_code_fences(text: str) -> str:
    """Removes markdown code fences (```json ... ``` or ``` ... ```) the model may wrap JSON in."""
    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def clean_llm_json(raw: str) -> str:
    return strip_code_fences(strip_think_tags(raw))


BREVITY_INSTRUCTION = (
    "Think briefly before answering -- a few short sentences of reasoning is "
    "enough, do not repeat the rules or examples back to yourself at length. "
    "Then give your answer.\n\n"
)


def _call_llm(prompt: str, max_tokens: int = 1200) -> str:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": BREVITY_INSTRUCTION + prompt}],
        temperature=0.0,  # as low as possible to reduce (not eliminate) run-to-run variance in judgments
        max_tokens=max_tokens,  # bounds the <think> trace + answer -- an unbounded reasoning
                                 # trace is likely the dominant cause of slow calls, more so
                                 # than prompt length itself
    )
    return response.choices[0].message.content


def judge_requirement(requirement: str, candidate_bullets: list[str]) -> RequirementJudgment:
    """
    Given one JD requirement and its top candidate resume bullets (from
    embedding retrieval), asks the LLM to make the actual judgment call:
    is this requirement genuinely addressed, or just topically similar?
    """
    bullets_text = "\n".join(f"- {b}" for b in candidate_bullets)

    prompt = f"""You are reviewing a resume against a job requirement.

Job requirement: "{requirement}"

Candidate resume bullets (retrieved as topically similar, but may NOT actually address the requirement):
{bullets_text}

Judge how well the requirement is addressed, using one of three levels:
- "yes": the bullet(s) clearly and specifically demonstrate this requirement
- "partial": the bullet(s) show related work or tools, but don't fully or
  explicitly demonstrate this specific requirement (e.g. using a tool without
  stating the scale, or touching on a related skill without stating it directly)
- "no": nothing in the bullets is genuinely related to this requirement

For example, a bullet about "ETL pipelines in Python" does NOT address a
requirement about "Spark" (that's "no") unless Spark is explicitly mentioned.
A bullet showing clear hands-on use of Python and SQL DOES count as "yes" for
a requirement about "proficiency in Python and SQL" -- demonstrated usage is
sufficient evidence of proficiency, it does not need the literal word "proficiency".

CRITICAL RULE for credentials, licenses, and certifications: if a requirement
names a specific credential (e.g. "NJ Real Estate license", "PMP certification",
"CPA"), you may ONLY say "yes" if that exact credential is explicitly named
somewhere in the resume bullets. NEVER infer that someone holds a license or
certification just because their job duties suggest they plausibly could or
should have one -- general role fit is not evidence of holding a specific
credential. If the credential isn't named, the answer is "no", regardless of
how relevant the rest of their experience is.

Respond with ONLY a JSON object, no other text, no markdown formatting, matching exactly this schema:
{{"requirement": "<repeat the requirement>", "match": "yes" or "partial" or "no", "evidence": "<the bullet that supports this, or null>", "reasoning": "<one brief sentence>"}}"""

    raw = _call_llm(prompt)
    cleaned = clean_llm_json(raw)

    try:
        data = json.loads(cleaned)
        return RequirementJudgment(**data)
    except (json.JSONDecodeError, ValidationError) as e:
        logger.warning(f"judge_requirement: first attempt failed to parse ({e}); retrying with format-only correction")
        logger.debug(f"judge_requirement: raw response was:\n{raw}")

        # IMPORTANT: this retry asks the model to reformat ONLY -- it must not
        # re-derive the judgment from scratch. An earlier version that just
        # said "respond again with valid JSON" caused the model to sometimes
        # flip its addressed/not-addressed verdict on retry, which is worse
        # than a parsing failure (a wrong-but-confident answer is more
        # dangerous than a caught error).
        retry_prompt = f"""The following text contains a JSON object, but it is
wrapped in markdown formatting or extra text that makes it invalid JSON.

Text:
{cleaned}

Extract and output ONLY the raw JSON object from that text, with no markdown
code fences, no backticks, and no other text. Do not change any of the
values (requirement, addressed, evidence, reasoning) -- only fix the formatting."""
        raw_retry = _call_llm(retry_prompt)
        cleaned_retry = clean_llm_json(raw_retry)

        logger.debug(f"judge_requirement: retry cleaned response was:\n{cleaned_retry}")

        data = json.loads(cleaned_retry)  # let this raise if it fails again -- surface the failure
        return RequirementJudgment(**data)


class BatchRequirementJudgment(BaseModel):
    judgments: list[RequirementJudgment]


def _judge_batch_once(requirement_candidates: list[dict]) -> list[RequirementJudgment]:
    """
    Judges a batch of JD requirements in ONE LLM call. Called internally by
    judge_all_requirements() on smaller sub-batches -- see that function for
    why batching in smaller chunks matters (repetition-loop risk grows with
    prompt size/length).
    """
    requirements_block = ""
    for i, item in enumerate(requirement_candidates, 1):
        bullets = "\n".join(f"    - {b}" for b, _dist in item["candidates"])
        requirements_block += f"{i}. Requirement: \"{item['requirement']}\"\n   Candidate resume bullets:\n{bullets}\n\n"

    prompt = f"""You are reviewing a resume against a list of job requirements.
For EACH requirement below, judge how well it is addressed by its candidate
resume bullets, using one of three levels:
- "yes": the bullet(s) clearly and specifically demonstrate this requirement
- "partial": the bullet(s) show related work or tools, but don't fully or
  explicitly demonstrate this specific requirement (e.g. using a tool without
  stating the scale, or touching on a related skill without stating it directly)
- "no": nothing in the bullets is genuinely related to this requirement

For example, a bullet about "ETL pipelines in Python" does NOT address a
requirement about "Spark" (that's "no") unless Spark is explicitly mentioned.
A bullet showing clear hands-on use of Python and SQL DOES count as "yes" for
a requirement about "proficiency in Python and SQL" -- demonstrated usage is
sufficient evidence of proficiency, it does not need the literal word "proficiency".

CRITICAL RULE for credentials, licenses, and certifications: if a requirement
names a specific credential (e.g. "NJ Real Estate license", "PMP certification",
"CPA"), you may ONLY say "yes" if that exact credential is explicitly named
somewhere in the resume bullets. NEVER infer that someone holds a license or
certification just because their job duties suggest they plausibly could or
should have one -- general role fit is not evidence of holding a specific
credential. If the credential isn't named, the answer is "no", regardless of
how relevant the rest of their experience is.

Requirements:

{requirements_block}
Respond with ONLY a JSON object, no other text, no markdown formatting, matching exactly this schema:
{{"judgments": [
  {{"requirement": "<repeat requirement 1 exactly>", "match": "yes" or "partial" or "no", "evidence": "<supporting bullet, or null>", "reasoning": "<one brief sentence>"}},
  ... one entry for EVERY requirement listed above, in the same order ...
]}}"""

    token_budget = min(2000, 600 + 250 * len(requirement_candidates))

    raw = _call_llm(prompt, max_tokens=token_budget)
    cleaned = clean_llm_json(raw)

    try:
        data = json.loads(cleaned)
        return BatchRequirementJudgment(**data).judgments
    except (json.JSONDecodeError, ValidationError) as e:
        logger.warning(f"_judge_batch_once: batch judgment failed to parse ({e}); retrying with format-only correction")
        logger.debug(f"_judge_batch_once: raw response was:\n{raw}")

        retry_prompt = f"""The following text contains a JSON object, but it is
wrapped in markdown formatting or extra text that makes it invalid JSON.

Text:
{cleaned}

Extract and output ONLY the raw JSON object from that text, with no markdown
code fences, no backticks, and no other text. Do not change any of the
values -- only fix the formatting."""
        raw_retry = _call_llm(retry_prompt)
        cleaned_retry = clean_llm_json(raw_retry)
        logger.debug(f"_judge_batch_once: retry cleaned response was:\n{cleaned_retry}")

        data = json.loads(cleaned_retry)
        return BatchRequirementJudgment(**data).judgments


def judge_all_requirements(requirement_candidates: list[dict], batch_size: int = 6) -> list[RequirementJudgment]:
    """
    Public entry point. Splits requirements into smaller sub-batches (default
    6 at a time) rather than sending everything in one call.

    Why: with a large requirement list in one prompt, the model can fall
    into a REPETITION LOOP -- repeating the same one or two entries over and
    over instead of progressing through the list -- until it hits the token
    limit and produces truncated, unparseable JSON. This was observed on a
    real ~18-requirement JD. Smaller batches are less prone to this failure
    mode, need less token headroom (so truncation is also less likely), and
    if one sub-batch fails even after its internal retry, only THAT chunk's
    requirements are affected -- not the entire analysis.

    If a sub-batch still fails after its retry, we don't crash the whole
    request: those requirements get a conservative fallback judgment
    ("no", with a note that automated judgment failed) rather than losing
    the rest of the analysis.
    """
    all_judgments = []
    for i in range(0, len(requirement_candidates), batch_size):
        sub_batch = requirement_candidates[i:i + batch_size]
        try:
            all_judgments.extend(_judge_batch_once(sub_batch))
        except (json.JSONDecodeError, ValidationError) as e:
            logger.error(f"judge_all_requirements: sub-batch {i}-{i+len(sub_batch)} failed even after retry ({e}); using fallback 'no' judgment for these requirements")
            for item in sub_batch:
                all_judgments.append(
                    RequirementJudgment(
                        requirement=item["requirement"],
                        match="no",
                        evidence=None,
                        reasoning="Automated judgment could not be completed for this requirement due to a "
                                  "technical error -- treat as unverified rather than a confirmed gap.",
                    )
                )
    return all_judgments


BANNED_EMBELLISHMENT_WORDS = [
    "streamlined", "streamline", "comprehensive", "extensive", "robust",
    "cutting-edge", "efficiently", "effectively", "successfully", "expertly",
    "seamless", "seamlessly",
]

SUPPORT_PHRASES = [
    "assisted", "assist", "helped", "help", "supported", "support",
    "collaborate", "collaborated", "facilitated", "facilitate",
]

AUTHORITY_VERBS = [
    "led", "lead", "managed", "manage", "directed", "direct",
    "oversaw", "oversee", "supervised", "supervise",
]

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "by", "at", "as", "is", "are", "was", "were", "be", "been", "that",
    "this", "it", "its", "their", "from", "including",
}


def _stem(word: str) -> str:
    """
    Very lightweight suffix-stripping stemmer -- NOT a real linguistic
    stemmer, just enough to recognize that "managing"/"managed" or
    "reports"/"reporting" are the same underlying word for the purposes of
    the content-overlap check. Without this, a perfectly good rewrite that
    just changes verb tense could show as low overlap and get wrongly
    flagged as having dropped content.
    """
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z]+", text.lower())
    return {_stem(w) for w in words if w not in STOPWORDS and len(w) > 2}


def _numbers(text: str) -> set[str]:
    """Extracts all numeric tokens (including %, and decimals) from text."""
    return set(re.findall(r"\d+(?:\.\d+)?%?", text))


def verify_rewrite(original: str, improved: str) -> list[str]:
    """
    Deterministic (non-LLM) check for the failure patterns we've repeatedly
    observed the model produce despite explicit prompt instructions:
    invented embellishment words, support-verb-to-authority-verb upgrades,
    dropped/replaced original content, and FABRICATED NUMBERS/STATISTICS.
    Returns a list of violation descriptions; an empty list means the
    rewrite passed.

    The fabricated-number check is the highest priority one here: a fake
    percentage or statistic is the single most damaging thing this tool
    could hand someone (the kind of thing that gets caught in an interview),
    and it was previously enforced ONLY via prompt instructions, which have
    proven repeatedly unreliable across this project. This check catches it
    regardless of what the model does, since it doesn't depend on the model
    following instructions at all.

    This exists because prompt-only instructions have proven insufficient
    on their own -- the model keeps finding new ways to embellish despite
    explicit rules and examples. This is a "trust but verify" layer rather
    than another prompt tweak.
    """
    violations = []
    improved_lower = improved.lower()
    original_lower = original.lower()

    original_numbers = _numbers(original)
    improved_numbers = _numbers(improved)
    fabricated_numbers = improved_numbers - original_numbers
    if fabricated_numbers:
        violations.append(
            f"contains number(s)/statistic(s) not present in the original: {', '.join(sorted(fabricated_numbers))}"
        )

    for word in BANNED_EMBELLISHMENT_WORDS:
        if re.search(rf"\b{re.escape(word)}\b", improved_lower):
            violations.append(f"contains banned embellishment word '{word}'")

    has_support_in_original = any(re.search(rf"\b{p}\b", original_lower) for p in SUPPORT_PHRASES)
    has_authority_in_improved = any(re.search(rf"\b{a}\b", improved_lower) for a in AUTHORITY_VERBS)
    if has_support_in_original and has_authority_in_improved:
        violations.append("upgrades a support/collaboration verb into an authority/leadership verb")

    orig_tokens = _tokens(original)
    improved_tokens = _tokens(improved)
    if orig_tokens:
        overlap = len(orig_tokens & improved_tokens) / len(orig_tokens)
        if overlap < 0.5:
            violations.append(
                f"only {overlap:.0%} of the original's key content words are "
                f"present in the rewrite (too much dropped or replaced)"
            )

    return violations


class BulletRewrite(BaseModel):
    original: str
    improved: str
    applied_advice: str = ""
    reasoning: str = ""


def _rewrite_bullet_once(original_bullet: str, best_practice_snippets: list[str]) -> BulletRewrite:
    """
    Given a resume bullet and relevant best-practice snippets (retrieved via
    knowledge_base.query_best_practices), asks the LLM to produce an improved
    version. The rewrite is explicitly grounded in the retrieved advice rather
    than a generic "make it better" -- this is what makes it RAG rather than
    just asking the model to improve a sentence from its own general opinion.

    This is ONE attempt at ONE LLM call (plus a format-only retry if the JSON
    itself is malformed). It does not verify the CONTENT of the rewrite --
    see rewrite_bullet() for the public function that adds that check.
    """
    snippets_text = "\n".join(f"- {s}" for s in best_practice_snippets)

    prompt = f"""You are helping improve a resume bullet point.

Original bullet: "{original_bullet}"

Relevant best-practice guidance retrieved for this bullet:
{snippets_text}

Rewrite the bullet to apply this guidance. There is ONE governing principle
behind every rule below: you may only REPHRASE and RESTRUCTURE what is
already stated in the original bullet. You may never ADD anything --
whether that addition makes the bullet more specific, more vague, more
senior-sounding, or more sophisticated-sounding than the original. If a
change makes the bullet sound more impressive in ANY way that isn't a
direct, literal restatement of something already there, it is not allowed,
no matter how small the change feels.

You are ONLY allowed to:
1. Replace a weak opening phrase (e.g. "was responsible for", "helped with") with a strong action verb.
2. Reorder or tighten the existing wording for concision.
3. Remove filler words.

You are NOT allowed to:
- Add any number, statistic, team size, or percentage not in the original bullet.
- Add any outcome, result, or impact claim not stated in the original (e.g.
  do not add "improving efficiency", "increasing productivity", "streamlining
  processes" unless the original already says something equivalent).
- Upgrade a vague activity into a more specific-sounding one. If the original
  says "helping with reports", do NOT change it to "analyzing data",
  "generating insights", or any more impressive-sounding rephrasing --
  "reports" must stay "reports" (you may still fix the verb around it).
- Upgrade collaborative or supportive language into a claim of authority or
  leadership. If the original says "collaborated with", "assisted",
  "supported", or "helped", do NOT change it to "led", "directed", "managed",
  or "oversaw" -- those words claim the candidate was IN CHARGE of the
  people or team mentioned, which is a more senior claim than working
  alongside them. "Collaborate with the marketing team" must stay a
  collaboration verb (e.g. "Partnered with", "Worked with", "Coordinated
  with"), never become "Led the marketing team".
- Downgrade a specific, concrete action into a vaguer, more sophisticated-
  sounding category, and never add generalizing or embellishing qualifiers
  ("comprehensive", "extensive", "robust", "cutting-edge") that aren't in the
  original. If the original says "perform background and credit checks", do
  NOT change it to "implement a comprehensive screening process" -- name the
  same concrete action, just with a stronger verb if needed.
- Insert descriptive adjectives or adverbs that qualify or praise the nouns
  in the original (e.g. "seamless", "robust", "efficient", "successfully",
  "effectively", "expertly") unless that exact word already appears in the
  original bullet. "Tenant relations" must stay "tenant relations", not
  become "robust tenant relations"; "property inspections" must stay
  "property inspections", not "efficient property inspections". Every noun
  phrase from the original should appear in the rewrite with the SAME
  modifiers it started with -- none added, none removed.

CRITICAL: the guidance above may contain illustrative EXAMPLES with made-up
numbers or outcomes (e.g. "team of 8", "30%", "reducing turnaround time") to
demonstrate a STYLE of writing. These belong to a hypothetical example, NOT
to this candidate. Never copy them into your rewrite.

One compact example of the principle in action:
  Original: "Collaborate with marketing team to develop property listings,
    increasing occupancy by 20% in 12 months."
  Correct: "Partner with the marketing team to develop property listings,
    increasing occupancy by 20% in 12 months." (verb swapped, everything else identical)
  Incorrect: "Led the marketing team to implement a comprehensive listing
    strategy, resulting in a 20% increase in occupancy." (invents authority
    "Led", invents vague sophistication "comprehensive listing strategy")

If the original bullet is vague and there is truly nothing to tighten beyond
the verb, it is completely fine for the rewrite to still sound modest --
a small, honest improvement is correct; an impressive-sounding but invented
one is not.

Respond with ONLY a JSON object, no other text, no markdown formatting, matching exactly this schema:
{{"original": "<repeat the original bullet exactly>", "improved": "<the rewritten bullet>", "applied_advice": "<brief plain-language note on which guidance you used>", "reasoning": "<one brief sentence on what changed and why>"}}"""

    raw = _call_llm(prompt)
    cleaned = clean_llm_json(raw)

    try:
        data = json.loads(cleaned)
        return BulletRewrite(**data)
    except (json.JSONDecodeError, ValidationError) as e:
        logger.warning(f"_rewrite_bullet_once: rewrite failed to parse ({e}); retrying with format-only correction")
        logger.debug(f"_rewrite_bullet_once: raw response was:\n{raw}")

        retry_prompt = f"""The following text contains a JSON object, but it is
wrapped in markdown formatting or extra text that makes it invalid JSON.

Text:
{cleaned}

Extract and output ONLY the raw JSON object from that text, with no markdown
code fences, no backticks, and no other text. Do not change any of the
values -- only fix the formatting."""
        raw_retry = _call_llm(retry_prompt)
        cleaned_retry = clean_llm_json(raw_retry)
        logger.debug(f"_rewrite_bullet_once: retry cleaned response was:\n{cleaned_retry}")

        data = json.loads(cleaned_retry)
        return BulletRewrite(**data)


def rewrite_bullet(original_bullet: str, best_practice_snippets: list[str]) -> BulletRewrite:
    """
    Public entry point for bullet rewriting. Wraps _rewrite_bullet_once with
    a deterministic content check (verify_rewrite) since prompt instructions
    alone have repeatedly proven insufficient to prevent embellishment.

    Flow:
    1. Generate a rewrite.
    2. Verify it. If clean, return it.
    3. If violations found, retry ONCE with the specific violations named
       explicitly (more targeted than a generic "try again").
    4. If the retry still has violations, fall back to returning the
       ORIGINAL bullet unchanged, with a note explaining why -- a safe,
       honest default is better than risking a hallucinated rewrite
       reaching the user.
    """
    rewrite = _rewrite_bullet_once(original_bullet, best_practice_snippets)
    violations = verify_rewrite(original_bullet, rewrite.improved)

    if not violations:
        return rewrite

    logger.warning(f"rewrite_bullet: rewrite failed content check: {violations}")
    logger.debug(f"rewrite_bullet: rejected rewrite was: {rewrite.improved}")

    snippets_text = "\n".join(f"- {s}" for s in best_practice_snippets)
    violations_text = "\n".join(f"- {v}" for v in violations)
    correction_prompt = f"""You previously rewrote this resume bullet, but the
rewrite has specific problems that must be fixed.

Original bullet: "{original_bullet}"
Your previous rewrite: "{rewrite.improved}"

Problems with your rewrite:
{violations_text}

Relevant best-practice guidance (for context only -- do not copy any example
numbers or outcomes from it):
{snippets_text}

Produce a corrected rewrite that fixes ONLY the problems listed above. Do
not add anything not present in the original bullet. If you cannot improve
the bullet without causing one of these problems, it is fine to make only a
minimal change (e.g. just the opening verb) rather than risk the same issue again.

Respond with ONLY a JSON object, no other text, no markdown formatting, matching exactly this schema:
{{"original": "<repeat the original bullet exactly>", "improved": "<the corrected rewrite>", "applied_advice": "<brief plain-language note>", "reasoning": "<one brief sentence>"}}"""

    raw = _call_llm(correction_prompt)
    cleaned = clean_llm_json(raw)

    try:
        data = json.loads(cleaned)
        corrected = BulletRewrite(**data)
    except (json.JSONDecodeError, ValidationError) as e:
        logger.error(f"rewrite_bullet: correction attempt failed to parse ({e}); falling back to original bullet")
        return BulletRewrite(
            original=original_bullet,
            improved=original_bullet,
            applied_advice="Automatic rewrite could not be safely verified; showing original unchanged.",
            reasoning=f"Verification failed: {'; '.join(violations)}",
        )

    remaining_violations = verify_rewrite(original_bullet, corrected.improved)
    if remaining_violations:
        logger.error(f"rewrite_bullet: correction still has violations ({remaining_violations}); falling back to original bullet")
        return BulletRewrite(
            original=original_bullet,
            improved=original_bullet,
            applied_advice="Automatic rewrite could not be safely verified after retry; showing original unchanged.",
            reasoning=f"Remaining issues: {'; '.join(remaining_violations)}",
        )

    return corrected


if __name__ == "__main__":
    # Test case 1: the false positive our embedding threshold missed
    requirement_1 = "Familiarity with distributed data processing frameworks (e.g. Spark)."
    candidates_1 = [
        "Built and maintained ETL pipelines in Python and SQL, processing over 2TB of data daily.",
    ]
    print(f"--- Test 1: '{requirement_1}' ---")
    result_1 = judge_requirement(requirement_1, candidates_1)
    print(result_1.model_dump_json(indent=2))

    # Test case 2: a genuine match, should come back match='yes'
    requirement_2 = "Design, build, and maintain scalable ETL/ELT pipelines using Python and SQL."
    candidates_2 = [
        "Built and maintained ETL pipelines in Python and SQL, processing over 2TB of data daily.",
    ]
    print(f"\n--- Test 2: '{requirement_2}' ---")
    result_2 = judge_requirement(requirement_2, candidates_2)
    print(result_2.model_dump_json(indent=2))

    # --- End-to-end batch test using the real JD + resume bullets ---
    from jd_matcher import SAMPLE_JD, chunk_job_description, retrieve_requirement_candidates

    jd_chunks = chunk_job_description(SAMPLE_JD)
    test_bullets = [
        "Built and maintained ETL pipelines in Python and SQL, processing over 2TB of data daily.",
        "Used Tableau to create dashboards for executive reporting.",
        "Managed a team of 5 customer service representatives.",
    ]
    candidates = retrieve_requirement_candidates(jd_chunks, test_bullets, k=2)

    print("\n\n--- Batch judgment across all 14 JD requirements (single LLM call) ---")
    judgments = judge_all_requirements(candidates)

    yes_count = sum(1 for j in judgments if j.match == "yes")
    partial_count = sum(1 for j in judgments if j.match == "partial")
    no_count = sum(1 for j in judgments if j.match == "no")
    print(f"\n{yes_count} yes / {partial_count} partial / {no_count} no  (out of {len(judgments)})\n")

    for j in judgments:
        print(f"[{j.match.upper()}] {j.requirement}")
        print(f"    reasoning: {j.reasoning}")
        if j.evidence:
            print(f"    evidence: {j.evidence}")
        print()

    # --- Test bullet rewriting ---
    from knowledge_base import query_best_practices

    print("\n\n--- Bullet rewriting test ---")
    weak_bullet = "Was responsible for managing the team and helping with reports."
    snippets = query_best_practices(weak_bullet, k=3)

    print(f"Original: {weak_bullet}")
    print("Retrieved best-practice snippets used as context:")
    for s in snippets:
        print(f"  - {s}")

    rewrite = rewrite_bullet(weak_bullet, snippets)
    print(f"\nImproved: {rewrite.improved}")
    print(f"Applied advice: {rewrite.applied_advice}")
    print(f"Reasoning: {rewrite.reasoning}")
