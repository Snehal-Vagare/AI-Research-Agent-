import json

from gemini_client import generate_text


# ============================================================
# CLEAN GEMINI JSON RESPONSE
# ============================================================

def clean_json_response(text):
    """
    Remove Markdown code fences if Gemini returns JSON
    inside ```json ... ``` blocks.
    """

    if not text:
        return ""

    text = text.strip()

    if text.startswith("```json"):
        text = text[7:]

    elif text.startswith("```"):
        text = text[3:]

    if text.endswith("```"):
        text = text[:-3]

    return text.strip()


# ============================================================
# PREPARE SOURCE CONTENT
# ============================================================

def prepare_source_content(
    content,
    max_chars=12000
):
    """
    Limit source content before sending it to Gemini.
    """

    if not content:
        return ""

    content = content.strip()

    if len(content) <= max_chars:
        return content

    return (
        content[:max_chars]
        + "\n[CONTENT TRUNCATED]"
    )


# ============================================================
# VALIDATE CLAIM
# ============================================================

def validate_claim(claim):
    """
    Make sure an extracted claim has the required fields.
    """

    required_fields = [
        "claim",
        "evidence",
        "research_question_number",
        "research_question",
        "evidence_type",
        "section",
        "confidence"
    ]

    for field in required_fields:

        if field not in claim:
            return False

    return True


# ============================================================
# EXTRACT EVIDENCE
# ============================================================

def extract_evidence(
    source,
    research_questions
):
    """
    Extract important factual claims and supporting
    evidence from one source.

    Each claim is connected to exactly one research question.
    """

    title = source.get(
        "title",
        ""
    )

    url = source.get(
        "url",
        ""
    )

    content = prepare_source_content(
        source.get(
            "content",
            ""
        )
    )

    # --------------------------------------------------------
    # PREPARE RESEARCH QUESTIONS
    # --------------------------------------------------------

    questions_text = ""

    for i, question in enumerate(
        research_questions,
        start=1
    ):

        questions_text += (
            f"{i}. {question}\n"
        )

    # --------------------------------------------------------
    # PROMPT
    # --------------------------------------------------------

    prompt = f"""
You are an evidence extraction agent in an autonomous
research system.

Your task is to extract factual claims and supporting
evidence from ONE research source.

You must also determine which research question each
claim helps answer.

==================================================
RESEARCH QUESTIONS
==================================================

{questions_text}

==================================================
SOURCE INFORMATION
==================================================

SOURCE TITLE:
{title}

SOURCE URL:
{url}

SOURCE CONTENT:
{content}

==================================================
TASK
==================================================

Extract only information that is actually supported
by the provided source content.

For every important claim:

1. Write the factual claim.
2. Extract the supporting evidence from the source.
3. Identify which research question the claim helps answer.
4. Identify the evidence type.
5. Identify the relevant section or context.
6. Give a confidence level.

==================================================
EVIDENCE TYPES
==================================================

Use one of:

STATISTIC
FINDING
FACT
POLICY
LIMITATION

==================================================
CONFIDENCE
==================================================

Use one of:

HIGH
MEDIUM
LOW

HIGH confidence means the source clearly and directly
supports the claim.

MEDIUM confidence means the source provides reasonable
support but the evidence is less direct.

LOW confidence means the information is weakly supported.

==================================================
OUTPUT
==================================================

Return ONLY valid JSON.

Use exactly this structure:

{{
    "source_title": "{title}",
    "source_url": "{url}",
    "claims": [
        {{
            "claim": "A clear factual claim supported by the source.",
            "evidence": "Specific evidence supporting the claim.",
            "research_question_number": 1,
            "research_question": "The research question this claim helps answer.",
            "evidence_type": "FINDING",
            "section": "Relevant section or context if available",
            "confidence": "HIGH"
        }}
    ]
}}

==================================================
IMPORTANT RULES
==================================================

- Extract between 3 and 8 important claims when the
  source contains enough relevant information.
- Do not invent information.
- Do not add facts from your own knowledge.
- Do not make unsupported conclusions.
- Every claim must be supported by the provided source.
- Prefer specific evidence over vague statements.
- Extract important statistics when present.
- Include units, percentages, dates, or sample sizes
  when available.
- Identify limitations when the source explicitly
  mentions them.
- A claim can be connected to only ONE research question.
- If a claim does not clearly answer any research
  question, do not include it.
- The research_question_number must correspond to one
  of the research questions provided above.
- If a section name is not available, use
  "Not specified".
- Confidence must reflect how clearly the source
  supports the claim.
- Do not use information that is not present in
  the source content.
- Do not combine information from other sources.
- Do not guess missing statistics.
- Do not exaggerate the source's findings.
- Return valid JSON only.
"""

    # --------------------------------------------------------
    # CALL GEMINI
    # --------------------------------------------------------

    result = generate_text(
        prompt
    )

    if not result:

        return {
            "source_title": title,
            "source_url": url,
            "claims": []
        }

    # --------------------------------------------------------
    # PARSE JSON
    # --------------------------------------------------------

    try:

        cleaned = clean_json_response(
            result
        )

        data = json.loads(
            cleaned
        )

        if not isinstance(
            data,
            dict
        ):

            raise ValueError(
                "Gemini response is not a JSON object."
            )

        claims = data.get(
            "claims",
            []
        )

        if not isinstance(
            claims,
            list
        ):

            claims = []

        # ----------------------------------------------------
        # VALIDATE CLAIMS
        # ----------------------------------------------------

        valid_claims = []

        for claim in claims:

            if not isinstance(
                claim,
                dict
            ):

                continue

            if validate_claim(
                claim
            ):

                valid_claims.append(
                    claim
                )

        # Limit to 8 claims
        valid_claims = valid_claims[:8]

        return {
            "source_title": title,
            "source_url": url,
            "claims": valid_claims
        }

    except Exception as e:

        print(
            "Evidence parsing failed:",
            type(e).__name__
        )

        return {
            "source_title": title,
            "source_url": url,
            "claims": []
        }


# ============================================================
# EXTRACT EVIDENCE FROM MULTIPLE SOURCES
# ============================================================

def extract_evidence_from_sources(
    accepted_sources,
    research_questions
):
    """
    Extract evidence from all accepted sources.
    """

    all_evidence = []

    print("\n" + "=" * 70)
    print("EVIDENCE EXTRACTION")
    print("=" * 70)

    print(
        f"Accepted sources: "
        f"{len(accepted_sources)}"
    )

    for i, source in enumerate(
        accepted_sources,
        start=1
    ):

        print("\n" + "-" * 70)

        print(
            f"EXTRACTING EVIDENCE "
            f"FROM SOURCE {i}/{len(accepted_sources)}"
        )

        print("-" * 70)

        print(
            "Title:",
            source.get(
                "title",
                ""
            )
        )

        evidence = extract_evidence(
            source,
            research_questions
        )

        all_evidence.append(
            evidence
        )

        print(
            "Claims extracted:",
            len(
                evidence.get(
                    "claims",
                    []
                )
            )
        )

    print("\n" + "=" * 70)
    print("EVIDENCE EXTRACTION COMPLETE")
    print("=" * 70)

    total_claims = sum(
        len(
            item.get(
                "claims",
                []
            )
        )
        for item in all_evidence
    )

    print(
        f"Evidence records: {len(all_evidence)}"
    )

    print(
        f"Total claims: {total_claims}"
    )

    return all_evidence


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("EVIDENCE EXTRACTION TEST")
    print("=" * 70)

    test_questions = [

        "How does artificial intelligence improve medical diagnosis?",

        "How is AI used for patient monitoring?",

        "How does AI affect surgical procedures?",

        "What regulatory and privacy issues are associated with healthcare AI?",

        "What barriers and biases affect AI implementation in healthcare?"
    ]

    test_source = {

        "title": (
            "Artificial Intelligence in Healthcare"
        ),

        "url": (
            "https://example.com/ai-healthcare"
        ),

        "content": """
        Artificial intelligence is increasingly being
        used in healthcare.

        Machine learning systems can assist clinicians
        in analyzing medical images.

        AI systems may also support patient monitoring
        and clinical decision-making.

        However, healthcare AI systems can introduce
        privacy concerns and algorithmic bias.

        Researchers have emphasized the importance of
        representative datasets when developing
        healthcare AI systems.
        """
    }

    print(
        "\nExtracting evidence..."
    )

    evidence = extract_evidence(
        test_source,
        test_questions
    )

    print("\n" + "=" * 70)
    print("EVIDENCE RESULT")
    print("=" * 70)

    print(
        json.dumps(
            evidence,
            indent=4
        )
    )