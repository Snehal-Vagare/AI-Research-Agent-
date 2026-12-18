import re

from gemini_client import generate_text


def check_research_sufficiency(
    topic,
    research_questions,
    evaluated_sources
):
    """
    Determine whether enough reliable research has been collected
    to generate the final report.
    """

    # --------------------------------------------------
    # Prepare research questions
    # --------------------------------------------------

    questions_text = "\n".join(
        f"{i + 1}. {question}"
        for i, question in enumerate(research_questions)
    )

    # --------------------------------------------------
    # Prepare source information
    # --------------------------------------------------

    source_summary = []

    for i, source in enumerate(evaluated_sources, start=1):

        source_summary.append(
            f"""
SOURCE {i}
Title: {source.get("title", "Unknown")}
URL: {source.get("url", "Unknown")}
Relevance: {source.get("relevance", "UNKNOWN")}
Credibility: {source.get("credibility", "UNKNOWN")}
Evidence Quality: {source.get("evidence_quality", "UNKNOWN")}
Accepted: {source.get("accepted", False)}
"""
        )

    sources_text = "\n".join(source_summary)

    # --------------------------------------------------
    # Gemini prompt
    # --------------------------------------------------

    prompt = f"""
You are a research quality-control agent.

Research topic:
{topic}

Research questions:
{questions_text}

Evaluated sources:
{sources_text}

Determine whether the current research is sufficient to generate a
reliable college-level research report.

Check:

1. Whether all research questions have adequate source coverage.
2. Whether enough credible sources are available.
3. Whether important research areas are missing.
4. Whether too many sources have low credibility.
5. Whether the available evidence is strong enough.
6. Whether additional research would materially improve the report.

Return EXACTLY this structure:

SUFFICIENT: YES or NO

REASON:
<short explanation>

MISSING AREAS:
<one missing area per line, or None>

NEW SEARCH NEEDED:
YES or NO

Rules:

- Answer YES only when all major research questions have adequate coverage.
- If important research questions are not covered, answer NO.
- If important areas are missing, list them under MISSING AREAS.
- Put each missing area on a separate line.
- If no areas are missing, write None.
- If more web research is required, NEW SEARCH NEEDED must be YES.
- Do not invent evidence.
- Keep the response concise.
"""

    # --------------------------------------------------
    # Generate response
    # --------------------------------------------------

    result = generate_text(prompt)

    if result is None:

        return """
SUFFICIENT: NO

REASON:
Unable to verify research sufficiency.

MISSING AREAS:
Unknown

NEW SEARCH NEEDED:
YES
"""

    return result.strip()


def parse_sufficiency_result(result):
    """
    Parse the Gemini sufficiency response.

    Returns:

    {
        "sufficient": True/False,
        "missing_areas": [...],
        "new_search_needed": True/False
    }
    """

    # --------------------------------------------------
    # Default values
    # --------------------------------------------------

    sufficient = False
    missing_areas = []
    new_search_needed = False

    # --------------------------------------------------
    # Parse SUFFICIENT
    # --------------------------------------------------

    sufficient_match = re.search(
        r"SUFFICIENT\s*:\s*(YES|NO)",
        result,
        re.IGNORECASE
    )

    if sufficient_match:

        sufficient = (
            sufficient_match.group(1).upper() == "YES"
        )

    # --------------------------------------------------
    # Parse NEW SEARCH NEEDED
    # --------------------------------------------------

    new_search_match = re.search(
        r"NEW\s+SEARCH\s+NEEDED\s*:\s*(YES|NO)",
        result,
        re.IGNORECASE
    )

    if new_search_match:

        new_search_needed = (
            new_search_match.group(1).upper() == "YES"
        )

    # --------------------------------------------------
    # Parse MISSING AREAS
    # --------------------------------------------------

    missing_match = re.search(
        r"MISSING\s+AREAS\s*:\s*(.*?)(?=\n\s*NEW\s+SEARCH\s+NEEDED\s*:)",
        result,
        re.IGNORECASE | re.DOTALL
    )

    if missing_match:

        missing_text = missing_match.group(1).strip()

        if missing_text and missing_text.upper() != "NONE":

            for line in missing_text.splitlines():

                cleaned = line.strip()

                # Remove bullets/numbers
                cleaned = re.sub(
                    r"^[\-\u2022\*\d\.\)\s]+",
                    "",
                    cleaned
                ).strip()

                if cleaned:
                    missing_areas.append(cleaned)

    # --------------------------------------------------
    # Return result
    # --------------------------------------------------

    return {
        "sufficient": sufficient,
        "missing_areas": missing_areas,
        "new_search_needed": new_search_needed
    }


# ======================================================
# TEST
# ======================================================

if __name__ == "__main__":

    print("=" * 70)
    print("RESEARCH SUFFICIENCY TEST")
    print("=" * 70)

    # --------------------------------------------------
    # Test topic
    # --------------------------------------------------

    topic = "Impact of Artificial Intelligence on Healthcare"

    # --------------------------------------------------
    # Test research questions
    # --------------------------------------------------

    research_questions = [

        "How is AI being used for medical diagnosis?",

        "How does AI improve patient monitoring and healthcare management?",

        "How is AI being used in surgical procedures?",

        "What regulatory and privacy issues are associated with healthcare AI?",

        "What barriers and biases affect AI implementation in healthcare?"

    ]

    # --------------------------------------------------
    # Test evaluated sources
    # --------------------------------------------------

    evaluated_sources = [

        {
            "title": "Artificial Intelligence in Medical Diagnosis",

            "url": "https://example.com/diagnosis",

            "relevance": "HIGH",

            "credibility": "HIGH",

            "evidence_quality": "HIGH",

            "accepted": True
        },

        {
            "title": "AI for Patient Monitoring",

            "url": "https://example.com/monitoring",

            "relevance": "HIGH",

            "credibility": "HIGH",

            "evidence_quality": "HIGH",

            "accepted": True
        }

    ]

    # --------------------------------------------------
    # Run sufficiency check
    # --------------------------------------------------

    print("\nChecking research sufficiency...")

    result = check_research_sufficiency(
        topic,
        research_questions,
        evaluated_sources
    )

    # --------------------------------------------------
    # Display raw result
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("SUFFICIENCY RESULT")
    print("=" * 70)

    print(result)

    # --------------------------------------------------
    # Parse result
    # --------------------------------------------------

    parsed = parse_sufficiency_result(result)

    # --------------------------------------------------
    # Display parsed result
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("PARSED RESULT")
    print("=" * 70)

    print(f"Sufficient: {parsed['sufficient']}")

    print("Missing areas:")

    if parsed["missing_areas"]:

        for area in parsed["missing_areas"]:
            print(f"- {area}")

    else:

        print("None")

    print(
        f"New search needed: "
        f"{parsed['new_search_needed']}"
    )

    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)