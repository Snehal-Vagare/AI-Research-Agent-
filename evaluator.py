import json
import re

from gemini_client import generate_text


# ============================================================
# PREPARE SOURCE CONTENT
# ============================================================

def prepare_source_content(content, max_chars=12000):
    """
    Limit the amount of source text sent to Gemini.

    This prevents extremely large web pages from consuming
    unnecessary model context.
    """

    if not content:
        return ""

    content = content.strip()

    if len(content) <= max_chars:
        return content

    return content[:max_chars] + "\n[CONTENT TRUNCATED]"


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
# NORMALIZE EVALUATION
# ============================================================

def normalize_evaluation(evaluation):
    """
    Ensure the evaluation dictionary always contains
    the expected fields.
    """

    if not isinstance(evaluation, dict):
        return None

    return {
        "relevance": evaluation.get(
            "relevance",
            "LOW"
        ),

        "credibility": evaluation.get(
            "credibility",
            "LOW"
        ),

        "recency": evaluation.get(
            "recency",
            "UNKNOWN"
        ),

        "source_type": evaluation.get(
            "source_type",
            "UNKNOWN"
        ),

        "evidence_quality": evaluation.get(
            "evidence_quality",
            "LOW"
        ),

        "reason": evaluation.get(
            "reason",
            ""
        ),

        "accepted": evaluation.get(
            "accepted",
            False
        )
    }


# ============================================================
# FALLBACK EVALUATION
# ============================================================

def fallback_evaluation():
    """
    Safe evaluation used if Gemini cannot evaluate a source.

    A failed evaluation must NOT cause the source to be
    automatically accepted.
    """

    return {
        "relevance": "LOW",
        "credibility": "LOW",
        "recency": "UNKNOWN",
        "source_type": "UNKNOWN",
        "evidence_quality": "LOW",
        "reason": "Source evaluation failed.",
        "accepted": False
    }


# ============================================================
# EVALUATE ONE SOURCE
# ============================================================

def evaluate_source(
    topic,
    source
):
    """
    Evaluate one web source for:

    - relevance
    - credibility
    - recency
    - source type
    - evidence quality

    The source is accepted only when it meets the
    required quality criteria.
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

    prompt = f"""
You are a strict research-source evaluation agent.

Your task is to evaluate ONE web source for a college-level
research report.

==================================================
RESEARCH TOPIC
==================================================

{topic}

==================================================
SOURCE
==================================================

TITLE:
{title}

URL:
{url}

CONTENT:
{content}

==================================================
EVALUATION CRITERIA
==================================================

Evaluate the source using the following criteria.

1. RELEVANCE

Determine whether the source directly provides useful
information for the research topic.

Use one of:

HIGH
MEDIUM
LOW


2. CREDIBILITY

Evaluate the reliability of the source.

Use one of:

HIGH
MEDIUM
LOW

IMPORTANT:

HIGH credibility should generally be reserved for sources
such as:

- Government agencies
- Official health authorities
- Universities and research institutions
- Peer-reviewed academic journals
- Established professional medical organizations
- Major recognized scientific organizations

MEDIUM credibility may include:

- Established healthcare organizations
- Reputable professional publications
- Major industry organizations
- Well-established informational sources

LOW credibility includes:

- Personal blogs
- Promotional websites
- Marketing pages
- Unverified websites
- Anonymous sources
- Sources with unclear authorship
- Sources that make claims without supporting evidence


3. SOURCE TYPE

Identify the most appropriate source type.

Choose one:

PEER_REVIEWED_JOURNAL
GOVERNMENT_SOURCE
UNIVERSITY_OR_RESEARCH_INSTITUTION
PROFESSIONAL_ORGANIZATION
HEALTHCARE_ORGANIZATION
INDUSTRY_REPORT
NEWS_OR_MEDIA
COMMERCIAL_WEBSITE
BLOG
UNKNOWN


4. RECENCY

Determine whether the source appears current or
contains a publication/update date.

Use one of:

CURRENT
RECENT
OLD
UNKNOWN


5. EVIDENCE QUALITY

Evaluate whether the source provides evidence that can
actually support a research report.

Use one of:

HIGH
MEDIUM
LOW

HIGH evidence quality may include:

- Research findings
- Statistics
- Clinical evidence
- Systematic reviews
- Peer-reviewed studies
- Government data
- Clearly documented evidence

LOW evidence quality includes:

- Opinions
- Marketing claims
- Unsupported statements
- General promotional material


6. ACCEPTANCE

A source should normally be accepted only when:

- It is relevant to the topic.
- It provides useful evidence.
- It is reasonably credible.

Do NOT accept a source simply because it discusses the topic.

A commercial or promotional page should normally NOT be
accepted as a high-quality research source.

A source with unclear credibility should NOT automatically
be treated as highly credible.

==================================================
IMPORTANT
==================================================

Do not judge credibility only from the title.

Use the URL, source content, organization, authorship,
publication information, and evidence available in the
source.

Do not invent publication details.

If the source does not provide enough information to
establish its credibility, use UNKNOWN or LOW instead of
guessing.

==================================================
OUTPUT
==================================================

Return ONLY valid JSON.

Use exactly this structure:

{{
    "relevance": "HIGH",
    "credibility": "HIGH",
    "recency": "CURRENT",
    "source_type": "GOVERNMENT_SOURCE",
    "evidence_quality": "HIGH",
    "reason": "Short explanation of the evaluation.",
    "accepted": true
}}

Rules:

- relevance must be HIGH, MEDIUM, or LOW.
- credibility must be HIGH, MEDIUM, or LOW.
- recency must be CURRENT, RECENT, OLD, or UNKNOWN.
- source_type must be one of the allowed source types.
- evidence_quality must be HIGH, MEDIUM, or LOW.
- accepted must be true or false.
- Do not use Markdown.
- Do not add text outside the JSON.
"""

    result = generate_text(
        prompt
    )

    if not result:
        return fallback_evaluation()

    try:

        cleaned = clean_json_response(
            result
        )

        evaluation = json.loads(
            cleaned
        )

        normalized = normalize_evaluation(
            evaluation
        )

        if normalized is None:
            return fallback_evaluation()

        return normalized

    except Exception as e:

        print(
            "Evaluation parsing failed:",
            type(e).__name__
        )

        return fallback_evaluation()


# ============================================================
# EVALUATE MULTIPLE SOURCES
# ============================================================

def evaluate_sources(
    topic,
    sources
):
    """
    Evaluate all collected sources.
    """

    evaluated_sources = []

    print("\n" + "=" * 70)
    print("SOURCE EVALUATION")
    print("=" * 70)

    print(
        f"Sources to evaluate: {len(sources)}"
    )

    for i, source in enumerate(
        sources,
        start=1
    ):

        print("\n" + "-" * 70)

        print(
            f"EVALUATING SOURCE {i}/{len(sources)}"
        )

        print("-" * 70)

        print(
            "Title:",
            source.get("title", "")
        )

        print(
            "URL:",
            source.get("url", "")
        )

        evaluation = evaluate_source(
            topic,
            source
        )

        evaluated_source = {
            **source,
            "evaluation": evaluation
        }

        evaluated_sources.append(
            evaluated_source
        )

        print(
            "Relevance:",
            evaluation.get(
                "relevance"
            )
        )

        print(
            "Credibility:",
            evaluation.get(
                "credibility"
            )
        )

        print(
            "Source type:",
            evaluation.get(
                "source_type"
            )
        )

        print(
            "Evidence quality:",
            evaluation.get(
                "evidence_quality"
            )
        )

        print(
            "Accepted:",
            evaluation.get(
                "accepted"
            )
        )

    print("\n" + "=" * 70)
    print("SOURCE EVALUATION COMPLETE")
    print("=" * 70)

    return evaluated_sources


# ============================================================
# FILTER ACCEPTED SOURCES
# ============================================================

def filter_accepted_sources(
    evaluated_sources
):
    """
    Keep only sources that satisfy the quality rules.

    This performs a second deterministic check rather than
    trusting the LLM's 'accepted' field alone.
    """

    accepted = []

    for source in evaluated_sources:

        evaluation = source.get(
            "evaluation",
            {}
        )

        relevance = evaluation.get(
            "relevance",
            "LOW"
        ).upper()

        credibility = evaluation.get(
            "credibility",
            "LOW"
        ).upper()

        evidence_quality = evaluation.get(
            "evidence_quality",
            "LOW"
        ).upper()

        accepted_by_model = evaluation.get(
            "accepted",
            False
        )

        # ----------------------------------------------------
        # STRICT ACCEPTANCE RULE
        # ----------------------------------------------------
        #
        # Accept when:
        #
        # HIGH relevance
        # AND
        # credibility is HIGH or MEDIUM
        # AND
        # evidence quality is HIGH or MEDIUM
        #
        # OR:
        #
        # MEDIUM relevance
        # + HIGH credibility
        # + HIGH evidence quality
        #
        # ----------------------------------------------------

        strict_acceptance = (
            (
                relevance == "HIGH"
                and credibility in {
                    "HIGH",
                    "MEDIUM"
                }
                and evidence_quality in {
                    "HIGH",
                    "MEDIUM"
                }
            )
            or
            (
                relevance == "MEDIUM"
                and credibility == "HIGH"
                and evidence_quality == "HIGH"
            )
        )

        if (
            accepted_by_model
            and strict_acceptance
        ):

            accepted.append(
                source
            )

    print("\n" + "=" * 70)
    print("ACCEPTED SOURCES")
    print("=" * 70)

    print(
        f"Evaluated sources: "
        f"{len(evaluated_sources)}"
    )

    print(
        f"Accepted sources: "
        f"{len(accepted)}"
    )

    return accepted


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("SOURCE EVALUATOR TEST")
    print("=" * 70)

    topic = (
        "Impact of Artificial Intelligence "
        "on Healthcare"
    )

    test_source = {
        "title": (
            "Artificial Intelligence in Healthcare"
        ),

        "url": (
            "https://example.com/"
        ),

        "content": """
        Artificial intelligence is increasingly being
        used in healthcare for medical imaging, clinical
        decision support, patient monitoring, and other
        applications.
        """
    }

    print(
        "\nEvaluating test source..."
    )

    evaluation = evaluate_source(
        topic,
        test_source
    )

    print("\n" + "=" * 70)
    print("EVALUATION RESULT")
    print("=" * 70)

    print(
        json.dumps(
            evaluation,
            indent=4
        )
    )