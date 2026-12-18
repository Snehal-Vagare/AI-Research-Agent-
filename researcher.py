import os
import time

from dotenv import load_dotenv
from google import genai

from web_search import search_web
from evaluator import evaluate_sources
from sufficiency import check_research_sufficiency
from writer import generate_report


# ============================================================
# GEMINI SETUP
# ============================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file.")

client = genai.Client(api_key=api_key)


# ============================================================
# GEMINI MODEL FALLBACK
# ============================================================

MODELS_TO_TRY = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite"
]


# ============================================================
# GENERATE INITIAL SEARCH QUERIES
# ============================================================

def generate_search_queries(topic, research_questions):

    prompt = f"""
You are a research assistant.

Research topic:
{topic}

Research questions:
{research_questions}

Create 5 focused web search queries that will help answer
these research questions.

Rules:
- Queries must be specific to the research topic.
- Prefer peer-reviewed papers, government sources,
  scientific organizations, universities, and authoritative
  medical sources.
- Do not search for general definitions.
- Each query should focus on a different research area.
- Return ONLY the 5 search queries, one per line.
"""

    for model in MODELS_TO_TRY:

        print(f"\nTrying model: {model}")

        for attempt in range(3):

            try:

                response = client.models.generate_content(
                    model=model,
                    contents=prompt
                )

                queries = []

                for line in response.text.splitlines():

                    line = line.strip()

                    if line:

                        line = line.lstrip(
                            "0123456789.-) "
                        )

                        queries.append(line)

                return queries[:5]

            except Exception as e:

                print(
                    f"Attempt {attempt + 1} failed: "
                    f"{type(e).__name__}"
                )

                if attempt < 2:

                    print("Retrying...")
                    time.sleep(3)

                else:

                    print(
                        f"{model} unavailable."
                    )

    raise RuntimeError(
        "All Gemini models are currently unavailable."
    )


# ============================================================
# GENERATE ADDITIONAL SEARCH QUERIES
# ============================================================

def generate_additional_queries(
    topic,
    missing_areas
):

    prompt = f"""
You are a research assistant.

Research topic:
{topic}

The previous research round found that some important
information is still missing.

Missing research areas:
{missing_areas}

Create 3 focused web search queries specifically designed
to find reliable information about these missing areas.

Rules:

- Focus only on the missing areas.
- Prefer peer-reviewed papers, government agencies,
  universities, scientific organizations, and authoritative
  medical sources.
- Avoid generic searches.
- Avoid repeating searches that are already likely to have
  been performed.
- Each query should target a different missing aspect.
- Return ONLY the 3 search queries, one per line.
"""

    for model in MODELS_TO_TRY:

        print(
            f"\nTrying model for additional queries: "
            f"{model}"
        )

        for attempt in range(3):

            try:

                response = client.models.generate_content(
                    model=model,
                    contents=prompt
                )

                queries = []

                for line in response.text.splitlines():

                    line = line.strip()

                    if line:

                        line = line.lstrip(
                            "0123456789.-) "
                        )

                        queries.append(line)

                return queries[:3]

            except Exception as e:

                print(
                    f"Attempt {attempt + 1} failed: "
                    f"{type(e).__name__}"
                )

                if attempt < 2:

                    print("Retrying...")
                    time.sleep(3)

                else:

                    print(
                        f"{model} unavailable."
                    )

    return []


# ============================================================
# FILTER AND DEDUPLICATE SOURCES
# ============================================================

def filter_sources(evaluated_sources):

    accepted_sources = []

    seen_urls = set()

    for source in evaluated_sources:

        evaluation = source["evaluation"].lower()

        # ----------------------------------------------------
        # Extract credibility
        # ----------------------------------------------------

        credibility = "unknown"

        if "credibility: high" in evaluation:

            credibility = "high"

        elif "credibility: medium" in evaluation:

            credibility = "medium"

        elif "credibility: low" in evaluation:

            credibility = "low"

        # ----------------------------------------------------
        # Extract evidence quality
        # ----------------------------------------------------

        evidence_quality = "unknown"

        if "evidence quality: high" in evaluation:

            evidence_quality = "high"

        elif "evidence quality: medium" in evaluation:

            evidence_quality = "medium"

        elif "evidence quality: low" in evaluation:

            evidence_quality = "low"

        # ----------------------------------------------------
        # Check whether evaluator recommends source
        # ----------------------------------------------------

        use_in_report = (
            "use in report: yes"
            in evaluation
        )

        # ----------------------------------------------------
        # Normalize URL
        # ----------------------------------------------------

        url = (
            source["url"]
            .rstrip("/")
            .lower()
        )

        # ----------------------------------------------------
        # Accept only sufficiently reliable sources
        # ----------------------------------------------------

        if (
            use_in_report
            and credibility in ["high", "medium"]
            and evidence_quality in ["high", "medium"]
            and url not in seen_urls
        ):

            accepted_sources.append(source)

            seen_urls.add(url)

    return accepted_sources


# ============================================================
# PARSE SUFFICIENCY RESULT
# ============================================================

def parse_sufficiency_result(result):

    sufficient = False

    missing_areas = "None"

    new_search_needed = False

    lines = result.splitlines()

    for line in lines:

        line = line.strip()

        upper_line = line.upper()

        # ----------------------------------------------------
        # SUFFICIENT
        # ----------------------------------------------------

        if upper_line.startswith(
            "SUFFICIENT:"
        ):

            value = (
                line
                .split(":", 1)[1]
                .strip()
                .upper()
            )

            if value == "YES":

                sufficient = True

            else:

                sufficient = False

        # ----------------------------------------------------
        # MISSING AREAS
        # ----------------------------------------------------

        elif upper_line.startswith(
            "MISSING AREAS:"
        ):

            missing_areas = (
                line
                .split(":", 1)[1]
                .strip()
            )

        # ----------------------------------------------------
        # NEW SEARCH NEEDED
        # ----------------------------------------------------

        elif upper_line.startswith(
            "NEW SEARCH NEEDED:"
        ):

            value = (
                line
                .split(":", 1)[1]
                .strip()
                .upper()
            )

            if value == "YES":

                new_search_needed = True

            else:

                new_search_needed = False

    return {
        "sufficient": sufficient,
        "missing_areas": missing_areas,
        "new_search_needed": new_search_needed
    }


# ============================================================
# PRINT SOURCES
# ============================================================

def print_sources(
    title,
    sources
):

    print("\n")
    print("=" * 80)
    print(title)
    print("=" * 80)

    for i, source in enumerate(
        sources,
        start=1
    ):

        print(
            f"\nSOURCE {i}"
        )

        print("-" * 60)

        print(
            "TITLE:",
            source["title"]
        )

        print(
            "URL:",
            source["url"]
        )


# ============================================================
# SEARCH FOR QUERIES
# ============================================================

def search_queries(
    queries,
    existing_sources
):

    new_sources = []

    existing_urls = set()

    # --------------------------------------------------------
    # Collect URLs already known
    # --------------------------------------------------------

    for source in existing_sources:

        url = (
            source["url"]
            .rstrip("/")
            .lower()
        )

        existing_urls.add(url)

    # --------------------------------------------------------
    # Search each query
    # --------------------------------------------------------

    for query in queries:

        print("\n")
        print("=" * 80)

        print(
            "SEARCHING:",
            query
        )

        print("=" * 80)

        try:

            results = search_web(
                query,
                max_results=3
            )

        except Exception as e:

            print(
                "Search failed:",
                type(e).__name__
            )

            continue

        # ----------------------------------------------------
        # Process results
        # ----------------------------------------------------

        for result in results:

            url = (
                result["url"]
                .rstrip("/")
                .lower()
            )

            # -----------------------------------------------
            # Skip duplicate URL
            # -----------------------------------------------

            if url in existing_urls:

                print(
                    "Skipping duplicate:",
                    result["title"]
                )

                continue

            source = {

                "query": query,

                "title": result["title"],

                "url": result["url"],

                "content": result["content"]
            }

            new_sources.append(source)

            existing_urls.add(url)

    return new_sources


# ============================================================
# AUTONOMOUS RESEARCH LOOP
# ============================================================

def research_loop(
    topic,
    research_questions,
    max_iterations=3
):

    print("\n")
    print("#" * 80)
    print("STARTING AUTONOMOUS RESEARCH")
    print("#" * 80)

    # ========================================================
    # INITIAL QUERY GENERATION
    # ========================================================

    print(
        "\nGenerating initial search queries..."
    )

    queries = generate_search_queries(
        topic,
        research_questions
    )

    print(
        "\nGenerated Search Queries:"
    )

    for i, query in enumerate(
        queries,
        start=1
    ):

        print(
            f"{i}. {query}"
        )

    # ========================================================
    # INITIAL WEB SEARCH
    # ========================================================

    all_sources = search_queries(
        queries,
        []
    )

    print(
        f"\nInitial sources collected: "
        f"{len(all_sources)}"
    )

    # ========================================================
    # RESEARCH ITERATIONS
    # ========================================================

    for iteration in range(
        1,
        max_iterations + 1
    ):

        print("\n")
        print("#" * 80)

        print(
            f"RESEARCH ROUND "
            f"{iteration}/{max_iterations}"
        )

        print("#" * 80)

        # ====================================================
        # EVALUATE SOURCES
        # ====================================================

        print(
            "\nEvaluating sources..."
        )

        evaluated_sources = evaluate_sources(
            topic,
            all_sources
        )

        # ====================================================
        # FILTER SOURCES
        # ====================================================

        accepted_sources = filter_sources(
            evaluated_sources
        )

        print_sources(
            "ACCEPTED SOURCES",
            accepted_sources
        )

        print(
            f"\nAccepted sources: "
            f"{len(accepted_sources)}"
        )

        # ====================================================
        # CHECK SUFFICIENCY
        # ====================================================

        print(
            "\nChecking research sufficiency..."
        )

        sufficiency_result = (
            check_research_sufficiency(
                topic,
                research_questions,
                accepted_sources
            )
        )

        print("\n")
        print("=" * 80)
        print("SUFFICIENCY RESULT")
        print("=" * 80)

        print(
            sufficiency_result
        )

        # ====================================================
        # PARSE SUFFICIENCY
        # ====================================================

        parsed = parse_sufficiency_result(
            sufficiency_result
        )

        print(
            "\nParsed decision:"
        )

        print(
            "Sufficient:",
            parsed["sufficient"]
        )

        print(
            "Missing areas:",
            parsed["missing_areas"]
        )

        print(
            "New search needed:",
            parsed["new_search_needed"]
        )

        # ====================================================
        # RESEARCH IS SUFFICIENT
        # ====================================================

        if (
            parsed["sufficient"]
            and not parsed["new_search_needed"]
        ):

            print("\n")
            print("=" * 80)
            print("RESEARCH COMPLETE")
            print("=" * 80)

            return accepted_sources

        # ====================================================
        # MAXIMUM ITERATIONS REACHED
        # ====================================================

        if iteration >= max_iterations:

            print("\n")
            print("=" * 80)
            print("MAXIMUM RESEARCH ROUNDS REACHED")
            print("=" * 80)

            print(
                "\nProceeding with the best "
                "available accepted sources."
            )

            return accepted_sources

        # ====================================================
        # MORE RESEARCH REQUIRED
        # ====================================================

        print("\n")
        print("=" * 80)
        print("MORE RESEARCH REQUIRED")
        print("=" * 80)

        print(
            "\nMissing areas:"
        )

        print(
            parsed["missing_areas"]
        )

        # ====================================================
        # GENERATE ADDITIONAL QUERIES
        # ====================================================

        additional_queries = (
            generate_additional_queries(
                topic,
                parsed["missing_areas"]
            )
        )

        if not additional_queries:

            print(
                "\nUnable to generate "
                "additional queries."
            )

            print(
                "Proceeding with current sources."
            )

            return accepted_sources

        print(
            "\nAdditional Search Queries:"
        )

        for i, query in enumerate(
            additional_queries,
            start=1
        ):

            print(
                f"{i}. {query}"
            )

        # ====================================================
        # SEARCH AGAIN
        # ====================================================

        additional_sources = search_queries(
            additional_queries,
            all_sources
        )

        print(
            f"\nNew sources found: "
            f"{len(additional_sources)}"
        )

        # ====================================================
        # ADD NEW SOURCES
        # ====================================================

        all_sources.extend(
            additional_sources
        )

        print(
            f"Total sources collected: "
            f"{len(all_sources)}"
        )

        # ====================================================
        # NO NEW SOURCES
        # ====================================================

        if not additional_sources:

            print(
                "\nNo new sources were found."
            )

            print(
                "The agent will continue to "
                "the next research round."
            )

    # ========================================================
    # FINAL FALLBACK
    # ========================================================

    return filter_sources(
        evaluate_sources(
            topic,
            all_sources
        )
    )


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    # ========================================================
    # GET RESEARCH TOPIC
    # ========================================================

    topic = input(
        "\nEnter research topic: "
    )

    # ========================================================
    # RESEARCH QUESTIONS
    # ========================================================

    research_questions = [

        "How does AI improve diagnostic accuracy in healthcare?",

        "How is AI improving hospital operations and workflows?",

        "How is generative AI being used in drug discovery?",

        "What are the risks of algorithmic bias in healthcare AI?",

        "How is AI regulated in healthcare, particularly through FDA regulation?"

    ]

    # ========================================================
    # DISPLAY RESEARCH PLAN
    # ========================================================

    print(
        "\nResearch Topic:"
    )

    print(
        topic
    )

    print(
        "\nResearch Questions:"
    )

    for i, question in enumerate(
        research_questions,
        start=1
    ):

        print(
            f"{i}. {question}"
        )

    # ========================================================
    # START AUTONOMOUS RESEARCH
    # ========================================================

    accepted_sources = research_loop(
        topic,
        research_questions,
        max_iterations=3
    )

    # ========================================================
    # FINAL SOURCES
    # ========================================================

    print("\n")
    print("#" * 80)
    print("FINAL RESEARCH SOURCES")
    print("#" * 80)

    print(
        f"\nTotal accepted sources: "
        f"{len(accepted_sources)}"
    )

    for i, source in enumerate(
        accepted_sources,
        start=1
    ):

        print("\n")

        print(
            f"SOURCE {i}"
        )

        print(
            "Title:",
            source["title"]
        )

        print(
            "URL:",
            source["url"]
        )

    # ========================================================
    # GENERATE FINAL REPORT
    # ========================================================

    print("\n")
    print("#" * 80)
    print("GENERATING FINAL REPORT")
    print("#" * 80)

    report = generate_report(
        topic,
        research_questions,
        accepted_sources
    )

    # ========================================================
    # DISPLAY FINAL REPORT
    # ========================================================

    print("\n")
    print("#" * 80)
    print("FINAL RESEARCH REPORT")
    print("#" * 80)

    print("\n")

    print(
        report
    )

    # ========================================================
    # FINISHED
    # ========================================================

    print("\n")
    print("#" * 80)
    print("RESEARCH AGENT FINISHED")
    print("#" * 80)