from typing import TypedDict, List, Dict, Any

from langgraph.graph import StateGraph, START, END

from planner import create_research_plan
from web_search import search_web
from evaluator import evaluate_source
from deduplicator import remove_duplicate_sources
from evidence import extract_evidence
from sufficiency import (
    check_research_sufficiency,
    parse_sufficiency_result
)
from writer import generate_report


# ============================================================
# RESEARCH STATE
# ============================================================

class ResearchState(TypedDict, total=False):

    topic: str

    research_plan: str

    research_questions: List[str]

    search_queries: List[str]

    all_sources: List[Dict[str, Any]]

    evaluated_sources: List[Dict[str, Any]]

    accepted_sources: List[Dict[str, Any]]

    evidence: List[Dict[str, Any]]

    sufficiency_result: str

    sufficient: bool

    missing_areas: str

    new_search_needed: bool

    iteration: int

    max_iterations: int

    report: str


# ============================================================
# SEARCH QUERY GENERATION
# ============================================================

def generate_search_queries(
    topic,
    research_questions
):
    """
    Generate the initial research queries.

    Uses the centralized Gemini client indirectly through
    planner/query generation logic.
    """

    # Import here so Gemini is not duplicated in graph.py.
    from gemini_client import generate_text

    questions_text = "\n".join(
        f"{i + 1}. {question}"
        for i, question in enumerate(
            research_questions
        )
    )

    prompt = f"""
You are a web research query generation agent.

Research topic:
{topic}

Research questions:
{questions_text}

Generate exactly 5 high-quality web search queries.

The queries should help find reliable information from:

- academic papers
- government organizations
- research institutions
- universities
- professional organizations
- official reports

Each query should focus on a different research question
or important aspect of the topic.

Avoid vague queries.

Return ONLY the 5 queries, one per line.

Do not number them.
"""

    result = generate_text(prompt)

    if result is None:
        return []

    queries = []

    for line in result.splitlines():

        line = line.strip()

        if not line:
            continue

        line = line.lstrip(
            "0123456789.-) "
        )

        if line:
            queries.append(line)

    return queries[:5]


# ============================================================
# ADDITIONAL QUERY GENERATION
# ============================================================

def generate_additional_queries(
    topic,
    missing_areas
):
    """
    Generate additional searches specifically for
    areas that were not sufficiently researched.
    """

    from gemini_client import generate_text

    prompt = f"""
You are an autonomous research agent.

Research topic:
{topic}

The current research is missing or has weak coverage
in the following areas:

{missing_areas}

Generate exactly 3 additional web search queries.

Each query MUST specifically target one of the missing areas.

Prefer reliable sources such as:

- academic papers
- government sources
- universities
- research institutions
- professional organizations
- official reports

Avoid generic searches.

Return ONLY the search queries, one per line.

Do not number them.
"""

    result = generate_text(prompt)

    if result is None:
        return []

    queries = []

    for line in result.splitlines():

        line = line.strip()

        if not line:
            continue

        line = line.lstrip(
            "0123456789.-) "
        )

        if line:
            queries.append(line)

    return queries[:3]


# ============================================================
# FILTER ACCEPTED SOURCES
# ============================================================

def filter_sources(evaluated_sources):
    """
    Filter sources according to evaluator decisions.

    The evaluator already determines whether a source is
    accepted. We also apply deterministic quality checks.
    """

    accepted_sources = []

    for source in evaluated_sources:

        evaluation = source.get(
            "evaluation",
            {}
        )

        relevance = str(
            evaluation.get(
                "relevance",
                "LOW"
            )
        ).upper()

        credibility = str(
            evaluation.get(
                "credibility",
                "LOW"
            )
        ).upper()

        evidence_quality = str(
            evaluation.get(
                "evidence_quality",
                "LOW"
            )
        ).upper()

        accepted = evaluation.get(
            "accepted",
            False
        )

        # Support both the newer evaluator field and
        # older versions that used use_in_report.
        use_in_report = str(
            evaluation.get(
                "use_in_report",
                "NO"
            )
        ).upper()

        evaluator_accepts = (
            accepted is True
            or use_in_report == "YES"
        )

        if not evaluator_accepts:
            continue

        quality_ok = (

            (
                relevance == "HIGH"
                and credibility in [
                    "HIGH",
                    "MEDIUM"
                ]
                and evidence_quality in [
                    "HIGH",
                    "MEDIUM"
                ]
            )

            or

            (
                relevance == "MEDIUM"
                and credibility == "HIGH"
                and evidence_quality in [
                    "HIGH",
                    "MEDIUM"
                ]
            )
        )

        if quality_ok:

            accepted_sources.append(
                source
            )

    return accepted_sources


# ============================================================
# PLANNER NODE
# ============================================================

def planner_node(state: ResearchState):

    print("\n")
    print("=" * 80)
    print("STEP 1: RESEARCH PLANNING")
    print("=" * 80)

    topic = state["topic"]

    print(f"\nTopic: {topic}")

    research_plan = create_research_plan(
        topic
    )

    print("\nRESEARCH PLAN")
    print("-" * 80)
    print(research_plan)

    # Use the same extraction logic as planner.py.
    questions = []

    lines = research_plan.splitlines()

    inside_questions = False

    for line in lines:

        line = line.strip()

        if line.upper().startswith(
            "RESEARCH QUESTIONS"
        ):

            inside_questions = True
            continue

        if inside_questions:

            if line.upper().startswith(
                "SUBTOPICS"
            ):

                break

            if line:

                cleaned = line.lstrip(
                    "0123456789.-) "
                )

                if cleaned:
                    questions.append(
                        cleaned
                    )

    questions = questions[:5]

    print("\nEXTRACTED RESEARCH QUESTIONS")

    for i, question in enumerate(
        questions,
        start=1
    ):

        print(
            f"{i}. {question}"
        )

    return {
        "research_plan": research_plan,
        "research_questions": questions
    }


# ============================================================
# QUERY GENERATION NODE
# ============================================================

def query_generation_node(
    state: ResearchState
):

    print("\n")
    print("=" * 80)
    print("STEP 2: GENERATING SEARCH QUERIES")
    print("=" * 80)

    queries = generate_search_queries(
        state["topic"],
        state["research_questions"]
    )

    print("\nSEARCH QUERIES")

    for i, query in enumerate(
        queries,
        start=1
    ):

        print(
            f"{i}. {query}"
        )

    return {
        "search_queries": queries
    }


# ============================================================
# WEB SEARCH NODE
# ============================================================

def search_node(state: ResearchState):

    print("\n")
    print("=" * 80)
    print("STEP 3: WEB SEARCH")
    print("=" * 80)

    queries = state.get(
        "search_queries",
        []
    )

    new_sources = []

    for i, query in enumerate(
        queries,
        start=1
    ):

        print("\n")
        print(
            f"Searching query "
            f"{i}/{len(queries)}:"
        )

        print(query)

        try:

            results = search_web(
                query,
                max_results=5
            )

            print(
                f"Found {len(results)} sources."
            )

            new_sources.extend(
                results
            )

        except Exception as e:

            print(
                "Search failed:",
                type(e).__name__
            )

            print(
                "Error details:",
                str(e)
            )

    previous_sources = state.get(
        "all_sources",
        []
    )

    combined_sources = (
        previous_sources
        + new_sources
    )

    # Deduplicate immediately after accumulation.
    combined_sources = remove_duplicate_sources(
        combined_sources
    )

    print(
        f"\nTotal unique collected sources: "
        f"{len(combined_sources)}"
    )

    print(
        f"New sources collected this round: "
        f"{len(new_sources)}"
    )

    return {
        "all_sources": combined_sources
    }


# ============================================================
# DEDUPLICATION NODE
# ============================================================

def deduplicate_node(
    state: ResearchState
):

    print("\n")
    print("=" * 80)
    print("STEP 4: DUPLICATE SOURCE DETECTION")
    print("=" * 80)

    sources = state.get(
        "all_sources",
        []
    )

    unique_sources = remove_duplicate_sources(
        sources
    )

    print(
        f"Sources after deduplication: "
        f"{len(unique_sources)}"
    )

    return {
        "all_sources": unique_sources
    }


# ============================================================
# SOURCE EVALUATION NODE
# ============================================================

def evaluate_sources_node(
    state: ResearchState
):

    print("\n")
    print("=" * 80)
    print("STEP 5: SOURCE EVALUATION")
    print("=" * 80)

    sources = state.get(
        "all_sources",
        []
    )

    evaluated_sources = []

    total = len(sources)

    for i, source in enumerate(
        sources,
        start=1
    ):

        print("\n")
        print("-" * 80)

        print(
            f"EVALUATING SOURCE "
            f"{i}/{total}"
        )

        print(
            "TITLE:",
            source.get(
                "title",
                "Unknown"
            )
        )

        print(
            "URL:",
            source.get(
                "url",
                "Unknown"
            )
        )

        try:

            evaluation = evaluate_source(
                state["topic"],
                source
            )

            if not isinstance(
                evaluation,
                dict
            ):

                print(
                    "Invalid evaluation format."
                )

                evaluation = {
                    "relevance": "LOW",
                    "credibility": "LOW",
                    "evidence_quality": "LOW",
                    "accepted": False,
                    "reason": (
                        "Invalid evaluation format."
                    )
                }

        except Exception as e:

            print(
                "Evaluation failed:",
                type(e).__name__
            )

            print(
                "Error details:",
                str(e)
            )

            evaluation = {
                "relevance": "LOW",
                "credibility": "LOW",
                "evidence_quality": "LOW",
                "accepted": False,
                "reason": (
                    "Evaluation failed."
                )
            }

        source_with_evaluation = {
            **source,
            "evaluation": evaluation
        }

        evaluated_sources.append(
            source_with_evaluation
        )

        print("\nEVALUATION:")
        print(evaluation)

    return {
        "evaluated_sources":
        evaluated_sources
    }


# ============================================================
# SOURCE FILTER NODE
# ============================================================

def filter_sources_node(
    state: ResearchState
):

    print("\n")
    print("=" * 80)
    print("STEP 6: FILTERING ACCEPTED SOURCES")
    print("=" * 80)

    evaluated_sources = state.get(
        "evaluated_sources",
        []
    )

    newly_accepted_sources = filter_sources(
        evaluated_sources
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # Accumulate accepted sources across iterations.
    # --------------------------------------------------------

    previous_accepted = state.get(
        "accepted_sources",
        []
    )

    combined_accepted = (
        previous_accepted
        + newly_accepted_sources
    )

    combined_accepted = remove_duplicate_sources(
        combined_accepted
    )

    print(
        f"\nSources evaluated this round: "
        f"{len(evaluated_sources)}"
    )

    print(
        f"Accepted sources this round: "
        f"{len(newly_accepted_sources)}"
    )

    print(
        f"Total accepted sources: "
        f"{len(combined_accepted)}"
    )

    for i, source in enumerate(
        combined_accepted,
        start=1
    ):

        print(
            f"{i}. "
            f"{source.get('title', 'Unknown')}"
        )

    return {
        "accepted_sources":
        combined_accepted
    }


# ============================================================
# EVIDENCE EXTRACTION NODE
# ============================================================

def evidence_extraction_node(
    state: ResearchState
):

    print("\n")
    print("=" * 80)
    print("STEP 7: EVIDENCE EXTRACTION")
    print("=" * 80)

    # Only extract evidence from sources collected
    # during the current evaluation round.
    current_sources = state.get(
        "evaluated_sources",
        []
    )

    current_accepted = filter_sources(
        current_sources
    )

    questions = state.get(
        "research_questions",
        []
    )

    new_evidence = []

    total = len(current_accepted)

    for i, source in enumerate(
        current_accepted,
        start=1
    ):

        print("\n")

        print(
            f"Extracting evidence from "
            f"source {i}/{total}"
        )

        print(
            source.get(
                "title",
                "Unknown"
            )
        )

        try:

            evidence_result = extract_evidence(
                source,
                questions
            )

            if isinstance(
                evidence_result,
                dict
            ):

                claims = evidence_result.get(
                    "claims",
                    []
                )

                # The evidence.py implementation may return
                # either a source-level dictionary or claims.
                if claims:

                    for claim in claims:

                        new_evidence.append(
                            claim
                        )

                else:

                    # Keep the returned record if it contains
                    # useful evidence information.
                    new_evidence.append(
                        evidence_result
                    )

                print(
                    f"Extracted "
                    f"{len(claims)} claims."
                )

            elif isinstance(
                evidence_result,
                list
            ):

                new_evidence.extend(
                    evidence_result
                )

                print(
                    f"Extracted "
                    f"{len(evidence_result)} "
                    f"evidence records."
                )

            else:

                print(
                    "Invalid evidence format."
                )

        except Exception as e:

            print(
                "Evidence extraction failed:",
                type(e).__name__
            )

            print(
                "Error details:",
                str(e)
            )

    # --------------------------------------------------------
    # Accumulate evidence from previous iterations.
    # --------------------------------------------------------

    previous_evidence = state.get(
        "evidence",
        []
    )

    combined_evidence = (
        previous_evidence
        + new_evidence
    )

    print(
        f"\nNew evidence records: "
        f"{len(new_evidence)}"
    )

    print(
        f"Total evidence records: "
        f"{len(combined_evidence)}"
    )

    return {
        "evidence": combined_evidence
    }


# ============================================================
# SUFFICIENCY NODE
# ============================================================

def sufficiency_node(
    state: ResearchState
):

    print("\n")
    print("=" * 80)
    print("STEP 8: RESEARCH SUFFICIENCY CHECK")
    print("=" * 80)

    accepted_sources = state.get(
        "accepted_sources",
        []
    )

    result = check_research_sufficiency(
        state["topic"],
        state["research_questions"],
        accepted_sources
    )

    print("\nSUFFICIENCY RESULT")
    print("-" * 80)

    print(result)

    parsed = parse_sufficiency_result(
        result
    )

    sufficient = parsed.get(
        "sufficient",
        False
    )

    missing_areas_list = parsed.get(
        "missing_areas",
        []
    )

    new_search_needed = parsed.get(
        "new_search_needed",
        False
    )

    # Convert missing areas list into text
    # for additional query generation.
    if missing_areas_list:

        missing_areas = "\n".join(
            f"- {area}"
            for area in missing_areas_list
        )

    else:

        missing_areas = "None"

    print(
        "\nSufficient:",
        sufficient
    )

    print(
        "Missing areas:"
    )

    print(
        missing_areas
    )

    print(
        "New search needed:",
        new_search_needed
    )

    return {
        "sufficiency_result": result,
        "sufficient": sufficient,
        "missing_areas": missing_areas,
        "new_search_needed": new_search_needed
    }


# ============================================================
# DECISION NODE
# ============================================================

def decision_node(
    state: ResearchState
):

    print("\n")
    print("=" * 80)
    print("STEP 9: AGENT DECISION")
    print("=" * 80)

    iteration = state.get(
        "iteration",
        1
    )

    max_iterations = state.get(
        "max_iterations",
        3
    )

    sufficient = state.get(
        "sufficient",
        False
    )

    new_search_needed = state.get(
        "new_search_needed",
        False
    )

    print(
        f"Iteration: "
        f"{iteration}/{max_iterations}"
    )

    print(
        "Sufficient:",
        sufficient
    )

    print(
        "New search needed:",
        new_search_needed
    )

    # --------------------------------------------------------
    # Research is complete.
    # --------------------------------------------------------

    if sufficient:

        print(
            "\nDecision: RESEARCH COMPLETE"
        )

        return "report"

    # --------------------------------------------------------
    # More research is required and iterations remain.
    # --------------------------------------------------------

    if (
        new_search_needed
        and iteration < max_iterations
    ):

        print(
            "\nDecision: MORE RESEARCH REQUIRED"
        )

        return "additional_queries"

    # --------------------------------------------------------
    # Maximum iterations reached.
    # --------------------------------------------------------

    print(
        "\nDecision: MAXIMUM RESEARCH "
        "ITERATIONS REACHED"
    )

    print(
        "Generating report using the "
        "evidence collected so far."
    )

    return "report"


# ============================================================
# ADDITIONAL QUERY NODE
# ============================================================

def additional_queries_node(
    state: ResearchState
):

    print("\n")
    print("=" * 80)
    print("STEP 10: ADDITIONAL RESEARCH")
    print("=" * 80)

    missing_areas = state.get(
        "missing_areas",
        "None"
    )

    print("\nMissing areas:")

    print(missing_areas)

    queries = generate_additional_queries(
        state["topic"],
        missing_areas
    )

    print(
        "\nADDITIONAL SEARCH QUERIES"
    )

    for i, query in enumerate(
        queries,
        start=1
    ):

        print(
            f"{i}. {query}"
        )

    current_iteration = state.get(
        "iteration",
        1
    )

    return {
        "search_queries": queries,
        "iteration": current_iteration + 1
    }


# ============================================================
# REPORT GENERATION NODE
# ============================================================

def report_node(
    state: ResearchState
):

    print("\n")
    print("=" * 80)
    print("STEP 11: REPORT GENERATION")
    print("=" * 80)

    accepted_sources = state.get(
        "accepted_sources",
        []
    )

    evidence = state.get(
        "evidence",
        []
    )

    print(
        f"\nUsing "
        f"{len(accepted_sources)} "
        f"accepted sources."
    )

    print(
        f"Using "
        f"{len(evidence)} "
        f"evidence records."
    )

    report = generate_report(
        state["topic"],
        state["research_questions"],
        accepted_sources,
        evidence
    )

    print("\n")
    print("=" * 80)
    print("FINAL RESEARCH REPORT")
    print("=" * 80)

    print(report)

    return {
        "report": report
    }


# ============================================================
# BUILD LANGGRAPH
# ============================================================

def build_graph():

    graph = StateGraph(
        ResearchState
    )

    # --------------------------------------------------------
    # Nodes
    # --------------------------------------------------------

    graph.add_node(
        "planner",
        planner_node
    )

    graph.add_node(
        "generate_queries",
        query_generation_node
    )

    graph.add_node(
        "search_web",
        search_node
    )

    graph.add_node(
        "deduplicate_sources",
        deduplicate_node
    )

    graph.add_node(
        "evaluate_sources",
        evaluate_sources_node
    )

    graph.add_node(
        "filter_sources",
        filter_sources_node
    )

    graph.add_node(
        "extract_evidence",
        evidence_extraction_node
    )

    graph.add_node(
        "check_sufficiency",
        sufficiency_node
    )

    graph.add_node(
        "additional_queries",
        additional_queries_node
    )

    graph.add_node(
        "generate_report",
        report_node
    )

    # --------------------------------------------------------
    # Initial flow
    # --------------------------------------------------------

    graph.add_edge(
        START,
        "planner"
    )

    graph.add_edge(
        "planner",
        "generate_queries"
    )

    graph.add_edge(
        "generate_queries",
        "search_web"
    )

    # --------------------------------------------------------
    # Research pipeline
    # --------------------------------------------------------

    graph.add_edge(
        "search_web",
        "deduplicate_sources"
    )

    graph.add_edge(
        "deduplicate_sources",
        "evaluate_sources"
    )

    graph.add_edge(
        "evaluate_sources",
        "filter_sources"
    )

    graph.add_edge(
        "filter_sources",
        "extract_evidence"
    )

    graph.add_edge(
        "extract_evidence",
        "check_sufficiency"
    )

    # --------------------------------------------------------
    # Autonomous decision
    # --------------------------------------------------------

    graph.add_conditional_edges(
        "check_sufficiency",
        decision_node,
        {
            "additional_queries":
                "additional_queries",

            "report":
                "generate_report"
        }
    )

    # --------------------------------------------------------
    # Research loop
    # --------------------------------------------------------

    graph.add_edge(
        "additional_queries",
        "search_web"
    )

    # --------------------------------------------------------
    # Finish
    # --------------------------------------------------------

    graph.add_edge(
        "generate_report",
        END
    )

    return graph.compile()


# ============================================================
# RUN RESEARCH AGENT
# ============================================================

def run_research_agent(
    topic,
    max_iterations=3
):
    """
    Run the complete autonomous research agent.
    """

    print("\n")

    print("#" * 80)
    print("RESEARCH & REPORT GENERATION AI AGENT")
    print("#" * 80)

    print(
        f"\nResearch topic: {topic}"
    )

    print(
        f"Maximum research rounds: "
        f"{max_iterations}"
    )

    # --------------------------------------------------------
    # Build graph
    # --------------------------------------------------------

    app = build_graph()

    # --------------------------------------------------------
    # Initial state
    # --------------------------------------------------------

    initial_state = {

        "topic": topic,

        "research_plan": "",

        "research_questions": [],

        "search_queries": [],

        "all_sources": [],

        "evaluated_sources": [],

        "accepted_sources": [],

        "evidence": [],

        "sufficiency_result": "",

        "sufficient": False,

        "missing_areas": "",

        "new_search_needed": False,

        "iteration": 1,

        "max_iterations": max_iterations,

        "report": ""
    }

    # --------------------------------------------------------
    # Run LangGraph
    # --------------------------------------------------------

    final_state = app.invoke(
        initial_state
    )

    return final_state


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print(
        "\n" + "=" * 80
    )

    print(
        "RESEARCH AGENT"
    )

    print(
        "=" * 80
    )

    topic = input(
        "\nEnter your research topic: "
    ).strip()

    if not topic:

        print(
            "\nError: Research topic cannot be empty."
        )

    else:

        final_state = run_research_agent(
            topic,
            max_iterations=3
        )

        print("\n")

        print("#" * 80)
        print("AGENT FINISHED")
        print("#" * 80)

        print(
            "\nResearch iterations used:",
            final_state.get(
                "iteration",
                "Unknown"
            )
        )

        print(
            "Total sources collected:",
            len(
                final_state.get(
                    "all_sources",
                    []
                )
            )
        )

        print(
            "Total accepted sources:",
            len(
                final_state.get(
                    "accepted_sources",
                    []
                )
            )
        )

        print(
            "Total evidence records:",
            len(
                final_state.get(
                    "evidence",
                    []
                )
            )
        )

        print("\nFinal report:")

        print(
            final_state.get(
                "report",
                "No report generated."
            )
        )