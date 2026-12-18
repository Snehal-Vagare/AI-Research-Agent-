import os

from dotenv import load_dotenv
from tavily import TavilyClient


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

api_key = os.getenv("TAVILY_API_KEY")

if not api_key:
    raise ValueError(
        "TAVILY_API_KEY not found in .env file."
    )


# ============================================================
# TAVILY CLIENT
# ============================================================

tavily = TavilyClient(
    api_key=api_key
)


# ============================================================
# WEB SEARCH FUNCTION
# ============================================================

def search_web(
    query,
    max_results=5
):
    """
    Search the web using Tavily.

    Parameters:
        query       : Search query string
        max_results : Maximum number of results

    Returns:
        List of dictionaries containing:
        - title
        - url
        - content
    """

    if not query or not query.strip():

        print(
            "Search skipped: empty query."
        )

        return []

    query = query.strip()

    print(
        f"\nSearching web for:\n{query}"
    )

    try:

        response = tavily.search(
            query=query,
            search_depth="advanced",
            max_results=max_results
        )

    except Exception as e:

        print(
            "\nWeb search failed:"
        )

        print(
            f"{type(e).__name__}: {e}"
        )

        return []

    results = []

    for result in response.get(
        "results",
        []
    ):

        title = result.get(
            "title",
            ""
        )

        url = result.get(
            "url",
            ""
        )

        content = result.get(
            "content",
            ""
        )

        # Ignore results without a URL
        if not url:
            continue

        results.append(
            {
                "title": title,
                "url": url,
                "content": content
            }
        )

    print(
        f"Search returned {len(results)} results."
    )

    return results


# ============================================================
# SEARCH MULTIPLE QUERIES
# ============================================================

def search_multiple_queries(
    queries,
    max_results_per_query=5
):
    """
    Search the web for multiple queries.

    Returns all collected sources.

    Duplicate removal is handled separately by
    deduplicator.py.
    """

    all_sources = []

    for i, query in enumerate(
        queries,
        start=1
    ):

        print("\n" + "=" * 70)

        print(
            f"SEARCH QUERY {i}/{len(queries)}"
        )

        print("=" * 70)

        results = search_web(
            query,
            max_results=max_results_per_query
        )

        all_sources.extend(
            results
        )

    print("\n" + "=" * 70)

    print(
        f"TOTAL SOURCES COLLECTED: "
        f"{len(all_sources)}"
    )

    print("=" * 70)

    return all_sources


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("TAVILY WEB SEARCH TEST")
    print("=" * 70)

    query = input(
        "\nEnter your search query: "
    ).strip()

    if not query:

        print(
            "\nError: Search query cannot be empty."
        )

    else:

        results = search_web(
            query,
            max_results=5
        )

        print("\n" + "=" * 70)
        print("SEARCH RESULTS")
        print("=" * 70)

        for i, result in enumerate(
            results,
            start=1
        ):

            print("\n" + "-" * 70)

            print(
                f"RESULT {i}"
            )

            print("-" * 70)

            print(
                "TITLE:",
                result["title"]
            )

            print(
                "URL:",
                result["url"]
            )

            print(
                "CONTENT:",
                result["content"]
            )