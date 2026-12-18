import re
from urllib.parse import urlparse


# ============================================================
# NORMALIZE TITLE
# ============================================================

def normalize_title(title):
    """
    Convert a title into a normalized form so that
    similar titles can be compared.
    """

    if not title:
        return ""

    title = title.lower()

    title = re.sub(
        r"[^a-z0-9\s]",
        " ",
        title
    )

    title = re.sub(
        r"\s+",
        " ",
        title
    )

    return title.strip()


# ============================================================
# NORMALIZE URL
# ============================================================

def normalize_url(url):
    """
    Normalize a URL for duplicate detection.

    Removes:
    - http/https differences
    - www
    - trailing slash
    - URL fragments
    - common tracking parameters
    """

    if not url:
        return ""

    url = url.strip().lower()

    try:

        parsed = urlparse(url)

        domain = parsed.netloc.replace(
            "www.",
            ""
        )

        path = parsed.path.rstrip("/")

        # ----------------------------------------------------
        # Ignore URL fragments
        # ----------------------------------------------------

        normalized = domain + path

        return normalized

    except Exception:

        return url


# ============================================================
# TITLE SIMILARITY
# ============================================================

def title_similarity(
    title1,
    title2
):
    """
    Calculate Jaccard similarity between two titles.
    """

    words1 = set(
        normalize_title(title1).split()
    )

    words2 = set(
        normalize_title(title2).split()
    )

    if not words1 or not words2:
        return 0.0

    intersection = words1.intersection(
        words2
    )

    union = words1.union(
        words2
    )

    return len(intersection) / len(union)


# ============================================================
# CHECK ONE SOURCE FOR DUPLICATE
# ============================================================

def is_duplicate(
    source,
    existing_sources
):
    """
    Determine whether a source is already present.

    A source is considered duplicate when:

    1. The normalized URL is identical

    OR

    2. The title similarity is >= 0.80
    """

    source_url = normalize_url(
        source.get(
            "url",
            ""
        )
    )

    source_title = source.get(
        "title",
        ""
    )

    for existing in existing_sources:

        existing_url = normalize_url(
            existing.get(
                "url",
                ""
            )
        )

        existing_title = existing.get(
            "title",
            ""
        )

        # ----------------------------------------------------
        # URL DUPLICATE
        # ----------------------------------------------------

        if (
            source_url
            and existing_url
            and source_url == existing_url
        ):

            return True

        # ----------------------------------------------------
        # TITLE DUPLICATE
        # ----------------------------------------------------

        similarity = title_similarity(
            source_title,
            existing_title
        )

        if similarity >= 0.80:

            return True

    return False


# ============================================================
# REMOVE DUPLICATES
# ============================================================

def remove_duplicate_sources(
    sources
):
    """
    Remove duplicate sources while preserving
    the original order.
    """

    unique_sources = []

    duplicate_count = 0

    for source in sources:

        if is_duplicate(
            source,
            unique_sources
        ):

            duplicate_count += 1

            continue

        unique_sources.append(
            source
        )

    print("\n" + "=" * 70)
    print("DUPLICATE SOURCE CHECK")
    print("=" * 70)

    print(
        f"Original sources : {len(sources)}"
    )

    print(
        f"Duplicate sources: {duplicate_count}"
    )

    print(
        f"Unique sources   : {len(unique_sources)}"
    )

    return unique_sources


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("DUPLICATE SOURCE TEST")
    print("=" * 70)

    test_sources = [

        {
            "title": (
                "Artificial Intelligence "
                "in Healthcare"
            ),

            "url": (
                "https://example.com/"
            ),

            "content": (
                "AI is used in healthcare."
            )
        },

        {
            "title": (
                "Artificial Intelligence "
                "in Healthcare"
            ),

            "url": (
                "https://example.com/"
            ),

            "content": (
                "The same source."
            )
        },

        {
            "title": (
                "Artificial Intelligence "
                "Applications in Medical Care"
            ),

            "url": (
                "https://another-example.com/"
            ),

            "content": (
                "AI has several medical applications."
            )
        }

    ]

    unique_sources = remove_duplicate_sources(
        test_sources
    )

    print("\n" + "=" * 70)
    print("UNIQUE SOURCES")
    print("=" * 70)

    for i, source in enumerate(
        unique_sources,
        start=1
    ):

        print(
            f"{i}. {source['title']}"
        )

        print(
            f"   {source['url']}"
        )