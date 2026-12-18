import os
import time

from dotenv import load_dotenv
from google import genai


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found in .env file."
    )


# ============================================================
# GEMINI CLIENT
# ============================================================

client = genai.Client(api_key=api_key)


# ============================================================
# MODELS
# ============================================================

# For the current free-tier setup, use the model that
# successfully worked in the previous pipeline run.

PRIMARY_MODEL = "gemini-3.5-flash-lite"

# Optional fallback model.
# If the primary model becomes unavailable, we can try this.
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite"
]


# ============================================================
# GENERATE CONTENT
# ============================================================

def generate_text(
    prompt,
    max_attempts=2,
    retry_delay=3
):
    """
    Generate text using Gemini.

    This function is shared by:
    - planner.py
    - evaluator.py
    - evidence.py
    - sufficiency.py
    - writer.py

    It handles temporary failures and avoids repeatedly
    retrying models that have exhausted their quota.
    """

    models_to_try = [PRIMARY_MODEL] + [
        model
        for model in FALLBACK_MODELS
        if model != PRIMARY_MODEL
    ]

    last_error = None

    for model in models_to_try:

        print(f"\nUsing Gemini model: {model}")

        for attempt in range(max_attempts):

            try:

                response = client.models.generate_content(
                    model=model,
                    contents=prompt
                )

                if response is None:
                    raise RuntimeError(
                        "Gemini returned an empty response."
                    )

                text = response.text

                if not text:
                    raise RuntimeError(
                        "Gemini returned empty text."
                    )

                return text.strip()

            except Exception as e:

                last_error = e

                error_text = str(e)

                print(
                    f"Attempt {attempt + 1} failed: "
                    f"{type(e).__name__}"
                )

                # ------------------------------------------------
                # QUOTA ERROR
                # ------------------------------------------------
                # If Gemini reports 429/resource exhaustion,
                # retrying after only a few seconds is usually
                # not useful.
                # Move to the next model instead.
                # ------------------------------------------------

                if (
                    "429" in error_text
                    or "RESOURCE_EXHAUSTED" in error_text
                    or "quota" in error_text.lower()
                ):
                    print(
                        "Gemini quota appears to be exhausted."
                    )
                    print(
                        "Trying another available model..."
                    )
                    break

                # ------------------------------------------------
                # TEMPORARY ERROR
                # ------------------------------------------------

                if attempt < max_attempts - 1:

                    print(
                        f"Retrying in {retry_delay} seconds..."
                    )

                    time.sleep(retry_delay)

        print(
            f"Model {model} could not complete the request."
        )

    # ============================================================
    # ALL MODELS FAILED
    # ============================================================

    print("\nAll Gemini models failed.")

    if last_error:
        print(
            "Last error:",
            type(last_error).__name__
        )

    return None


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("GEMINI CLIENT TEST")
    print("=" * 70)

    prompt = """
Say hello in one sentence and explain what an AI agent is.
"""

    result = generate_text(prompt)

    if result:

        print("\nGemini response:")
        print("-" * 70)
        print(result)

    else:

        print("\nGemini could not generate a response.")