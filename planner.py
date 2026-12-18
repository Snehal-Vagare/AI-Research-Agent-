from gemini_client import generate_text


# ============================================================
# CREATE RESEARCH PLAN
# ============================================================

def create_research_plan(topic):
    """
    Create a structured research plan for the given topic.

    The plan contains:
    - Main research objective
    - Research questions
    - Subtopics
    - Source types
    - Information to collect
    """

    prompt = f"""
You are an AI research planning agent.

The user wants to research this topic:

{topic}

Create a research plan for this topic.

Return exactly in this structure:

MAIN RESEARCH OBJECTIVE:
<one clear research objective>

RESEARCH QUESTIONS:
1. <research question>
2. <research question>
3. <research question>
4. <research question>
5. <research question>

SUBTOPICS:
1. <subtopic>
2. <subtopic>
3. <subtopic>
4. <subtopic>
5. <subtopic>

SOURCE TYPES:
<types of sources that should be searched>

INFORMATION TO COLLECT:
<important information that should be collected>

Rules:

- Create exactly 5 research questions.
- Create exactly 5 subtopics.
- Research questions should be specific and useful for web research.
- Avoid generic questions such as "What is {topic}?"
- Prefer questions that can be answered using:
  academic papers,
  government sources,
  research institutions,
  universities,
  professional organizations,
  and reputable healthcare or industry organizations.
- Keep the plan suitable for a college research report.
- Use clear and grammatically correct English.
- Put spaces between all words.
- Do not join words together.
"""

    result = generate_text(prompt)

    if result is None:
        return "Unable to generate the research plan right now."

    return result


# ============================================================
# EXTRACT RESEARCH QUESTIONS
# ============================================================

def extract_research_questions(plan):
    """
    Extract the five research questions from
    the generated research plan.
    """

    questions = []

    lines = plan.splitlines()

    inside_questions = False

    for line in lines:

        line = line.strip()

        # Start collecting after RESEARCH QUESTIONS
        if line.upper().startswith("RESEARCH QUESTIONS"):

            inside_questions = True
            continue

        # Stop when SUBTOPICS begins
        if inside_questions:

            if line.upper().startswith("SUBTOPICS"):
                break

            if line:

                # Remove numbering such as:
                # 1.
                # 2)
                # -
                # etc.
                cleaned = line.lstrip(
                    "0123456789.-) "
                )

                if cleaned:
                    questions.append(cleaned)

    return questions[:5]


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("RESEARCH PLANNER TEST")
    print("=" * 70)

    topic = input(
        "\nEnter your research topic: "
    ).strip()

    if not topic:

        print(
            "\nError: Research topic cannot be empty."
        )

    else:

        print(
            "\nCreating research plan..."
        )

        plan = create_research_plan(topic)

        print("\n" + "=" * 70)
        print("RESEARCH PLAN")
        print("=" * 70)

        print(plan)

        questions = extract_research_questions(
            plan
        )

        print("\n" + "=" * 70)
        print("EXTRACTED RESEARCH QUESTIONS")
        print("=" * 70)

        for i, question in enumerate(
            questions,
            start=1
        ):

            print(
                f"{i}. {question}"
            )

        print("\n" + "=" * 70)
        print(
            f"Total questions extracted: {len(questions)}"
        )
        print("=" * 70)