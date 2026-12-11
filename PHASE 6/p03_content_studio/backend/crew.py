
import json
import re

from dataclasses import dataclass

from backend.tools import (
    word_count_tool,
    seo_tool,
    research_tool
)


# ==================================================
# CONTENT BRIEF
# ==================================================

@dataclass
class ContentBrief:

    topic: str
    audience: str
    tone: str
    target_words: int
    primary_keyword: str
    reference_text: str = ""


# ==================================================
# RESEARCHER
# ==================================================

def researcher_stage(brief: ContentBrief) -> dict:

    research_result = research_tool.run(
        topic=brief.topic,
        audience=brief.audience,
        reference_text=brief.reference_text
    )

    research_data = json.loads(research_result)

    return {
        "agent": "Researcher",
        "status": "completed",
        "output": research_data
    }


# ==================================================
# WRITER
# ==================================================

def writer_stage(
    brief: ContentBrief,
    research: dict
) -> str:

    research_data = research["output"]

    key_points = research_data["key_points"]

    tone_guidance = {
        "professional": (
            "Use formal, clear, and professional language."
        ),
        "conversational": (
            "Use friendly, accessible, and natural language."
        ),
        "technical": (
            "Use precise terminology and explain technical concepts."
        ),
        "educational": (
            "Use explanatory language and practical examples."
        )
    }

    guidance = tone_guidance.get(
        brief.tone.lower(),
        tone_guidance["professional"]
    )

    title = brief.topic.strip().title()

    paragraphs = []

    paragraphs.append(
        f"# {title}\n\n"
        f"**Primary Keyword:** {brief.primary_keyword}\n\n"
        f"**Target Audience:** {brief.audience}\n\n"
        f"**Tone:** {brief.tone}"
    )

    paragraphs.append(
        f"## Introduction\n\n"
        f"{brief.topic} is an important subject for "
        f"{brief.audience}. Understanding its main concepts, "
        f"applications, and challenges can help readers develop "
        f"a clearer perspective.\n\n"
        f"This article discusses {brief.topic} through a practical "
        f"approach, focusing on relevant concepts and useful "
        f"considerations."
    )

    for index, point in enumerate(key_points, start=1):

        paragraphs.append(
            f"## Key Area {index}: {brief.topic}\n\n"
            f"{point}\n\n"
            f"Readers should consider how this point relates to "
            f"their needs, existing knowledge, and practical "
            f"requirements. A structured approach makes it easier "
            f"to understand the subject and evaluate possible "
            f"applications."
        )

    paragraphs.append(
        f"## Practical Considerations\n\n"
        f"When exploring {brief.topic}, readers should begin "
        f"with clearly defined objectives. They should identify "
        f"the available resources, understand the relevant "
        f"constraints, and evaluate the results of each step.\n\n"
        f"For {brief.audience}, practical implementation should "
        f"prioritise clarity, consistency, and measurable outcomes."
    )

    paragraphs.append(
        f"## Best Practices\n\n"
        f"Several practices can improve the understanding and "
        f"implementation of {brief.topic}:\n\n"
        f"- Define the main objectives before starting.\n"
        f"- Use relevant and reliable reference materials.\n"
        f"- Break complex activities into manageable steps.\n"
        f"- Evaluate the results using clear criteria.\n"
        f"- Review the process and improve it when necessary."
    )

    paragraphs.append(
        f"## Conclusion\n\n"
        f"{brief.topic} requires an understanding of its "
        f"fundamental concepts and practical implications. "
        f"By applying a structured approach, {brief.audience} "
        f"can develop a more effective understanding of the topic.\n\n"
        f"The most important step is to continue evaluating "
        f"available information and adapting the approach "
        f"to the intended objectives."
    )

    article = "\n\n".join(paragraphs)

    # Add further structured sections when the requested
    # word count is higher than the initial draft.
    section_number = 1

    while (
        len(article.split()) < brief.target_words
        and section_number <= 20
    ):

        extra_section = (
            f"\n\n## Additional Perspective {section_number}\n\n"
            f"Another important consideration in {brief.topic} "
            f"is the relationship between planning and execution. "
            f"An effective process begins with a clear understanding "
            f"of the intended outcome. Each activity should support "
            f"that outcome and should be evaluated using relevant "
            f"criteria.\n\n"
            f"For {brief.audience}, this approach can provide a "
            f"more organised way to understand the subject, identify "
            f"potential challenges, and determine appropriate "
            f"next steps. {brief.primary_keyword} should remain "
            f"connected to the main discussion rather than being "
            f"inserted without context."
        )

        article += extra_section

        section_number += 1

    return article


# ==================================================
# EDITOR
# ==================================================

def editor_stage(article: str) -> dict:

    original_word_count = len(article.split())

    # Remove excessive spaces.
    article = re.sub(
        r"[ \t]+",
        " ",
        article
    )

    # Normalize excessive blank lines.
    article = re.sub(
        r"\n{3,}",
        "\n\n",
        article
    )

    # Remove duplicate consecutive paragraphs.
    paragraphs = article.split("\n\n")

    cleaned_paragraphs = []
    previous = None

    for paragraph in paragraphs:

        cleaned = paragraph.strip()

        if not cleaned:
            continue

        if cleaned == previous:
            continue

        cleaned_paragraphs.append(cleaned)

        previous = cleaned

    article = "\n\n".join(cleaned_paragraphs)

    # Correct repeated punctuation.
    article = re.sub(
        r"([.!?]){2,}",
        r"\1",
        article
    )

    final_word_count = len(article.split())

    return {
        "agent": "Editor",
        "status": "completed",
        "original_word_count": original_word_count,
        "final_word_count": final_word_count,
        "changes": [
            "Normalized whitespace",
            "Removed duplicate consecutive paragraphs",
            "Normalized excessive blank lines",
            "Corrected repeated punctuation"
        ],
        "article": article
    }


# ==================================================
# SEO SPECIALIST
# ==================================================

def seo_stage(
    article: str,
    primary_keyword: str
) -> dict:

    seo_result = seo_tool.run(
        text=article,
        primary_keyword=primary_keyword
    )

    word_result = word_count_tool.run(
        text=article
    )

    return {
        "agent": "SEO Specialist",
        "status": "completed",
        "seo_analysis": json.loads(seo_result),
        "readability_analysis": json.loads(word_result)
    }


# ==================================================
# PIPELINE EXECUTION
# ==================================================

def run_content_pipeline(
    brief: ContentBrief,
    progress_callback=None
) -> dict:
    """
    Execute the four-stage content production pipeline.
    """

    stages = []

    def report(stage: str, message: str):

        if progress_callback:
            progress_callback(
                stage,
                message
            )

    # --------------------------------------------------
    # STAGE 1: RESEARCHER
    # --------------------------------------------------

    report(
        "Researcher",
        "Preparing research brief..."
    )

    research = researcher_stage(brief)

    stages.append(research)

    # --------------------------------------------------
    # STAGE 2: WRITER
    # --------------------------------------------------

    report(
        "Writer",
        "Drafting the article..."
    )

    draft = writer_stage(
        brief,
        research
    )

    stages.append({
        "agent": "Writer",
        "status": "completed",
        "word_count": len(draft.split())
    })

    # --------------------------------------------------
    # STAGE 3: EDITOR
    # --------------------------------------------------

    report(
        "Editor",
        "Reviewing article structure and clarity..."
    )

    editing = editor_stage(draft)

    stages.append({
        "agent": "Editor",
        "status": "completed",
        "changes": editing["changes"]
    })

    final_article = editing["article"]

    # --------------------------------------------------
    # STAGE 4: SEO
    # --------------------------------------------------

    report(
        "SEO Specialist",
        "Analysing keywords and article structure..."
    )

    seo = seo_stage(
        final_article,
        brief.primary_keyword
    )

    stages.append(seo)

    # --------------------------------------------------
    # COMPLETION
    # --------------------------------------------------

    report(
        "Completed",
        "Content production pipeline completed."
    )

    return {
        "topic": brief.topic,
        "article": final_article,
        "research": research["output"],
        "editing": {
            "original_word_count": editing["original_word_count"],
            "final_word_count": editing["final_word_count"],
            "changes": editing["changes"]
        },
        "seo": seo["seo_analysis"],
        "readability": seo["readability_analysis"],
        "stages": stages
    }
