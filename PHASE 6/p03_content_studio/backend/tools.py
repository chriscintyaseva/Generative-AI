
import json
import re


# ==================================================
# TOOL 1: WORD COUNT AND READABILITY ANALYSER
# ==================================================

class WordCountTool:

    name = "Word and Readability Analyser"

    description = (
        "Count words, sentences, paragraphs, "
        "and estimate reading time."
    )

    def run(self, text: str) -> str:

        words = re.findall(
            r"\b[\w'-]+\b",
            text
        )

        sentences = [
            sentence
            for sentence in re.split(r"[.!?]+", text)
            if sentence.strip()
        ]

        paragraphs = [
            paragraph
            for paragraph in text.split("\n\n")
            if paragraph.strip()
        ]

        word_count = len(words)
        sentence_count = max(1, len(sentences))

        average_words = round(
            word_count / sentence_count,
            1
        )

        reading_time = round(
            word_count / 200,
            1
        )

        result = {
            "word_count": word_count,
            "sentence_count": len(sentences),
            "paragraph_count": len(paragraphs),
            "avg_words_per_sentence": average_words,
            "estimated_read_time_min": reading_time,
            "assessment": (
                "good"
                if 15 <= average_words <= 25
                else "needs adjustment"
            )
        }

        return json.dumps(
            result,
            indent=2
        )


# ==================================================
# TOOL 2: SEO KEYWORD ANALYSER
# ==================================================

class SEOAnalyserTool:

    name = "SEO Keyword Analyser"

    description = (
        "Analyse keyword density, heading structure, "
        "and SEO readiness."
    )

    def run(
        self,
        text: str,
        primary_keyword: str
    ) -> str:

        words = re.findall(
            r"\b[\w'-]+\b",
            text.lower()
        )

        keyword = primary_keyword.lower().strip()

        if not keyword:
            keyword_count = 0
        else:
            keyword_count = len(
                re.findall(
                    re.escape(keyword),
                    text.lower()
                )
            )

        density = round(
            keyword_count / max(len(words), 1) * 100,
            2
        )

        h1_count = len(
            re.findall(r"^#\s", text, re.MULTILINE)
        )

        h2_count = len(
            re.findall(r"^##\s", text, re.MULTILINE)
        )

        h3_count = len(
            re.findall(r"^###\s", text, re.MULTILINE)
        )

        has_bullets = bool(
            re.search(r"^[-*]\s", text, re.MULTILINE)
        )

        has_numbered = bool(
            re.search(r"^\d+\.\s", text, re.MULTILINE)
        )

        has_intro = len(
            [
                p for p in text.split("\n\n")
                if p.strip()
            ]
        ) >= 2

        score = 0

        if keyword_count > 0:
            score += 25

        if 0.5 <= density <= 2.5:
            score += 20

        if h1_count == 1:
            score += 15

        if h2_count >= 2:
            score += 15

        if has_bullets or has_numbered:
            score += 10

        if has_intro:
            score += 10

        if len(words) >= 300:
            score += 5

        result = {
            "primary_keyword": primary_keyword,
            "occurrences": keyword_count,
            "keyword_density_pct": density,
            "h1_count": h1_count,
            "h2_count": h2_count,
            "h3_count": h3_count,
            "has_lists": has_bullets or has_numbered,
            "word_count": len(words),
            "seo_score_out_of_100": score,
            "recommendation": (
                "publish-ready"
                if score >= 70
                else "needs improvement"
            )
        }

        return json.dumps(
            result,
            indent=2
        )


# ==================================================
# TOOL 3: RESEARCH SUMMARY
# ==================================================

class ResearchSummaryTool:

    name = "Research Topic Summariser"

    description = (
        "Create a preliminary research brief "
        "from a topic and target audience."
    )

    def run(
        self,
        topic: str,
        audience: str,
        reference_text: str = ""
    ) -> str:

        if reference_text.strip():

            paragraphs = [
                p.strip()
                for p in reference_text.split("\n\n")
                if p.strip()
            ]

            key_points = paragraphs[:5]

            source_note = (
                "Based on user-provided reference material."
            )

        else:

            key_points = [
                f"This article focuses on the topic of {topic}.",
                f"The content is prepared for {audience}.",
                f"The article should explain the main concepts of {topic}.",
                "Practical examples can help readers understand the subject.",
                "The article should distinguish established information "
                "from assumptions and recommendations."
            ]

            source_note = (
                "No reference material was supplied. "
                "These are planning points, not verified research findings."
            )

        result = {
            "topic": topic,
            "audience": audience,
            "key_points": key_points,
            "source_note": source_note,
            "recommended_angle": (
                f"A practical and audience-focused introduction "
                f"to {topic} for {audience}."
            ),
            "research_limitations": (
                "No live internet research or external sources "
                "were accessed."
            )
        }

        return json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        )


# ==================================================
# TOOL REGISTRY
# ==================================================

word_count_tool = WordCountTool()
seo_tool = SEOAnalyserTool()
research_tool = ResearchSummaryTool()
