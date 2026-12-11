
import json
import re
import time

import requests
import streamlit as st


# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Multi-Agent Content Studio",
    page_icon="✍️",
    layout="wide"
)


BACKEND = "http://127.0.0.1:8000"


# ==================================================
# SESSION STATE
# ==================================================

if "articles" not in st.session_state:
    st.session_state.articles = []

if "job_id" not in st.session_state:
    st.session_state.job_id = None


# ==================================================
# HEADER
# ==================================================

st.title("Multi-Agent Content Studio")

st.caption(
    "A local content production pipeline: "
    "Researcher → Writer → Editor → SEO Specialist."
)


# ==================================================
# SIDEBAR: CONTENT BRIEF
# ==================================================

with st.sidebar:

    st.header("Content Brief")

    topic = st.text_input(
        "Topic",
        placeholder="e.g. Introduction to Machine Learning"
    )

    keyword = st.text_input(
        "Primary Keyword",
        placeholder="e.g. machine learning"
    )

    audience = st.selectbox(
        "Target Audience",
        [
            "software developers",
            "data scientists",
            "product managers",
            "business executives",
            "technical beginners"
        ]
    )

    tone = st.selectbox(
        "Writing Tone",
        [
            "professional",
            "conversational",
            "technical",
            "educational"
        ]
    )

    target_words = st.slider(
        "Target Word Count",
        min_value=400,
        max_value=2000,
        value=800,
        step=100
    )

    reference_text = st.text_area(
        "Reference Material (Optional)",
        placeholder=(
            "Paste your own notes or reference "
            "material here. The Researcher stage "
            "will use this text."
        ),
        height=160
    )

    generate = st.button(
        "Generate Article",
        type="primary",
        use_container_width=True,
        disabled=not (
            topic.strip()
            and keyword.strip()
        )
    )

    st.divider()

    st.caption(
        "This application uses local Python processing "
        "and templates. It does not use external AI APIs."
    )

    # --------------------------------------------------
    # PAST ARTICLES
    # --------------------------------------------------

    if st.session_state.articles:

        st.header("Past Articles")

        for index, article in enumerate(
            reversed(st.session_state.articles)
        ):

            st.caption(
                f"{index + 1}. {article['topic']}"
            )


# ==================================================
# MAIN LAYOUT
# ==================================================

col_progress, col_article = st.columns(
    [1, 2]
)


# ==================================================
# PIPELINE PROGRESS
# ==================================================

with col_progress:

    st.subheader("Pipeline Progress")

    pipeline_steps = [
        "Researcher",
        "Writer",
        "Editor",
        "SEO Specialist"
    ]

    step_placeholders = {}

    for step in pipeline_steps:

        step_placeholders[step] = st.empty()

        step_placeholders[step].markdown(
            f"⏳ **{step}** – Waiting"
        )

    progress_bar = st.progress(0)

    status_placeholder = st.empty()

    log_placeholder = st.container()


# ==================================================
# ARTICLE OUTPUT
# ==================================================

with col_article:

    st.subheader("Generated Article")

    article_placeholder = st.empty()

    download_placeholder = st.empty()

    analysis_placeholder = st.empty()


# ==================================================
# GENERATE ARTICLE
# ==================================================

if generate:

    # Reset previous output.
    st.session_state.job_id = None

    for step in pipeline_steps:

        step_placeholders[step].markdown(
            f"⏳ **{step}** – Waiting"
        )

    progress_bar.progress(0)

    article_placeholder.empty()
    download_placeholder.empty()
    analysis_placeholder.empty()

    payload = {
        "topic": topic.strip(),
        "primary_keyword": keyword.strip(),
        "audience": audience,
        "tone": tone,
        "target_words": target_words,
        "reference_text": reference_text
    }

    try:

        # --------------------------------------------------
        # CREATE JOB
        # --------------------------------------------------

        response = requests.post(
            f"{BACKEND}/content/generate",
            json=payload,
            timeout=15
        )

        response.raise_for_status()

        job_data = response.json()

        job_id = job_data["job_id"]

        st.session_state.job_id = job_id

        status_placeholder.info(
            f"Job created: {job_id}"
        )

        # --------------------------------------------------
        # STREAM PROGRESS
        # --------------------------------------------------

        with requests.get(
            f"{BACKEND}/content/jobs/{job_id}/stream",
            stream=True,
            timeout=(10, 300)
        ) as stream_response:

            stream_response.raise_for_status()

            for line in stream_response.iter_lines(
                decode_unicode=True
            ):

                if not line:
                    continue

                if not line.startswith("data:"):
                    continue

                raw_data = line[5:].strip()

                if not raw_data:
                    continue

                data = json.loads(raw_data)

                event_type = data.get("type")

                # ------------------------------------------
                # PROGRESS EVENT
                # ------------------------------------------

                if event_type == "progress":

                    stage = data.get("stage")
                    message = data.get("message", "")

                    if stage in step_placeholders:

                        step_index = (
                            pipeline_steps.index(stage)
                        )

                        step_placeholders[stage].markdown(
                            f"🔄 **{stage}** – In progress"
                        )

                        progress_bar.progress(
                            min(
                                (step_index + 0.5)
                                / len(pipeline_steps),
                                1.0
                            )
                        )

                    with log_placeholder:

                        st.caption(
                            f"{stage}: {message}"
                        )

                # ------------------------------------------
                # DONE EVENT
                # ------------------------------------------

                elif event_type == "done":

                    result = data.get(
                        "result",
                        {}
                    )

                    article = result.get(
                        "article",
                        ""
                    )

                    for step in pipeline_steps:

                        step_placeholders[step].markdown(
                            f"✅ **{step}** – Complete"
                        )

                    progress_bar.progress(1.0)

                    status_placeholder.success(
                        "Content production completed."
                    )

                    article_placeholder.markdown(
                        article
                    )

                    # Save article in Streamlit session.
                    st.session_state.articles.append({
                        "topic": topic,
                        "keyword": keyword,
                        "content": article,
                        "seo": result.get("seo", {})
                    })

                    # --------------------------------------
                    # DOWNLOAD ARTICLE
                    # --------------------------------------

                    filename = re.sub(
                        r"[^a-zA-Z0-9_-]+",
                        "_",
                        topic.lower()
                    ).strip("_")

                    download_placeholder.download_button(
                        label="Download Article (.md)",
                        data=article,
                        file_name=f"{filename}.md",
                        mime="text/markdown",
                        use_container_width=True
                    )

                    # --------------------------------------
                    # SEO ANALYSIS
                    # --------------------------------------

                    with analysis_placeholder.container():

                        st.divider()

                        st.subheader("SEO Analysis")

                        seo = result.get(
                            "seo",
                            {}
                        )

                        readability = result.get(
                            "readability",
                            {}
                        )

                        metric1, metric2, metric3 = st.columns(3)

                        metric1.metric(
                            "SEO Score",
                            f"{seo.get('seo_score_out_of_100', 0)}/100"
                        )

                        metric2.metric(
                            "Word Count",
                            seo.get("word_count", 0)
                        )

                        metric3.metric(
                            "Keyword Density",
                            f"{seo.get('keyword_density_pct', 0)}%"
                        )

                        st.write(
                            "**Recommendation:**",
                            seo.get(
                                "recommendation",
                                "Not available"
                            )
                        )

                        with st.expander(
                            "Readability Details"
                        ):

                            st.json(readability)

                        with st.expander(
                            "Full SEO Report"
                        ):

                            st.json(seo)

                    break

                # ------------------------------------------
                # ERROR EVENT
                # ------------------------------------------

                elif event_type == "error":

                    status_placeholder.error(
                        data.get(
                            "message",
                            "Pipeline failed."
                        )
                    )

                    break

    except requests.exceptions.ConnectionError:

        status_placeholder.error(
            "Cannot connect to backend. "
            "Start it using: "
            "uvicorn backend.main:app --reload --port 8000"
        )

    except requests.exceptions.Timeout:

        status_placeholder.error(
            "The request timed out."
        )

    except requests.exceptions.RequestException as error:

        status_placeholder.error(
            f"Request error: {error}"
        )

    except Exception as error:

        status_placeholder.error(
            f"Unexpected error: {error}"
        )


# ==================================================
# PAST ARTICLE VIEWER
# ==================================================

if st.session_state.articles:

    st.divider()

    st.subheader("Article History")

    for index, article in enumerate(
        reversed(st.session_state.articles)
    ):

        with st.expander(
            article["topic"]
        ):

            st.markdown(
                article["content"]
            )

            filename = re.sub(
                r"[^a-zA-Z0-9_-]+",
                "_",
                article["topic"].lower()
            ).strip("_")

            st.download_button(
                "Download this article",
                data=article["content"],
                file_name=f"{filename}.md",
                mime="text/markdown",
                key=f"download_history_{index}"
            )
