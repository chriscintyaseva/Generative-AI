
import os
import tempfile

import streamlit as st

from pathlib import Path

from src.indexer import ResearchIndex
from src.retriever import Retriever
from src.generator import stream_answer

from src.citations import (
    extract_cited_sources,
    format_sources_for_display
)


st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide"
)


# --------------------------------------------------
# Cached resources
# --------------------------------------------------

@st.cache_resource
def get_index():

    return ResearchIndex(
        persist_dir="data/chroma_db"
    )


@st.cache_resource
def get_retriever(_index):

    return Retriever(_index)


index = get_index()
retriever = get_retriever(index)


# --------------------------------------------------
# Session state
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "source_filter" not in st.session_state:
    st.session_state.source_filter = []


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.title("🔬 Research Assistant")

    st.caption(
        "Upload documents, ask questions, "
        "and get answers with source citations."
    )

    st.divider()

    st.subheader("Upload Documents")

    uploaded_files = st.file_uploader(
        "PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        help="Upload one or more documents to index."
    )

    if uploaded_files:

        for uploaded_file in uploaded_files:

            if not index.is_indexed(uploaded_file.name):

                with st.spinner(
                    f"Indexing {uploaded_file.name}..."
                ):

                    suffix = Path(
                        uploaded_file.name
                    ).suffix

                    temp_path = None

                    try:

                        with tempfile.NamedTemporaryFile(
                            delete=False,
                            suffix=suffix
                        ) as temp_file:

                            temp_file.write(
                                uploaded_file.getvalue()
                            )

                            temp_path = temp_file.name

                        number_of_chunks = index.add_file(
                            temp_path,
                            source_name=uploaded_file.name
                        )

                        if number_of_chunks > 0:

                            st.success(
                                f"{uploaded_file.name}: "
                                f"{number_of_chunks} chunks indexed."
                            )

                        else:

                            st.warning(
                                f"No readable text found in "
                                f"{uploaded_file.name}."
                            )

                    except Exception as error:

                        st.error(
                            f"Failed to index "
                            f"{uploaded_file.name}: {error}"
                        )

                    finally:

                        if temp_path and os.path.exists(temp_path):
                            os.unlink(temp_path)

            else:

                st.info(
                    f"Already indexed: {uploaded_file.name}"
                )

    # --------------------------------------------------
    # Indexed documents
    # --------------------------------------------------

    indexed_sources = index.indexed_sources()

    if indexed_sources:

        st.divider()
        st.subheader("Indexed Documents")

        for source in indexed_sources:

            col1, col2 = st.columns([4, 1])

            col1.caption(f"📄 {source}")

            if col2.button(
                "✕",
                key=f"delete_{source}",
                help=f"Remove {source}"
            ):

                removed = index.remove_file(source)

                st.success(
                    f"Removed {removed} chunks from {source}."
                )

                st.rerun()

    # --------------------------------------------------
    # Source filtering
    # --------------------------------------------------

    st.divider()
    st.subheader("Filter Sources")

    selected_sources = st.multiselect(
        "Search only these documents",
        options=indexed_sources,
        default=[],
        key="source_filter",
        help="Leave empty to search all documents."
    )

    # --------------------------------------------------
    # Settings
    # --------------------------------------------------

    st.divider()

    with st.expander("Settings"):

        k = st.slider(
            "Chunks to retrieve",
            min_value=3,
            max_value=10,
            value=6
        )

        min_score = st.slider(
            "Minimum relevance score",
            min_value=0.0,
            max_value=0.9,
            value=0.05,
            step=0.05
        )

        show_chunks = st.checkbox(
            "Show retrieved chunks",
            value=False
        )

    if st.button(
        "Clear conversation",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------
# Main chat area
# --------------------------------------------------

st.title("AI Research Assistant")

st.caption(
    "Local document research using TF-IDF-style "
    "text retrieval and extractive answers."
)


if not indexed_sources:

    st.info(
        "Upload one or more PDF, TXT, or MD documents "
        "in the sidebar to get started."
    )

else:

    st.caption(
        f"Searching across **{len(indexed_sources)}** "
        f"document(s) · **{index.total_chunks:,}** total chunks"
    )


# --------------------------------------------------
# Render conversation history
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# --------------------------------------------------
# User question
# --------------------------------------------------

question = st.chat_input(
    "Ask a research question...",
    disabled=(len(indexed_sources) == 0)
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # --------------------------------------------------
    # Retrieve relevant document chunks
    # --------------------------------------------------

    source_filter = selected_sources or None

    chunks = retriever.retrieve(
        query=question,
        k=k,
        source_filter=source_filter,
        min_score=min_score
    )

    # --------------------------------------------------
    # Display retrieved chunks
    # --------------------------------------------------

    if show_chunks:

        with st.expander(
            f"Retrieved {len(chunks)} chunk(s)"
        ):

            for number, chunk in enumerate(
                chunks,
                start=1
            ):

                st.markdown(
                    f"**[Source {number}]** "
                    f"`{chunk.source}` "
                    f"p. {chunk.page} "
                    f"· score {chunk.score:.3f}"
                )

                st.caption(chunk.text)

                st.divider()

    # --------------------------------------------------
    # Generate answer
    # --------------------------------------------------

    if not chunks:

        answer = (
            "I don't have enough information to answer "
            "that from the indexed documents. "
            "Try another question or lower the minimum "
            "relevance score."
        )

        with st.chat_message("assistant"):
            st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

    else:

        # Use the previous conversation as context metadata.
        history = [
            {
                "role": message["role"],
                "content": message["content"]
            }
            for message in st.session_state.messages[:-1][-6:]
            if message["role"] in ("user", "assistant")
        ]

        with st.chat_message("assistant"):

            full_text = st.write_stream(
                stream_answer(
                    question=question,
                    chunks=chunks,
                    history=history
                )
            )

            cited = extract_cited_sources(
                full_text,
                chunks
            )

            source_text = format_sources_for_display(
                cited
            )

            if source_text:
                st.markdown(source_text)

        final_content = full_text + source_text

        st.session_state.messages.append({
            "role": "assistant",
            "content": final_content
        })
