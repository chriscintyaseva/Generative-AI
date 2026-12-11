
import streamlit as st
from pathlib import Path
from datetime import datetime

# ==========================================
# PHASE 5 - MODUL 18.4
# Multi-Page AI Application Structure
# ==========================================

st.set_page_config(
    page_title="Modul 18.4 - AI Application",
    page_icon="🤖",
    layout="wide"
)

# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "documents" not in st.session_state:
    st.session_state.documents = []

# ==========================================
# SIDEBAR COMPONENT
# ==========================================

def render_sidebar():
    with st.sidebar:
        st.title("AI Application")
        st.caption("Phase 5 - Modul 18.4")

        st.divider()

        st.subheader("Navigation")
        st.write("🏠 Home")
        st.write("💬 Chat")
        st.write("📚 RAG Documents")

        st.divider()

        st.subheader("Application Info")
        st.write("Version: 1.0")
        st.write("Mode: Local")

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


# ==========================================
# CHAT COMPONENT
# ==========================================

def render_chat():
    st.subheader("Chat Interface")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    prompt = st.chat_input("Type your message...")

    if prompt:
        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        response = generate_response(prompt)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

        st.rerun()


# ==========================================
# LOCAL RESPONSE FUNCTION
# ==========================================

def generate_response(prompt):
    text = prompt.lower()

    if any(word in text for word in ["hello", "hai", "halo", "hi"]):
        return "Hello! How can I help you today?"

    elif "python" in text:
        return (
            "Python is a programming language commonly used "
            "for automation, data analysis, and artificial intelligence."
        )

    elif "rag" in text:
        return (
            "RAG stands for Retrieval-Augmented Generation. "
            "It retrieves relevant information from documents "
            "before generating a response."
        )

    elif "memory" in text:
        return (
            "Memory allows an application to retain information "
            "from previous interactions."
        )

    elif "help" in text:
        return (
            "You can ask me about Python, RAG, AI, or memory systems."
        )

    else:
        return (
            "I received your message. This application currently "
            "uses local rule-based responses without an external AI API."
        )


# ==========================================
# RAG DOCUMENT COMPONENT
# ==========================================

def render_documents():
    st.subheader("Document Management")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["txt", "md"],
        accept_multiple_files=True
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in [
                doc["name"] for doc in st.session_state.documents
            ]:
                content = uploaded_file.read().decode(
                    "utf-8",
                    errors="ignore"
                )

                st.session_state.documents.append({
                    "name": uploaded_file.name,
                    "content": content,
                    "uploaded_at": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                })

    if st.session_state.documents:
        st.write("### Uploaded Documents")

        for index, document in enumerate(
            st.session_state.documents
        ):
            with st.expander(document["name"]):
                st.write("Uploaded:", document["uploaded_at"])
                st.write(document["content"][:1000])

                if st.button(
                    "Delete",
                    key=f"delete_{index}"
                ):
                    st.session_state.documents.pop(index)
                    st.rerun()
    else:
        st.info("No documents uploaded yet.")


# ==========================================
# MAIN APPLICATION
# ==========================================

render_sidebar()

st.title("Multi-Page AI Application")
st.caption("Phase 5 | Modul 18.4")

st.write(
    "This application demonstrates a modular application "
    "structure using Streamlit components."
)

tab1, tab2, tab3 = st.tabs([
    "Home",
    "Chat",
    "Documents"
])

with tab1:
    st.header("Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Chat Messages",
            len(st.session_state.messages)
        )

    with col2:
        st.metric(
            "Documents",
            len(st.session_state.documents)
        )

    with col3:
        st.metric(
            "Application Status",
            "Running"
        )

    st.divider()

    st.subheader("Application Features")

    st.markdown("""
    - Modular component functions
    - Chat interface
    - Document management
    - Session state management
    - Local rule-based responses
    """)

with tab2:
    render_chat()

with tab3:
    render_documents()

st.divider()

st.caption("Phase 5 - Modul 18.4 | Local AI Application")
