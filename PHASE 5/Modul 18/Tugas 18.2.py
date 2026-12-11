
# chat_app.py

import streamlit as st
from datetime import datetime


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Local Chat App",
    page_icon="💬",
    layout="centered"
)

st.title("Local Chat App")
st.caption("Simple rule-based chatbot using Python")


# ==========================================
# LOCAL RESPONSE ENGINE
# ==========================================

def generate_response(user_input: str) -> str:
    """
    Menghasilkan respons berdasarkan aturan sederhana.
    Tidak menggunakan LLM atau API.
    """

    text = user_input.lower().strip()

    if not text:
        return "Please enter a message."

    if any(word in text for word in ["hello", "hi", "halo", "hai"]):
        return "Hello! How can I help you today?"

    elif "rag" in text:
        return (
            "RAG stands for Retrieval-Augmented Generation. "
            "It combines information retrieval with answer generation."
        )

    elif "python" in text:
        return (
            "Python is a programming language commonly used "
            "for data science, automation, and AI development."
        )

    elif "memory" in text:
        return (
            "Memory allows a chatbot to retain relevant information "
            "from previous interactions."
        )

    elif "help" in text:
        return (
            "You can ask about Python, RAG, or memory. "
            "This application uses predefined local responses."
        )

    elif any(word in text for word in ["bye", "goodbye", "dadah"]):
        return "Goodbye! Have a great day."

    else:
        return (
            "Sorry, I don't have a predefined response for that question. "
            "Try asking about Python, RAG, or memory."
        )


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# SIDEBAR SETTINGS
# ==========================================

with st.sidebar:
    st.header("Settings")

    st.write("Chat Settings")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("Local Chat App")
    st.caption("No external API required.")


# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ==========================================
# HANDLE USER INPUT
# ==========================================

if user_input := st.chat_input("Type a message..."):

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate local response
    response_text = generate_response(user_input)

    with st.chat_message("assistant"):
        st.markdown(response_text)

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response_text
    })
