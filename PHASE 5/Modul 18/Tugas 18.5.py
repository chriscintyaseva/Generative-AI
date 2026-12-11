
import streamlit as st
import pandas as pd
import time
from pathlib import Path

# ==========================================
# PHASE 5 - MODUL 18.5
# Streamlit Caching and Performance
# ==========================================

st.set_page_config(
    page_title="Modul 18.5 - Performance",
    page_icon="⚡",
    layout="wide"
)

st.title("Streamlit Caching and Performance")
st.caption("Phase 5 - Modul 18.5")

st.write(
    "This application demonstrates caching techniques "
    "to improve Streamlit application performance."
)

# ==========================================
# 1. CACHE RESOURCE
# ==========================================

@st.cache_resource
def load_vectorizer():
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=1000
    )

    return vectorizer


# ==========================================
# 2. CACHE DATA
# ==========================================

@st.cache_data(ttl=3600)
def load_sample_data():
    time.sleep(2)

    data = {
        "Document": [
            "Introduction to Artificial Intelligence",
            "Machine Learning Fundamentals",
            "Retrieval Augmented Generation",
            "Natural Language Processing",
            "Deep Learning Concepts"
        ],
        "Category": [
            "AI",
            "Machine Learning",
            "RAG",
            "NLP",
            "Deep Learning"
        ],
        "Pages": [10, 15, 20, 12, 18]
    }

    return pd.DataFrame(data)


# ==========================================
# 3. PROGRESS INDICATOR
# ==========================================

def process_documents(documents):
    results = []

    progress_bar = st.progress(0)
    status_text = st.empty()

    total = len(documents)

    for index, document in enumerate(documents):
        status_text.text(
            f"Processing document: {document}"
        )

        # Simulate document processing
        time.sleep(0.5)

        results.append({
            "Document": document,
            "Status": "Completed"
        })

        progress_bar.progress(
            (index + 1) / total
        )

    status_text.success("All documents processed!")

    return pd.DataFrame(results)


# ==========================================
# 4. CACHE DEMONSTRATION
# ==========================================

st.header("1. Cache Resource")

vectorizer = load_vectorizer()

st.success(
    "TF-IDF Vectorizer loaded successfully."
)

st.write(
    "The @st.cache_resource decorator stores "
    "a reusable resource such as a model or vectorizer."
)

st.divider()

# ==========================================
# 5. DATA CACHING DEMONSTRATION
# ==========================================

st.header("2. Cache Data")

if st.button("Load Sample Data"):
    start_time = time.perf_counter()

    df = load_sample_data()

    elapsed_time = time.perf_counter() - start_time

    st.dataframe(
        df,
        use_container_width=True
    )

    st.info(
        f"Loading time: {elapsed_time:.4f} seconds"
    )

st.write(
    "The @st.cache_data decorator stores the result "
    "of data-processing functions."
)

st.divider()

# ==========================================
# 6. DOCUMENT PROCESSING
# ==========================================

st.header("3. Processing with Progress Bar")

documents = [
    "document_01.txt",
    "document_02.txt",
    "document_03.txt",
    "document_04.txt",
    "document_05.txt"
]

if st.button("Start Document Processing"):
    result_df = process_documents(documents)

    st.subheader("Processing Results")

    st.dataframe(
        result_df,
        use_container_width=True
    )

st.divider()

# ==========================================
# 7. CACHE CLEARING
# ==========================================

st.header("4. Clear Cache")

if st.button("Clear Application Cache"):
    st.cache_data.clear()
    st.cache_resource.clear()

    st.success("Application cache cleared successfully!")

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Phase 5 - Modul 18.5 | Streamlit Performance Optimization"
)
