
import streamlit as st
import time
import random

from collections import defaultdict, deque
from dataclasses import dataclass, field

# ==========================================
# PHASE 5 - MODUL 20.6
# METRICS DASHBOARD
# ==========================================

st.set_page_config(
    page_title="Modul 20.6 - Metrics Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("GenAI System Metrics")
st.caption("Phase 5 - Modul 20.6")

# ==========================================
# METRICS STORE
# ==========================================

@dataclass
class MetricsStore:

    latencies: deque = field(
        default_factory=lambda: deque(maxlen=500)
    )

    token_costs: deque = field(
        default_factory=lambda: deque(maxlen=500)
    )

    eval_scores: dict = field(
        default_factory=lambda: defaultdict(list)
    )

    request_count: int = 0

    error_count: int = 0


# ==========================================
# LOAD SAMPLE METRICS
# ==========================================

@st.cache_resource
def get_metrics():

    store = MetricsStore()

    rng = random.Random(42)

    # Generate demonstration data
    for _ in range(200):

        store.latencies.append(
            max(10, rng.gauss(450, 80))
        )

        store.token_costs.append(
            max(0, rng.gauss(0.004, 0.001))
        )

        store.eval_scores["faithfulness"].append(
            min(1.0, max(0, rng.gauss(0.85, 0.08)))
        )

        store.eval_scores["answer_relevance"].append(
            min(1.0, max(0, rng.gauss(0.88, 0.06)))
        )

        store.eval_scores["hallucination"].append(
            min(1.0, max(0, rng.gauss(0.92, 0.05)))
        )

    store.request_count = 1420

    store.error_count = 12

    return store


metrics = get_metrics()

latencies = list(metrics.latencies)

costs = list(metrics.token_costs)


# ==========================================
# KPI DASHBOARD
# ==========================================

st.header("1. System Overview")

k1, k2, k3, k4 = st.columns(4)

average_latency = (
    sum(latencies) / len(latencies)
    if latencies else 0
)

average_cost = (
    sum(costs) / len(costs)
    if costs else 0
)

error_rate = (
    metrics.error_count / max(metrics.request_count, 1)
)

k1.metric(
    "Total Requests",
    f"{metrics.request_count:,}"
)

k2.metric(
    "Error Rate",
    f"{error_rate:.1%}"
)

k3.metric(
    "Average Latency",
    f"{average_latency:.0f} ms"
)

k4.metric(
    "Average Cost / Request",
    f"${average_cost:.5f}"
)

st.divider()


# ==========================================
# LATENCY DISTRIBUTION
# ==========================================

st.header("2. Latency Distribution")

sorted_latencies = sorted(latencies)

if sorted_latencies:

    n = len(sorted_latencies)

    p50 = sorted_latencies[int(n * 0.50)]

    p95 = sorted_latencies[
        min(int(n * 0.95), n - 1)
    ]

    p99 = sorted_latencies[
        min(int(n * 0.99), n - 1)
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric("P50 Latency", f"{p50:.0f} ms")

    c2.metric("P95 Latency", f"{p95:.0f} ms")

    c3.metric("P99 Latency", f"{p99:.0f} ms")

    st.line_chart(sorted_latencies)

st.divider()


# ==========================================
# EVALUATION SCORES
# ==========================================

st.header("3. Evaluation Scores")

col1, col2 = st.columns(2)

with col1:

    st.subheader("RAG Evaluation")

    for metric, values in metrics.eval_scores.items():

        average = sum(values) / len(values)

        st.progress(
            average,
            text=f"{metric}: {average:.3f}"
        )

with col2:

    st.subheader("Evaluation Summary")

    for metric, values in metrics.eval_scores.items():

        average = sum(values) / len(values)

        st.metric(
            metric.replace("_", " ").title(),
            f"{average:.3f}"
        )

st.divider()


# ==========================================
# COST OVER TIME
# ==========================================

st.header("4. Cost per Request")

st.line_chart(costs)

st.write(
    "The chart displays simulated local demonstration data."
)

st.divider()


# ==========================================
# REFRESH
# ==========================================

st.header("5. Dashboard Controls")

if st.button("Refresh Metrics"):

    get_metrics.clear()

    st.rerun()

st.caption(
    f"Last updated: {time.strftime('%H:%M:%S')}"
)

st.caption(
    "Phase 5 - Modul 20.6 | Metrics Dashboard"
)
