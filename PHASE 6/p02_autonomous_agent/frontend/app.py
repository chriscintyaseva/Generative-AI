
import json
import os
import uuid

import requests
import streamlit as st


# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Autonomous AI Agent",
    page_icon="🤖",
    layout="wide"
)


BACKEND = os.environ.get(
    "AGENT_BACKEND_URL",
    "http://127.0.0.1:8000"
)


# ==================================================
# SESSION STATE
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]

if "pending_query" not in st.session_state:
    st.session_state.pending_query = None


# ==================================================
# HEADER
# ==================================================

st.title("🤖 Autonomous AI Agent")

st.caption(
    "Local agent with five tools, multi-step execution, "
    "SQLite memory, and real-time progress events."
)


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.header("Session")

    st.caption(
        f"Session ID: `{st.session_state.session_id}`"
    )

    if st.button(
        "New session",
        use_container_width=True
    ):

        st.session_state.session_id = str(
            uuid.uuid4()
        )[:8]

        st.session_state.messages = []
        st.session_state.pending_query = None

        st.rerun()

    st.divider()

    st.header("Example Tasks")

    examples = [
        "What is 15% of 47832?",
        "Calculate 250 * 4 and save the result as a note.",
        "Search for information about Python programming.",
        "What is today's date and current time?",
        "Run Python code to generate the first 20 Fibonacci numbers."
    ]

    for example in examples:

        if st.button(
            example,
            use_container_width=True
        ):

            st.session_state.pending_query = example

    st.divider()

    st.header("Available Tools")

    st.markdown(
        """
        - **calculator** – mathematical operations
        - **python_repl** – execute supplied Python code
        - **web_search** – search local knowledge
        - **get_datetime** – current date and time
        - **save_note** – save session notes
        """
    )

    st.divider()

    st.caption(
        "The agent uses local rule-based tool selection. "
        "It does not use an external LLM."
    )


# ==================================================
# RENDER MESSAGE HISTORY
# ==================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("tool_calls"):

            with st.expander(
                f"{len(message['tool_calls'])} tool call(s)"
            ):

                for call in message["tool_calls"]:

                    st.markdown(
                        f"**{call['tool']}**"
                    )

                    st.json(call["input"])

                    st.caption(
                        str(call["result"])[:500]
                    )


# ==================================================
# INPUT
# ==================================================

query = st.chat_input(
    "Ask the agent anything..."
)


if not query and st.session_state.pending_query:

    query = st.session_state.pending_query

    st.session_state.pending_query = None


# ==================================================
# PROCESS QUERY
# ==================================================

if query:

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        status = st.empty()

        tools_log = st.container()

        answer_placeholder = st.empty()

        tool_calls_seen = []

        final_answer = ""

        try:

            with requests.post(
                f"{BACKEND}/agent/query/stream",
                json={
                    "query": query,
                    "session_id": st.session_state.session_id
                },
                stream=True,
                timeout=(10, 120)
            ) as response:

                response.raise_for_status()

                for line in response.iter_lines():

                    if not line:
                        continue

                    if isinstance(line, bytes):
                        line = line.decode("utf-8")

                    if not line.startswith("data:"):
                        continue

                    raw_data = line[5:].strip()

                    if not raw_data:
                        continue

                    data = json.loads(raw_data)

                    event_type = data.get("type")

                    # ----------------------------------
                    # THINKING
                    # ----------------------------------

                    if event_type == "thinking":

                        status.info(
                            data.get("text", "Processing...")
                        )

                    # ----------------------------------
                    # TOOL CALL
                    # ----------------------------------

                    elif event_type == "tool_call":

                        tool_name = data.get(
                            "tool",
                            "unknown"
                        )

                        tool_input = data.get(
                            "input",
                            {}
                        )

                        status.info(
                            f"Using tool: {tool_name}"
                        )

                        tool_calls_seen.append({
                            "tool": tool_name,
                            "input": tool_input,
                            "result": ""
                        })

                        with tools_log.expander(
                            f"Tool: {tool_name}",
                            expanded=True
                        ):

                            st.json(tool_input)

                    # ----------------------------------
                    # TOOL RESULT
                    # ----------------------------------

                    elif event_type == "tool_result":

                        tool_name = data.get(
                            "tool",
                            "unknown"
                        )

                        result = data.get(
                            "content",
                            ""
                        )

                        status.success(
                            f"Tool completed: {tool_name}"
                        )

                        for call in reversed(tool_calls_seen):

                            if (
                                call["tool"] == tool_name
                                and not call["result"]
                            ):

                                call["result"] = result
                                break

                        with tools_log.expander(
                            f"Result: {tool_name}",
                            expanded=False
                        ):

                            st.code(
                                result,
                                language="text"
                            )

                    # ----------------------------------
                    # DONE
                    # ----------------------------------

                    elif event_type == "done":

                        final_answer = data.get(
                            "answer",
                            "No final answer produced."
                        )

                        status.empty()

                        answer_placeholder.markdown(
                            final_answer
                        )

                        tool_calls_seen = data.get(
                            "tool_calls",
                            tool_calls_seen
                        )

        except requests.exceptions.ConnectionError:

            final_answer = (
                "Cannot connect to the agent backend.\n\n"
                "Start the backend with:\n\n"
                "`uvicorn backend.main:app --reload --port 8000`"
            )

            status.empty()

            answer_placeholder.error(
                final_answer
            )

        except requests.exceptions.Timeout:

            final_answer = (
                "The request timed out. "
                "Try a simpler task."
            )

            status.empty()

            answer_placeholder.error(
                final_answer
            )

        except Exception as error:

            final_answer = f"Error: {error}"

            status.empty()

            answer_placeholder.error(
                final_answer
            )

    st.session_state.messages.append({
        "role": "assistant",
        "content": final_answer,
        "tool_calls": tool_calls_seen
    })


# ==================================================
# SESSION NOTES
# ==================================================

with st.sidebar:

    st.divider()

    st.header("Saved Notes")

    try:

        response = requests.get(
            f"{BACKEND}/agent/sessions/"
            f"{st.session_state.session_id}/notes",
            timeout=5
        )

        response.raise_for_status()

        notes = response.json().get(
            "notes",
            []
        )

        if not notes:

            st.caption("No saved notes yet.")

        else:

            for note in notes:

                with st.expander(note["title"]):

                    st.write(note["content"])

                    st.caption(
                        note["created_at"]
                    )

    except requests.exceptions.RequestException:

        st.caption(
            "Notes will appear when the backend is running."
        )
