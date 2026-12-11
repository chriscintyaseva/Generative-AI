
import re

from backend.tools import TOOL_FUNCTIONS
from backend.memory import (
    save_message,
    get_conversation
)


MAX_ITERATIONS = 15


# ==================================================
# EXTRACT MATHEMATICAL EXPRESSION
# ==================================================

def extract_math_expression(query: str) -> str | None:

    text = query.lower().replace(",", "")

    # Example: 15% of 47832
    percentage = re.search(
        r"(\d+(?:\.\d+)?)\s*%\s*(?:of|dari)\s*(\d+(?:\.\d+)?)",
        text
    )

    if percentage:

        rate = percentage.group(1)
        amount = percentage.group(2)

        return f"({rate} / 100) * {amount}"

    # Example: 250 * 4
    expression = re.search(
        r"(?<![\w.])(\d+(?:\.\d+)?\s*[+\-*/%]\s*\d+(?:\.\d+)?)(?![\w.])",
        text
    )

    if expression:
        return expression.group(1)

    # Example: square root of 144
    square_root = re.search(
        r"(?:square root of|akar dari)\s*(\d+(?:\.\d+)?)",
        text
    )

    if square_root:
        return f"math.sqrt({square_root.group(1)})"

    return None


# ==================================================
# EXTRACT PYTHON CODE
# ==================================================

def extract_python_code(query: str) -> str | None:

    # Python code inside a Markdown code block.
    code_match = re.search(
        r"```(?:python)?\s*(.*?)```",
        query,
        flags=re.DOTALL | re.IGNORECASE
    )

    if code_match:
        return code_match.group(1).strip()

    query_lower = query.lower()

    # Generate a local Python example for Fibonacci requests.
    fibonacci_request = (
        "fibonacci" in query_lower
        and any(word in query_lower for word in [
            "generate",
            "create",
            "calculate",
            "buat",
            "hitung",
            "run",
            "execute",
            "jalankan"
        ])
    )

    if fibonacci_request:

        number_match = re.search(
            r"(?:first|pertama)\s+(\d+)",
            query_lower
        )

        count = (
            int(number_match.group(1))
            if number_match
            else 20
        )

        count = max(1, min(count, 1000))

        return f"""
numbers = [0, 1]

for i in range(2, {count}):
    numbers.append(numbers[-1] + numbers[-2])

numbers = numbers[:{count}]

print("Fibonacci numbers:")
print(numbers)

print("Sum:", sum(numbers))
"""

    # Recognize direct Python execution requests.
    execution_keywords = [
        "run python",
        "execute python",
        "run this code",
        "execute this code",
        "jalankan python",
        "eksekusi python"
    ]

    if any(keyword in query_lower for keyword in execution_keywords):

        return "print('Python REPL is ready.')"

    return None


# ==================================================
# EXTRACT SEARCH QUERY
# ==================================================

def extract_search_query(query: str) -> str:

    patterns = [
        r"search for information about",
        r"search for",
        r"search about",
        r"search",
        r"find information about",
        r"look up",
        r"cari informasi tentang",
        r"cari informasi",
        r"cari tentang",
        r"cari"
    ]

    cleaned = query.strip()

    for pattern in patterns:

        match = re.search(
            r"^\s*" + pattern + r"\s+",
            cleaned,
            flags=re.IGNORECASE
        )

        if match:
            cleaned = cleaned[match.end():]
            break

    # Remove common trailing instructions.
    cleaned = re.sub(
        r"\s+and\s+(summarise|summarize|explain|describe).*?$",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    cleaned = re.sub(
        r"\s+dan\s+(rangkum|jelaskan|uraikan).*?$",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    return cleaned.strip(" .?!")


# ==================================================
# DETECT TOOL CALLS
# ==================================================

def detect_tool_calls(query: str) -> list[dict]:

    query_lower = query.lower()

    calls = []

    # --------------------------------------------------
    # 1. CALCULATOR
    # --------------------------------------------------

    math_keywords = [
        "calculate",
        "calculation",
        "compute",
        "what is",
        "how much",
        "percentage",
        "percent",
        "persen",
        "hitung",
        "berapa",
        "jumlah",
        "hasil",
        "square root",
        "akar"
    ]

    expression = extract_math_expression(query)

    if expression and any(
        keyword in query_lower
        for keyword in math_keywords
    ):

        calls.append({
            "tool": "calculator",
            "input": {
                "expression": expression
            }
        })

    # --------------------------------------------------
    # 2. PYTHON REPL
    # --------------------------------------------------

    python_code = extract_python_code(query)

    if python_code:

        calls.append({
            "tool": "python_repl",
            "input": {
                "code": python_code
            }
        })

    # --------------------------------------------------
    # 3. WEB SEARCH (LOCAL KNOWLEDGE)
    # --------------------------------------------------

    search_keywords = [
        "search",
        "look up",
        "find information",
        "cari informasi",
        "cari tentang",
        "cari"
    ]

    if any(
        keyword in query_lower
        for keyword in search_keywords
    ):

        search_query = extract_search_query(query)

        if search_query:

            calls.append({
                "tool": "web_search",
                "input": {
                    "query": search_query
                }
            })

    # --------------------------------------------------
    # 4. GET DATE AND TIME
    # --------------------------------------------------

    datetime_keywords = [
        "today",
        "today's date",
        "current date",
        "current time",
        "date and time",
        "what time",
        "what date",
        "hari ini",
        "tanggal",
        "jam sekarang",
        "waktu sekarang"
    ]

    if any(
        keyword in query_lower
        for keyword in datetime_keywords
    ):

        calls.append({
            "tool": "get_datetime",
            "input": {}
        })

    # --------------------------------------------------
    # 5. SAVE NOTE
    # --------------------------------------------------

    save_keywords = [
        "save a note",
        "save note",
        "save this",
        "save the result",
        "remember this",
        "store this",
        "simpan catatan",
        "simpan hasil",
        "catat hasil",
        "ingat ini"
    ]

    if any(
        keyword in query_lower
        for keyword in save_keywords
    ):

        calls.append({
            "tool": "save_note",
            "input": {
                "title": "Agent Result",
                "content": query
            }
        })

    return calls[:MAX_ITERATIONS]


# ==================================================
# EXECUTE TOOL
# ==================================================

def execute_tool(
    tool_name: str,
    tool_input: dict,
    session_id: str
) -> str:

    function = TOOL_FUNCTIONS.get(tool_name)

    if function is None:
        return f"Error: Unknown tool '{tool_name}'."

    arguments = dict(tool_input)

    if tool_name == "save_note":

        arguments["session_id"] = session_id

    try:

        result = function(**arguments)

        return str(result)

    except Exception as error:

        return f"Tool error: {error}"


# ==================================================
# BUILD FINAL ANSWER
# ==================================================

def build_final_answer(
    query: str,
    tool_results: list[dict],
    previous_history: list[dict]
) -> str:

    if not tool_results:

        return (
            "I could not identify a supported operation "
            "for this request.\n\n"
            "Available tools:\n"
            "- calculator: mathematical calculations\n"
            "- python_repl: execute Python code\n"
            "- web_search: search local knowledge\n"
            "- get_datetime: retrieve current date and time\n"
            "- save_note: save a note to session memory\n\n"
            "For Python execution, provide code inside a "
            "Python code block."
        )

    answer_parts = [
        "Task processing completed."
    ]

    for item in tool_results:

        tool_name = item["tool"]
        result = item["result"]

        if tool_name == "calculator":

            answer_parts.append(
                f"**Calculation Result**\n\n{result}"
            )

        elif tool_name == "python_repl":

            answer_parts.append(
                "**Python Execution Output**\n\n"
                f"```text\n{result}\n```"
            )

        elif tool_name == "web_search":

            answer_parts.append(
                "**Local Knowledge Search Results**\n\n"
                f"```json\n{result}\n```"
            )

            answer_parts.append(
                "Note: These results come from a local "
                "knowledge collection, not live internet search."
            )

        elif tool_name == "get_datetime":

            answer_parts.append(
                f"**Current Date and Time**\n\n{result}"
            )

        elif tool_name == "save_note":

            answer_parts.append(
                f"**Save Note**\n\n{result}"
            )

    return "\n\n".join(answer_parts)


# ==================================================
# RUN AGENT
# ==================================================

def run_agent(
    query: str,
    session_id: str = "default"
) -> dict:

    # Retrieve previous session messages.
    history = get_conversation(
        session_id,
        limit=10
    )

    # Save user message.
    save_message(
        session_id=session_id,
        role="user",
        content=query
    )

    # Detect required tools.
    tool_calls = detect_tool_calls(query)

    tool_results = []

    # Execute tools sequentially.
    for call in tool_calls:

        tool_name = call["tool"]

        tool_input = dict(call["input"])

        # Save the previous tool output as a note.
        if tool_name == "save_note":

            previous_results = [
                item["result"]
                for item in tool_results
            ]

            if previous_results:

                tool_input["content"] = (
                    "Results from the current task:\n"
                    + "\n".join(previous_results)
                )

        result = execute_tool(
            tool_name=tool_name,
            tool_input=tool_input,
            session_id=session_id
        )

        tool_results.append({
            "tool": tool_name,
            "input": tool_input,
            "result": result
        })

    # Generate final response from tool outputs.
    answer = build_final_answer(
        query=query,
        tool_results=tool_results,
        previous_history=history
    )

    # Save assistant response.
    save_message(
        session_id=session_id,
        role="assistant",
        content=answer
    )

    return {
        "answer": answer,
        "tool_calls": tool_results,
        "iterations": len(tool_results),
        "session_id": session_id
    }


# ==================================================
# EXTRACT FINAL ANSWER
# ==================================================

def extract_final_answer(messages: list[dict]) -> str:

    for message in reversed(messages):

        if message.get("role") == "assistant":

            return message.get("content", "")

    return "No final answer produced."


# ==================================================
# EXTRACT TOOL CALLS
# ==================================================

def extract_tool_calls(messages: list[dict]) -> list[dict]:

    calls = []

    for message in messages:

        if message.get("role") == "assistant":

            for call in message.get("tool_calls", []):
                calls.append(call)

    return calls
