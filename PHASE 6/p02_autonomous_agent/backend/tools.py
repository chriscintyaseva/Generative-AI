
import ast
import json
import math
import operator
import os
import subprocess
import sys
import tempfile

from datetime import datetime
from pathlib import Path


# ==================================================
# TOOL 1: CALCULATOR
# ==================================================

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_calculate_node(node):

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value

        raise ValueError("Only numeric values are allowed.")

    if isinstance(node, ast.BinOp):

        operation = _ALLOWED_OPERATORS.get(
            type(node.op)
        )

        if operation is None:
            raise ValueError("Unsupported operator.")

        left = _safe_calculate_node(node.left)
        right = _safe_calculate_node(node.right)

        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent is too large.")

        return operation(left, right)

    if isinstance(node, ast.UnaryOp):

        operation = _ALLOWED_OPERATORS.get(
            type(node.op)
        )

        if operation is None:
            raise ValueError("Unsupported unary operator.")

        return operation(
            _safe_calculate_node(node.operand)
        )

    if isinstance(node, ast.Name):

        constants = {
            "pi": math.pi,
            "e": math.e
        }

        if node.id in constants:
            return constants[node.id]

        raise ValueError("Unknown variable.")

    raise ValueError("Unsupported mathematical expression.")


def calculator(expression: str) -> str:

    try:

        tree = ast.parse(
            expression,
            mode="eval"
        )

        result = _safe_calculate_node(
            tree.body
        )

        if not math.isfinite(float(result)):
            return "Error: result is not finite."

        return str(round(float(result), 8))

    except Exception as error:
        return f"Error: {error}"


# ==================================================
# TOOL 2: PYTHON REPL
# ==================================================

def python_repl(code: str) -> str:
    """
    Execute Python code in a temporary subprocess.

    Only run trusted code. A subprocess timeout is not
    a complete operating-system security sandbox.
    """

    filename = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            encoding="utf-8",
            delete=False
        ) as file:

            file.write(code)
            filename = file.name

        result = subprocess.run(
            [sys.executable, filename],
            capture_output=True,
            text=True,
            timeout=15
        )

        output = (
            result.stdout + result.stderr
        ).strip()

        if not output:
            output = "(no output)"

        return output[:3000]

    except subprocess.TimeoutExpired:
        return "Error: execution timed out (15 second limit)."

    except Exception as error:
        return f"Error: {error}"

    finally:

        if filename and os.path.exists(filename):
            os.unlink(filename)


# ==================================================
# TOOL 3: LOCAL WEB SEARCH
# ==================================================

LOCAL_KNOWLEDGE = [
    {
        "title": "Python Programming",
        "content": (
            "Python is a general-purpose programming language "
            "used for automation, data analysis, and application development."
        ),
        "keywords": ["python", "programming", "code"]
    },
    {
        "title": "FastAPI Framework",
        "content": (
            "FastAPI is a Python framework for building APIs. "
            "It supports asynchronous endpoints and automatic API documentation."
        ),
        "keywords": ["fastapi", "api", "backend"]
    },
    {
        "title": "Streamlit Framework",
        "content": (
            "Streamlit is a Python framework for creating interactive "
            "data applications and user interfaces."
        ),
        "keywords": ["streamlit", "frontend", "dashboard"]
    },
    {
        "title": "SQLite Database",
        "content": (
            "SQLite is a lightweight relational database stored "
            "in a local database file."
        ),
        "keywords": ["sqlite", "database", "storage"]
    },
    {
        "title": "Artificial Intelligence",
        "content": (
            "Artificial Intelligence refers to computer systems "
            "performing tasks that normally require human intelligence."
        ),
        "keywords": ["artificial intelligence", "ai", "machine learning"]
    }
]


def web_search(query: str) -> str:
    """
    Search a small local knowledge collection.

    This does not access the live internet.
    """

    query_words = set(query.lower().split())

    results = []

    for item in LOCAL_KNOWLEDGE:

        searchable = (
            item["title"] + " "
            + item["content"] + " "
            + " ".join(item["keywords"])
        ).lower()

        score = sum(
            1 for word in query_words
            if len(word) > 2 and word in searchable
        )

        if score > 0:

            results.append({
                "title": item["title"],
                "snippet": item["content"],
                "local_match_score": score
            })

    results.sort(
        key=lambda item: item["local_match_score"],
        reverse=True
    )

    return json.dumps(
        results[:3],
        indent=2,
        ensure_ascii=False
    )


# ==================================================
# TOOL 4: GET DATETIME
# ==================================================

def get_datetime() -> str:

    return datetime.now().astimezone().strftime(
        "%A, %d %B %Y at %H:%M:%S %Z"
    )


# ==================================================
# TOOL 5: SAVE NOTE
# ==================================================

def save_note(
    title: str,
    content: str,
    session_id: str = "default"
) -> str:

    from backend.memory import save_session_note

    save_session_note(
        session_id=session_id,
        title=title,
        content=content
    )

    return f"Note '{title}' saved successfully."


def get_notes(session_id: str = "default") -> list[dict]:

    from backend.memory import get_session_notes

    return get_session_notes(session_id)


# ==================================================
# TOOL REGISTRY
# ==================================================

TOOL_FUNCTIONS = {
    "calculator": calculator,
    "python_repl": python_repl,
    "web_search": web_search,
    "get_datetime": get_datetime,
    "save_note": save_note
}
