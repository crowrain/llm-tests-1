"""Execution-based coding scores and LaTeX-aware MATH-500 answer comparison."""

from __future__ import annotations

import ast
import math
import operator
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from fractions import Fraction
from pathlib import Path
from typing import Any


FENCED_CODE = re.compile(r"```(?:python|py)?[ \t]*\n?(.*?)```", re.I | re.S)


def extract_code(content: str) -> str:
    """Prefer the last Python fence; otherwise preserve imports, constants and classes."""
    blocks = FENCED_CODE.findall(content)
    if blocks:
        return blocks[-1].strip() + "\n"
    return content.strip() + "\n"


def _has_entry_point(source: str, entry_point: str) -> bool:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return False
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_point
        for node in ast.walk(tree)
    )


def humaneval_program(case: dict[str, Any], content: str) -> str:
    """Accept a complete definition or an official-style completion of the starter code."""
    candidate = extract_code(content)
    if _has_entry_point(candidate, case["entry_point"]):
        return candidate
    starter = case["starter_code"]
    for completion in (candidate, textwrap.indent(candidate, "    ")):
        program = starter + "\n" + completion
        try:
            compile(program, "<candidate>", "exec")
        except (SyntaxError, ValueError):
            continue
        return program
    # Preserve the invalid source for the child process, whose syntax error becomes the detail.
    return starter + "\n" + candidate


def coding_program(case: dict[str, Any], content: str) -> str:
    if case["category"] == "humaneval":
        solution = humaneval_program(case, content)
        return f"{solution}\n{case['test']}\ncheck({case['entry_point']})\n"
    candidate = extract_code(content)
    tests = [*case["test_list"], *case.get("challenge_test_list", [])]
    return f"{candidate}\n{case.get('test_setup_code', '')}\n" + "\n".join(tests) + "\n"


def execute_python(program: str, timeout: float) -> tuple[bool, str]:
    """Run one candidate out of process; this is resource isolation, not a security sandbox."""
    timeout = max(0.1, min(float(timeout), 60.0))
    with tempfile.TemporaryDirectory(prefix="llm-code-eval-") as tmp:
        root = Path(tmp)
        source = root / "candidate.py"
        source.write_text(program, encoding="utf-8")
        with (root / "stdout").open("wb") as stdout, (root / "stderr").open("wb") as stderr:
            try:
                completed = subprocess.run(
                    [sys.executable, "-I", str(source)],
                    cwd=tmp,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=timeout,
                    check=False,
                    start_new_session=os.name == "posix",
                )
            except subprocess.TimeoutExpired:
                return False, f"timeout after {timeout:g}s"
            except OSError as error:
                return False, f"runner error: {error}"
        if completed.returncode == 0:
            return True, "passed"
        details = (root / "stderr").read_bytes()[-2000:].decode("utf-8", errors="replace").strip()
        last_line = details.splitlines()[-1] if details else f"exit code {completed.returncode}"
        return False, last_line[:500]


def score_code(case: dict[str, Any], content: str) -> tuple[bool, str | None]:
    if not content.strip():
        return False, None
    return execute_python(coding_program(case, content), case.get("test_timeout_seconds", 5))


# --- MATH-500 extraction and comparison ---------------------------------------


def extract_boxed(content: str) -> str | None:
    """Extract the last balanced \boxed{...}, allowing nested fractions and matrices."""
    starts = [match.start() for match in re.finditer(r"\\(?:boxed|fbox)\s*\{", content)]
    for start in reversed(starts):
        opening = content.find("{", start)
        depth = 0
        for index in range(opening, len(content)):
            if content[index] == "{" and (index == 0 or content[index - 1] != "\\"):
                depth += 1
            elif content[index] == "}" and (index == 0 or content[index - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    return content[opening + 1 : index].strip()
    return None


def normalize_math(value: str) -> str:
    """Conservative canonical form for formatting-only LaTeX differences."""
    value = value.strip()
    replacements = {
        "\\left": "",
        "\\right": "",
        "\\displaystyle": "",
        "\\limits": "",
        "\\!": "",
        "\\,": "",
        "\\;": "",
        "\\:": "",
        "\\ ": "",
        "~": "",
        "$": "",
        "\\dfrac": "\\frac",
        "\\tfrac": "\\frac",
        "\\cdot": "*",
        "\\times": "*",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    value = re.sub(r"\\text(?:rm|bf|it)?\s*\{([^{}]*)\}", r"\1", value)
    value = re.sub(r"\\(?:mathrm|mathbf|mathit|operatorname)\s*\{([^{}]*)\}", r"\1", value)
    value = re.sub(r"\s+", "", value)
    return value.strip(".")


def _matching_group(text: str, start: int, opening: str = "{", closing: str = "}") -> int:
    depth = 0
    for index in range(start, len(text)):
        if text[index] == opening:
            depth += 1
        elif text[index] == closing:
            depth -= 1
            if depth == 0:
                return index
    raise ValueError("unclosed group")


def _replace_fractions(text: str) -> str:
    pattern = re.compile(r"\\[dt]?frac\s*")
    while True:
        match = pattern.search(text)
        if not match:
            return text
        first = match.end()
        if first >= len(text) or text[first] != "{":
            # Support the common shorthand \frac12 as well as \frac{1}{2}.
            if first + 1 >= len(text):
                return text
            numerator = text[first]
            second = first + 1
            denominator = text[second]
            end = second + 1
        else:
            first_end = _matching_group(text, first)
            numerator = text[first + 1 : first_end]
            second = first_end + 1
            if second >= len(text) or text[second] != "{":
                return text
            second_end = _matching_group(text, second)
            denominator = text[second + 1 : second_end]
            end = second_end + 1
        replacement = f"(({numerator})/({denominator}))"
        text = text[: match.start()] + replacement + text[end:]


def _replace_roots(text: str) -> str:
    while True:
        match = re.search(r"\\sqrt\s*", text)
        if not match:
            return text
        start = match.end()
        degree = None
        if start < len(text) and text[start] == "[":
            degree_end = _matching_group(text, start, "[", "]")
            degree = text[start + 1 : degree_end]
            start = degree_end + 1
        if start >= len(text) or text[start] != "{":
            return text
        end = _matching_group(text, start)
        radicand = text[start + 1 : end]
        replacement = f"(({radicand})**(1/({degree})))" if degree else f"sqrt({radicand})"
        text = text[: match.start()] + replacement + text[end + 1 :]


def latex_to_python(value: str) -> str:
    value = normalize_math(value)
    value = _replace_fractions(value)
    value = _replace_roots(value)
    value = value.replace("\\pi", "pi").replace("\\infty", "inf")
    value = value.replace("^", "**")
    value = value.replace("{", "(").replace("}", ")")
    value = re.sub(r"(?<=\d)\s*\\%", "/100", value)
    value = re.sub(r"(?<=\d)(?=pi\b|sqrt\()", "*", value)
    return value


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in {"pi", "e", "inf"}:
        return {"pi": math.pi, "e": math.e, "inf": math.inf}[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sqrt"
        and len(node.args) == 1
    ):
        return math.sqrt(_eval_node(node.args[0]))
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_eval_node(item) for item in node.elts)
    raise ValueError("unsupported expression")


def numeric_math_value(value: str) -> Any:
    """Evaluate only a small arithmetic AST; unknown symbolic answers stay string-compared."""
    if len(value) > 2000:
        raise ValueError("expression too long")
    if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
        value = value.replace(",", "")
    expression = latex_to_python(value)
    identifiers = expression.replace("sqrt", "").replace("inf", "").replace("pi", "").replace("e", "")
    if re.search(r"[A-Za-z\\]", identifiers):
        raise ValueError("not arithmetic")
    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree)


def _numbers_equal(left: Any, right: Any) -> bool:
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(_numbers_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (int, float, Fraction)) and isinstance(right, (int, float, Fraction)):
        if math.isnan(float(left)) or math.isnan(float(right)):
            return False
        if math.isinf(float(left)) or math.isinf(float(right)):
            return float(left) == float(right)
        if not isinstance(left, float) and not isinstance(right, float):
            return Fraction(left) == Fraction(right)
        return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9)
    return False


def math_answers_equal(actual: str, expected: str) -> bool:
    if normalize_math(actual) == normalize_math(expected):
        return True
    try:
        return _numbers_equal(numeric_math_value(actual), numeric_math_value(expected))
    except (ArithmeticError, SyntaxError, TypeError, ValueError, OverflowError):
        return False


def score_math(case: dict[str, Any], content: str) -> tuple[bool, str | None]:
    actual = extract_boxed(content)
    if actual is None:
        return False, None
    return math_answers_equal(actual, str(case["expected"])), actual
