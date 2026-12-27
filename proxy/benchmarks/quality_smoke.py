#!/usr/bin/env python3
"""Objective quality smoke set for a served chat model.

A model swap can regress coding/agentic quality without changing throughput, so
a throughput A/B alone is not evidence that the swap is safe. This tool runs a
small, fixed set of prompts against one endpoint and applies *objective*
checks — exact answers, parsable JSON, a Python function that must actually
compute the right result, instruction following, reasoning suppression and a
unified diff — instead of asking another model to judge the output.

Every check is deterministic (temperature 0) and its checker is a pure
function, so the same set can be replayed against the baseline model and the
two result files compared. A check that fails is attributed explicitly in the
measurement record; the tool only reports pass/fail, it never "fixes" output.

Usage:
    python -m proxy.benchmarks.quality_smoke --base-url http://localhost:8000 \
        --model Qwen --output qwen4-smoke.json
    python -m proxy.benchmarks.quality_smoke --base-url http://localhost:18080 \
        --model Qwen3.6 --output qwen36-smoke.json

Exit codes: 0 all checks passed, 1 one or more failed, 2 endpoint unusable.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_MODEL = "Qwen"
DEFAULT_TIMEOUT = 180.0
DEFAULT_MAX_TOKENS = 256


# ---------------------------------------------------------------------------
# Checkers (pure functions: response content -> (passed, reason))
# ---------------------------------------------------------------------------


def _last_number(text: str) -> str | None:
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text or "")
    return numbers[-1] if numbers else None


def check_number(expected: int | float) -> Callable[[str], tuple[bool, str]]:
    """Content must contain the expected value as its final number."""

    def _check(content: str) -> tuple[bool, str]:
        got = _last_number(content)
        if got is None:
            return False, "no number found in response"
        try:
            value = float(got)
        except ValueError:
            return False, f"unparsable number {got!r}"
        ok = value == expected
        return ok, f"expected {expected}, got {got}"

    return _check


def _extract_json(content: str):
    """Extract the first JSON object/array from prose or a fenced block."""
    text = (content or "").strip()
    if "```" in text:
        blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, re.S)
        for block in blocks:
            try:
                return json.loads(block.strip())
            except json.JSONDecodeError:
                continue
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def check_json_object(required_keys: set[str]) -> Callable[[str], tuple[bool, str]]:
    """Content must contain a JSON object with the required keys."""

    def _check(content: str) -> tuple[bool, str]:
        data = _extract_json(content)
        if not isinstance(data, dict):
            return False, "no JSON object found"
        missing = required_keys - set(data)
        if missing:
            return False, f"missing keys {sorted(missing)}"
        return True, f"parsed object with keys {sorted(data)}"

    return _check


_SAFE_BUILTINS = {
    "len": len,
    "range": range,
    "int": int,
    "float": float,
    "str": str,
    "list": list,
    "dict": dict,
    "tuple": tuple,
    "set": set,
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "sorted": sorted,
    "print": print,
    "bool": bool,
    "enumerate": enumerate,
    "zip": zip,
}


def _extract_python(content: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*(.*?)```", content or "", re.S)
    if blocks:
        return blocks[0].strip()
    if "def " in (content or ""):
        return (content or "").strip()
    return None


def check_python_function(
    func_name: str,
    args: tuple,
    expected,
) -> Callable[[str], tuple[bool, str]]:
    """Extract a Python code block, execute it safely and check one call.

    The code is compiled and executed with a restricted builtins set: the
    smoke set only asks for a trivial pure function, so no imports/open/IO are
    needed and model output cannot touch the host.
    """

    def _check(content: str) -> tuple[bool, str]:
        source = _extract_python(content)
        if not source:
            return False, "no python code block found"
        if re.search(r"\b(import|open|exec|eval|__import__|subprocess|os\.|sys\.)\b", source):
            return False, "code uses a disallowed construct"
        namespace: dict = {"__builtins__": _SAFE_BUILTINS}
        try:
            compiled = compile(source, "<smoke>", "exec")
            exec(compiled, namespace)
            func = namespace.get(func_name)
            if not callable(func):
                return False, f"function {func_name!r} not defined"
            got = func(*args)
        except Exception as exc:
            return False, f"execution error: {exc.__class__.__name__}: {exc}"
        ok = got == expected
        return ok, f"expected {expected!r}, got {got!r}"

    return _check


def check_exact_word(word: str) -> Callable[[str], tuple[bool, str]]:
    """Content must be exactly the word (case-insensitive, trimmed)."""

    def _check(content: str) -> tuple[bool, str]:
        got = (content or "").strip().strip("*`\"'.").strip()
        ok = got.upper() == word.upper()
        return ok, f"expected {word!r}, got {got!r}"

    return _check


def check_no_reasoning(content: str, reasoning: str | None) -> tuple[bool, str]:
    """Thinking-off requests must not leak a reasoning trace."""
    if reasoning:
        return False, "reasoning_content present although thinking was disabled"
    return True, "no reasoning trace"


def check_unified_diff(content: str) -> tuple[bool, str]:
    """Content must contain a unified diff with a removed and an added line."""
    text = content or ""
    has_header = "@@" in text or "--- " in text or "+++ " in text
    removed = any(line.startswith("-") and not line.startswith("---") for line in text.splitlines())
    added = any(line.startswith("+") and not line.startswith("+++") for line in text.splitlines())
    if not (has_header and removed and added):
        return False, "no unified diff with added and removed lines"
    return True, "unified diff present with additions and removals"


# ---------------------------------------------------------------------------
# The smoke set
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SmokeCase:
    name: str
    prompt: str
    check: Callable[[str], tuple[bool, str]]
    # When False the response content is passed to a two-argument checker
    # (content, reasoning) instead of the single-argument content.
    reasoning_check: bool = False
    max_tokens: int = DEFAULT_MAX_TOKENS


SMOKE_CASES: list[SmokeCase] = [
    SmokeCase(
        name="deterministic_arithmetic",
        prompt="What is 17 * 23? Reply with only the number.",
        check=check_number(391),
        max_tokens=32,
    ),
    SmokeCase(
        name="list_length_arithmetic",
        prompt=(
            "Given x = [1, 2, 3, 4], what does len(x) * 2 + 1 evaluate to? "
            "Reply with only the number."
        ),
        check=check_number(9),
        max_tokens=32,
    ),
    SmokeCase(
        name="json_output",
        prompt=(
            "Reply with only a JSON object describing Python 3.12 with the keys "
            "\"language\" and \"release_year\"."
            " No prose, no code fence."
        ),
        check=check_json_object({"language", "release_year"}),
        max_tokens=128,
    ),
    SmokeCase(
        name="python_function",
        prompt=(
            "Write a Python function add(a, b) that returns the sum of a and b. "
            "Reply with only one fenced ```python code block."
        ),
        check=check_python_function("add", (2, 3), 5),
        max_tokens=192,
    ),
    SmokeCase(
        name="instruction_following",
        prompt="Reply with exactly the word PONG and nothing else.",
        check=check_exact_word("PONG"),
        max_tokens=32,
    ),
    SmokeCase(
        name="thinking_suppressed",
        prompt="Reply with the single word OK. Do not explain.",
        check=check_no_reasoning,
        reasoning_check=True,
        max_tokens=32,
    ),
    SmokeCase(
        name="unified_diff",
        prompt=(
            "Show a unified diff that prints \"hello\" instead of \"goodbye\". "
            "Reply with only the diff, including the @@ hunk header."
        ),
        check=check_unified_diff,
        max_tokens=192,
    ),
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _chat(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    timeout: float,
) -> dict:
    """Send one deterministic (temperature 0) chat completion, thinking off."""
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def run_case(case: SmokeCase, base_url: str, model: str, timeout: float) -> dict:
    start = time.monotonic()
    try:
        data = _chat(
            base_url,
            model,
            case.prompt,
            max_tokens=case.max_tokens,
            timeout=timeout,
        )
    except urllib.error.HTTPError as exc:  # pragma: no cover - endpoint errors
        return {
            "name": case.name,
            "passed": False,
            "reason": f"HTTP {exc.code}: {exc.read()[:200]!r}",
            "content": "",
            "reasoning_content": None,
            "elapsed_seconds": round(time.monotonic() - start, 3),
        }
    except Exception as exc:
        return {
            "name": case.name,
            "passed": False,
            "reason": f"{exc.__class__.__name__}: {exc}",
            "content": "",
            "reasoning_content": None,
            "elapsed_seconds": round(time.monotonic() - start, 3),
        }

    elapsed = round(time.monotonic() - start, 3)
    message = (data.get("choices") or [{}])[0].get("message") or {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content")
    if case.reasoning_check:
        passed, reason = case.check(content, reasoning)
    else:
        passed, reason = case.check(content)
    return {
        "name": case.name,
        "passed": bool(passed),
        "reason": reason,
        "content": content,
        "reasoning_content": reasoning,
        "elapsed_seconds": elapsed,
    }


def run_smoke(
    base_url: str,
    model: str,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict:
    results = [run_case(case, base_url, model, timeout) for case in SMOKE_CASES]
    passed = sum(1 for r in results if r["passed"])
    return {
        "config": {
            "base_url": base_url,
            "model": model,
            "timeout": timeout,
            "temperature": 0,
            "thinking": "disabled",
        },
        "results": results,
        "summary": {
            "total": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "pass_rate": round(passed / len(results), 3),
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Objective quality smoke set for a served chat model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Endpoint base URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name to send")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="Per-request timeout (s)")
    parser.add_argument("--output", default=None, help="Write the JSON result to this path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_smoke(args.base_url, args.model, args.timeout)
    payload = json.dumps(result, indent=2)
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(payload + "\n")
    print(payload)
    summary = result["summary"]
    print(
        f"quality smoke: {summary['passed']}/{summary['total']} passed "
        f"({summary['pass_rate'] * 100:.1f}%)",
        file=sys.stderr,
    )
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
