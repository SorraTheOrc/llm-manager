"""Unit tests for the objective quality smoke set (proxy/benchmarks/quality_smoke.py).

The checkers are pure functions, so they are tested directly here; the runner
is exercised with a stubbed endpoint. No live model is required.
"""

import json

import pytest


def _import_quality_smoke():
    try:
        from proxy.benchmarks import quality_smoke

        return quality_smoke
    except ImportError:
        pass
    try:
        from benchmarks import quality_smoke

        return quality_smoke
    except ImportError:
        pass
    return None


@pytest.fixture(scope="module")
def qs():
    module = _import_quality_smoke()
    if module is None:
        pytest.skip("quality_smoke module not importable from current sys.path")
    return module


class TestCheckers:
    def test_number_accepts_exact_and_trailing_value(self, qs):
        check = qs.check_number(391)
        assert check("391")[0] is True
        assert check("The answer is 391.")[0] is True
        assert check("17 * 23 = 391")[0] is True

    def test_number_rejects_wrong_and_missing(self, qs):
        check = qs.check_number(391)
        assert check("392")[0] is False
        assert check("no digits here")[0] is False

    def test_json_object_from_raw_and_fenced(self, qs):
        check = qs.check_json_object({"language", "release_year"})
        assert check('{"language": "Python", "release_year": 2023}')[0] is True
        fenced = '```json\n{"language": "Python", "release_year": 2023}\n```'
        assert check(fenced)[0] is True

    def test_json_object_rejects_missing_key_and_prose(self, qs):
        check = qs.check_json_object({"language", "release_year"})
        assert check('{"language": "Python"}')[0] is False
        assert check("Python 3.12 was released in 2023")[0] is False

    def test_python_function_executes_and_checks_result(self, qs):
        check = qs.check_python_function("add", (2, 3), 5)
        ok, reason = check("```python\ndef add(a, b):\n    return a + b\n```")
        assert ok is True, reason

    def test_python_function_detects_wrong_result(self, qs):
        check = qs.check_python_function("add", (2, 3), 5)
        ok, reason = check("```python\ndef add(a, b):\n    return a * b\n```")
        assert ok is False
        assert "expected 5" in reason

    def test_python_function_rejects_missing_block(self, qs):
        check = qs.check_python_function("add", (2, 3), 5)
        assert check("I cannot write code.")[0] is False

    def test_python_function_rejects_disallowed_constructs(self, qs):
        check = qs.check_python_function("add", (2, 3), 5)
        ok, reason = check("```python\nimport os\ndef add(a, b):\n    return a + b\n```")
        assert ok is False
        assert "disallowed" in reason

    def test_exact_word(self, qs):
        check = qs.check_exact_word("PONG")
        assert check("PONG")[0] is True
        assert check("  pong.  ")[0] is True
        assert check("PONG PONG")[0] is False

    def test_no_reasoning(self, qs):
        assert qs.check_no_reasoning("OK", None)[0] is True
        assert qs.check_no_reasoning("OK", "thinking...")[0] is False

    def test_unified_diff(self, qs):
        diff = (
            "--- a/main.py\n"
            "+++ b/main.py\n"
            "@@ -1 +1 @@\n"
            "-print(\"goodbye\")\n"
            "+print(\"hello\")\n"
        )
        assert qs.check_unified_diff(diff)[0] is True
        assert qs.check_unified_diff("print('hello')")[0] is False


class TestRunner:
    def _fake_chat_factory(self, responses):
        by_prompt = {}

        def fake_chat(base_url, model, prompt, *, max_tokens, timeout):
            return by_prompt[prompt]

        for case, response in zip(
            [c for c in _import_quality_smoke().SMOKE_CASES], responses
        ):
            by_prompt[case.prompt] = response
        return fake_chat

    def _response(self, content="OK", reasoning=None):
        message = {"role": "assistant", "content": content}
        if reasoning is not None:
            message["reasoning_content"] = reasoning
        return {"choices": [{"message": message}], "usage": {}}

    def test_all_pass_reports_full_rate(self, qs, monkeypatch):
        contents = {
            "deterministic_arithmetic": "391",
            "list_length_arithmetic": "9",
            "json_output": '{"language": "Python", "release_year": 2023}',
            "python_function": "```python\ndef add(a, b):\n    return a + b\n```",
            "instruction_following": "PONG",
            "thinking_suppressed": "OK",
            "unified_diff": (
                "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-goodbye\n+hello\n"
            ),
        }

        def fake_chat(base_url, model, prompt, *, max_tokens, timeout):
            for case in qs.SMOKE_CASES:
                if case.prompt == prompt:
                    return self._response(contents[case.name])
            raise AssertionError(f"unexpected prompt {prompt!r}")

        monkeypatch.setattr(qs, "_chat", fake_chat)
        result = qs.run_smoke("http://unused", "Qwen")
        assert result["summary"] == {
            "total": len(qs.SMOKE_CASES),
            "passed": len(qs.SMOKE_CASES),
            "failed": 0,
            "pass_rate": 1.0,
        }
        assert all(r["passed"] for r in result["results"])
        assert result["config"]["thinking"] == "disabled"

    def test_failures_are_reported_not_raised(self, qs, monkeypatch):
        def fake_chat(base_url, model, prompt, *, max_tokens, timeout):
            # A wrong answer plus a leaked trace fails every check.
            return self._response("wrong", reasoning="thinking")

        monkeypatch.setattr(qs, "_chat", fake_chat)
        result = qs.run_smoke("http://unused", "Qwen")
        assert result["summary"]["passed"] == 0
        assert result["summary"]["failed"] == len(qs.SMOKE_CASES)
        assert all(r["reason"] for r in result["results"])

    def test_thinking_leak_is_a_failure(self, qs, monkeypatch):
        def fake_chat(base_url, model, prompt, *, max_tokens, timeout):
            # Only the thinking-suppressed case sees a reasoning trace.
            if "single word OK" in prompt:
                return self._response("OK", reasoning="let me think")
            return self._response("OK")

        monkeypatch.setattr(qs, "_chat", fake_chat)
        result = qs.run_smoke("http://unused", "Qwen")
        by_name = {r["name"]: r for r in result["results"]}
        assert by_name["thinking_suppressed"]["passed"] is False
        assert "reasoning_content present" in by_name["thinking_suppressed"]["reason"]

    def test_transport_error_is_a_failed_case(self, qs, monkeypatch):
        def fake_chat(base_url, model, prompt, *, max_tokens, timeout):
            raise ConnectionError("endpoint down")

        monkeypatch.setattr(qs, "_chat", fake_chat)
        result = qs.run_smoke("http://unused", "Qwen")
        assert result["summary"]["passed"] == 0
        assert "ConnectionError" in result["results"][0]["reason"]


class TestCli:
    def test_parse_args_defaults(self, qs):
        args = qs.parse_args([])
        assert args.base_url == qs.DEFAULT_BASE_URL
        assert args.model == qs.DEFAULT_MODEL
        assert args.output is None

    def test_main_writes_json_and_exit_code(self, qs, monkeypatch, tmp_path, capsys):
        monkeypatch.setattr(
            qs,
            "run_smoke",
            lambda base_url, model, timeout: {
                "config": {},
                "results": [],
                "summary": {"total": 0, "passed": 0, "failed": 0, "pass_rate": 0.0},
            },
        )
        out = tmp_path / "smoke.json"
        assert qs.main(["--output", str(out)]) == 0
        assert json.loads(out.read_text())["summary"]["total"] == 0

        monkeypatch.setattr(
            qs,
            "run_smoke",
            lambda base_url, model, timeout: {
                "config": {},
                "results": [],
                "summary": {"total": 1, "passed": 0, "failed": 1, "pass_rate": 0.0},
            },
        )
        assert qs.main([]) == 1
