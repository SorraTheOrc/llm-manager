#!/usr/bin/env python3
"""Tests for scripts/slot_steal_verdict.py (LP-0MXBDSR3L003TNUT).

The evaluator turns the pre-registered steal rule
(``.pi/skills/proxy-usage-analysis/REFERENCE.md``, section "Pre-registered steal
threshold") into one command: it reads the two counters for exactly one 24 h
window, computes the reuse share and the steals-per-100-local-turns figure,
evaluates both committed conditions and prints a one-line verdict.

Observable contract asserted here (a stub Prometheus, no live endpoint):

* the reuse share is ``reused / total`` — i.e. ``reused / (reused + cold)`` —
  computed from ``increase()`` over the window, so the historical
  ``rate()`` + ``clamp_min(..., 1)`` regression (which reported 0.0342 for a
  window whose counters say 0.932) cannot return;
* ``clamp_min(..., 1)`` is still the denominator guard in the pinned
  expressions, but a zero-count window is reported ``n/a``, never ``0``;
* condition (a) is met at exactly 5.0 and unmet at 4.99; condition (b) is met
  at exactly 50.0 % and unmet at 50.1 %;
* an empty/absent series window is ``n/a`` + ``not demonstrated`` (never ``0``,
  never ``met``);
* the tool is read-only: every Prometheus request is a ``GET``;
* the four pre-registered constants equal the values written in REFERENCE.md,
  and the documented queries are ``increase``-based, so a loosening edit to
  code *or* doc fails the suite.
"""

from __future__ import annotations

import http.server
import importlib.util
import json
import re
import socket
import subprocess
import threading
import urllib.parse
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "slot_steal_verdict.py"
REFERENCE = REPO_ROOT / ".pi" / "skills" / "proxy-usage-analysis" / "REFERENCE.md"

DEFAULT_WINDOW = ("2026-12-09 00:00", "2026-12-10 00:00")

#: Two sessions, 10 % aggregate reuse for prompts > 20,000 tokens: the
#: size-filtered leg of condition (b) is met (and needs two sessions).
TWO_SESSIONS_LOW_REUSE = """\
2026-11-06 14:16:00,000 - INFO - dispatch_first_byte_ms=3000.0 cache_state=warm cached_ratio=0.100 cache_ratio_basis=measured queue_wait_ms=1.0 session=A model=Qwen priority=low estimated_tokens=30000 turn=aaaaaaaa
2026-11-06 14:17:00,000 - INFO - dispatch_first_byte_ms=3100.0 cache_state=warm cached_ratio=0.100 cache_ratio_basis=measured queue_wait_ms=1.0 session=B model=Qwen priority=low estimated_tokens=40000 turn=bbbbbbbb
"""


def _load_module():
    spec = importlib.util.spec_from_file_location("slot_steal_verdict", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verdict_mod = _load_module()


class _PrometheusStub:
    """Tiny ``/api/v1/query`` stub with per-counter vectors and a reason split."""

    def __init__(
        self,
        *,
        reused=None,
        cold=None,
        total=None,
        steals=None,
        split=None,
        empty=False,
    ):
        self.reused = reused
        self.cold = cold
        self.total = total
        self.steals = steals
        self.split = split or {}
        self.empty = empty
        self.requests: list[tuple[str, str]] = []

        stub = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                query = urllib.parse.parse_qs(parsed.query).get("query", [""])[0]
                stub.requests.append(("GET", query))
                body = json.dumps(
                    {
                        "status": "success",
                        "data": {
                            "resultType": "vector",
                            "result": stub.resolve(query),
                        },
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):  # pragma: no cover - the tool must never POST
                stub.requests.append(("POST", self.path))
                self.send_error(405)

            def log_message(self, *args):
                return

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @staticmethod
    def _rows(value):
        if value is None:
            return []
        return [{"metric": {}, "value": [0, str(value)]}]

    def resolve(self, query: str):
        if self.empty:
            return []
        if "by (reason)" in query:
            return [
                {"metric": {"reason": reason}, "value": [0, str(value)]}
                for reason, value in self.split.items()
            ]
        if 'outcome="reused"' in query:
            return self._rows(self.reused)
        if 'outcome="cold"' in query:
            return self._rows(self.cold)
        if "llama_prefix_cache_reuse_total" in query:
            return self._rows(self.total)
        if "llama_slot_steal_total" in query:
            return self._rows(self.steals)
        return []

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        return False

    @property
    def url(self):
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def methods(self):
        return {method for method, _query in self.requests}


def _run(*extra, window=DEFAULT_WINDOW):
    return subprocess.run(
        [
            "python3",
            str(SCRIPT),
            "--start",
            window[0],
            "--end",
            window[1],
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )


# ===================================================================
# Reuse share: the committed definition, not the rate/clamp regression
# ===================================================================


def test_reuse_share_is_reused_over_total_and_outcome_sum():
    with _PrometheusStub(
        reused=2956,
        cold=176,
        total=3132,
        steals=12,
        split={"steal": 10, "lease_expiry": 2},
    ) as stub:
        proc = _run("--prometheus-url", stub.url, "--no-size-filtered", "--json")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)

    assert data["reuse_share"] == pytest.approx(2956 / 3132)
    # The AC: the share is reused / (reused + cold) — 0.932 on this window,
    # not the 0.0342 the rate + clamp_min(..., 1) form produced.
    assert data["reuse_share"] == pytest.approx(2956 / (2956 + 176))
    assert data["reuse_share_pct"] == pytest.approx(94.38, abs=0.01)
    assert data["reuse"]["reused"] == 2956
    assert data["reuse"]["cold"] == 176
    assert data["reuse"]["total"] == 3132
    assert data["reuse"]["outcome_sum_matches_total"] is True

    assert data["steals_per_100_local_turns"] == pytest.approx(100 * 12 / 3132)
    assert data["steals"]["total"] == 12
    assert data["steals"]["local_turns"] == 3132
    assert data["per_reason_steal_split"] == {"steal": 10.0, "lease_expiry": 2.0}

    assert data["window"]["start"] == "2026-12-09 00:00:00"
    assert data["window"]["end"] == "2026-12-10 00:00:00"
    assert data["window"]["hours"] == 24
    assert data["window"]["range"] == "[24h]"


def test_queries_are_increase_based_and_carry_the_clamp_guard():
    with _PrometheusStub(
        reused=2, cold=1, total=3, steals=0, split={"steal": 0}
    ) as stub:
        proc = _run("--prometheus-url", stub.url, "--no-size-filtered", "--json")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)

    reuse_queries = [q for _m, q in stub.requests if "llama_prefix_cache_reuse_total" in q]
    assert reuse_queries
    for query in reuse_queries:
        assert "increase(" in query, query
        assert "[24h]" in query, query
        # The regression: a per-second rate clamped to a minimum of 1.
        assert not re.search(r"\brate\(", query), query
    for query in (q for _m, q in stub.requests if "llama_slot_steal_total" in q):
        assert "increase(" in query, query
        assert not re.search(r"\brate\(", query), query

    # The pinned expressions recorded in the payload keep the denominator guard.
    assert "clamp_min(" in data["reuse"]["pinned_expression"]
    assert "clamp_min(" in data["steals"]["pinned_expression"]
    assert "rate(" not in data["reuse"]["pinned_expression"]
    assert "rate(" not in data["steals"]["pinned_expression"]


def test_tool_is_read_only():
    with _PrometheusStub(reused=1, cold=1, total=2, steals=0, split={}) as stub:
        proc = _run("--prometheus-url", stub.url, "--no-size-filtered", "--json")
    assert proc.returncode == 0, proc.stderr
    assert stub.methods == {"GET"}
    source = SCRIPT.read_text(encoding="utf-8")
    assert "POST" not in source
    assert "subprocess" not in source


# ===================================================================
# Missing / zero denominators
# ===================================================================


def test_empty_series_yields_na_and_not_demonstrated():
    with _PrometheusStub(empty=True) as stub:
        proc = _run("--prometheus-url", stub.url, "--no-size-filtered", "--json")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)

    assert data["reuse_share"] is None
    assert data["reuse_share_pct"] is None
    assert data["steals_per_100_local_turns"] is None
    assert data["per_reason_steal_split"] == {}
    for condition_id in ("a", "b"):
        condition = data["conditions"][condition_id]
        assert condition["status"] == "n/a"
        assert condition["observed"] is None
        assert condition["met"] is False
    assert "not demonstrated" in data["verdict"]["status"]
    assert data["verdict"]["status"] != "demonstrated"
    assert "\n" not in data["verdict"]["one_line"]


def test_zero_denominator_window_is_na_and_does_not_raise():
    with _PrometheusStub(reused=0, cold=0, total=0, steals=0, split={"steal": 0}) as stub:
        proc = _run("--prometheus-url", stub.url, "--no-size-filtered", "--json")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    # A zero-turn window is no evidence at all: never a fabricated 0 % share.
    assert data["reuse_share"] is None
    assert data["steals_per_100_local_turns"] is None
    assert data["conditions"]["a"]["status"] == "n/a"


def test_unreachable_prometheus_reports_na_and_exits_nonzero():
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    proc = subprocess.run(
        [
            "python3",
            str(SCRIPT),
            "--start",
            DEFAULT_WINDOW[0],
            "--end",
            DEFAULT_WINDOW[1],
            "--prometheus-url",
            f"http://127.0.0.1:{port}",
            "--prometheus-timeout",
            "1",
            "--no-size-filtered",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 1
    data = json.loads(proc.stdout)
    assert data["prometheus"]["reachable"] is False
    assert data["reuse_share"] is None
    assert "not demonstrated" in data["verdict"]["status"]


# ===================================================================
# Condition boundaries (pure functions)
# ===================================================================


def test_condition_a_is_met_at_exactly_five():
    assert verdict_mod.evaluate_condition_a(5.0)["status"] == "met"
    assert verdict_mod.evaluate_condition_a(5.0)["met"] is True
    assert verdict_mod.evaluate_condition_a(4.99)["status"] == "not met"
    assert verdict_mod.evaluate_condition_a(4.99)["met"] is False
    assert verdict_mod.evaluate_condition_a(None)["status"] == "n/a"
    assert verdict_mod.evaluate_condition_a(None)["met"] is False


def test_condition_b_is_met_at_exactly_fifty_percent():
    assert verdict_mod.evaluate_condition_b(50.0, 2)["status"] == "met"
    assert verdict_mod.evaluate_condition_b(50.0, 2)["met"] is True
    assert verdict_mod.evaluate_condition_b(50.1, 2)["status"] == "not met"
    assert verdict_mod.evaluate_condition_b(50.1, 2)["met"] is False
    assert verdict_mod.evaluate_condition_b(None, None)["status"] == "n/a"
    # A single session cannot demonstrate a steal, however low the reuse.
    single = verdict_mod.evaluate_condition_b(10.0, 1)
    assert single["status"] == "not met"
    assert single["met"] is False


def test_verdict_is_demonstrated_when_either_condition_holds():
    conditions = {
        "a": verdict_mod.evaluate_condition_a(6.2),
        "b": verdict_mod.evaluate_condition_b(80.0, 2),
    }
    assert verdict_mod.compute_verdict(conditions)["status"] == "demonstrated"
    conditions = {
        "a": verdict_mod.evaluate_condition_a(0.4),
        "b": verdict_mod.evaluate_condition_b(80.0, 2),
    }
    assert verdict_mod.compute_verdict(conditions)["status"] == "not demonstrated"


# ===================================================================
# Condition (b) is the size-filtered figure, not the counter share
# ===================================================================


def test_condition_b_uses_the_size_filtered_log_figure(tmp_path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "proxy.log").write_text(TWO_SESSIONS_LOW_REUSE, encoding="utf-8")

    with _PrometheusStub(reused=2, cold=0, total=2, steals=0, split={"steal": 0}) as stub:
        proc = _run(
            "--prometheus-url",
            stub.url,
            "--log-dir",
            str(log_dir),
            "--json",
            window=("2026-11-05 15:00", "2026-11-06 15:00"),
        )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)

    assert data["size_filtered"]["available"] is True
    assert data["size_filtered"]["sessions_in_cohort"] == 2
    assert data["size_filtered"]["reuse_pct"] == pytest.approx(10.0)
    # Whole-window counter share is 100 %, so the two figures cannot be
    # conflated: (b) is met on the size-filtered figure, (a) is not met.
    assert data["reuse_share"] == pytest.approx(1.0)
    assert data["conditions"]["b"]["status"] == "met"
    assert data["conditions"]["a"]["status"] == "not met"
    assert data["verdict"]["status"] == "demonstrated"


def test_condition_b_is_na_without_the_size_filtered_figure():
    with _PrometheusStub(reused=1, cold=1, total=2, steals=0, split={}) as stub:
        proc = _run("--prometheus-url", stub.url, "--no-size-filtered", "--json")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["conditions"]["b"]["status"] == "n/a"
    assert data["conditions"]["b"]["met"] is False
    assert "size-filtered" in data["conditions"]["b"]["detail"]


# ===================================================================
# Window and CLI contract
# ===================================================================


def test_window_must_span_the_pre_registered_24h():
    proc = _run(
        "--no-size-filtered",
        "--json",
        window=("2026-12-09 00:00", "2026-12-09 01:00"),
    )
    assert proc.returncode == 2
    assert "24 h" in proc.stderr


def test_window_end_derives_a_24h_window():
    with _PrometheusStub(reused=1, cold=0, total=1, steals=0, split={}) as stub:
        proc = subprocess.run(
            [
                "python3",
                str(SCRIPT),
                "--window-end",
                "2026-12-10 00:00",
                "--prometheus-url",
                stub.url,
                "--no-size-filtered",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["window"]["start"] == "2026-12-09 00:00:00"
    assert data["window"]["end"] == "2026-12-10 00:00:00"


def test_human_output_prints_a_single_verdict_line():
    with _PrometheusStub(reused=1, cold=1, total=2, steals=0, split={}) as stub:
        proc = _run("--prometheus-url", stub.url, "--no-size-filtered")
    assert proc.returncode == 0, proc.stderr
    verdict_lines = [line for line in proc.stdout.splitlines() if line.startswith("verdict")]
    assert len(verdict_lines) == 1
    assert "NOT demonstrated" in verdict_lines[0]


# ===================================================================
# Rule immutability: code and doc must agree, and neither may be loosened
# ===================================================================


def _reference_section() -> str:
    text = REFERENCE.read_text(encoding="utf-8")
    start = text.index("### Pre-registered steal threshold")
    end = text.find("\n## ", start)
    return text[start:] if end == -1 else text[start:end]


def test_pre_registered_constants_match_reference_md():
    section = _reference_section()

    steal = re.search(r"≥\s*([0-9]+(?:\.[0-9]+)?)`\s*steal events per 100 local turns", section)
    reuse = re.search(r"≤\s*([0-9]+(?:\.[0-9]+)?)\s*%\s*`?\s*for prompts", section)
    tokens = re.search(r">\s*([0-9,]+)`\s*tokens", section)
    window = re.search(r"\(Prometheus,\s*([0-9]+)\s*h window\)", section)
    for match, label in (
        (steal, "steal threshold"),
        (reuse, "reuse threshold"),
        (tokens, "prompt-size boundary"),
        (window, "window length"),
    ):
        assert match is not None, f"REFERENCE.md no longer states the {label} as pinned"

    assert verdict_mod.STEAL_PER_100_TURNS_THRESHOLD == float(steal.group(1))
    assert verdict_mod.LARGE_PROMPT_REUSE_THRESHOLD_PCT == float(reuse.group(1))
    assert verdict_mod.LARGE_PROMPT_MIN_TOKENS == int(tokens.group(1).replace(",", ""))
    assert verdict_mod.WINDOW_HOURS == int(window.group(1))


def test_reference_queries_are_increase_based_and_point_at_the_tool():
    section = _reference_section()
    assert "increase(llama_prefix_cache_reuse_total" in section
    assert "increase(llama_slot_steal_total" in section
    # The defect this item fixes: a per-second rate clamped to a minimum of 1.
    assert not re.search(r"\brate\(", section)
    assert "clamp_min(sum(increase(llama_prefix_cache_reuse_total[24h])), 1)" in section
    assert "scripts/slot_steal_verdict.py" in section
