#!/usr/bin/env python3
"""Tests for scripts/size_filtered_prefix_reuse.py (LP-0MXBDSSHG001GI86).

The script makes pre-registered condition (b) reproducible: the measured
aggregate prefix reuse for prompts **> 20,000 tokens**, its sample count, the
per-session breakdown that certifies "sustained across at least two sessions
sharing a pool of one", and a cross-check against the whole-window
``llama_prefix_cache_reuse_total`` share.

Observable contract asserted here (fixture log lines, no production logs):

* the prompt-size cut is **strictly greater** than the boundary by default, so
  a dispatch estimated at exactly 20,000 tokens is excluded — and the documented
  inclusivity is what the code does;
* only a **measured** cache ratio counts as evidence: a dispatch with no
  ``cached_ratio=`` (or a predicted one) is excluded from the denominator, never
  counted as a cold (0 %) sample;
* a cohort drawn from one session can never report ``demonstrated``;
* an empty cohort reports ``null`` / ``n/a``, never ``0 %``;
* the Prometheus cross-check is reported with its query, or explicitly
  unavailable with a reason — never guessed.
"""

import http.server
import json
import os
import subprocess
import threading
from urllib.parse import parse_qs, urlparse

SCRIPT = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "scripts", "size_filtered_prefix_reuse.py")
)

# Local dispatch lines (``dispatch_first_byte_ms=`` grammar, 2026-12-10 window):
#   A: one dispatch just above the boundary, one exactly at it, one below
#   B: two large dispatches, one cold; one whose cached_ratio is a prediction
#      while the measured window ratio says 0.900 -> the measured one counts
#   C: large but no ratio at all      -> unmeasured, not a cold sample
#   D: measured ratio but no          -> size unknown
#      ``estimated_tokens=``
#   E: large with ``cache_ratio_basis=predicted`` -> a prediction is not evidence
#   F: large, measured, ``session=unknown`` -> cannot certify a session
SYNTH = """\
2026-11-06 14:16:00,000 - INFO - dispatch_first_byte_ms=3000.0 dispatch_to_first_byte_ms=2999.0 cache_state=warm cached_ratio=1.000 cache_ratio_basis=measured queue_wait_ms=1.0 session=A model=Qwen priority=low estimated_tokens=20001 turn=aaaaaaaa
2026-11-06 14:17:00,000 - INFO - dispatch_first_byte_ms=3100.0 dispatch_to_first_byte_ms=3099.0 cache_state=warm cached_ratio=0.900 cache_ratio_basis=measured queue_wait_ms=1.0 session=A model=Qwen priority=low estimated_tokens=20000 turn=bbbbbbbb
2026-11-06 14:18:00,000 - INFO - dispatch_first_byte_ms=3200.0 dispatch_to_first_byte_ms=3199.0 cache_state=cold cached_ratio=0.000 cache_ratio_basis=measured queue_wait_ms=1.0 session=A model=Qwen priority=low estimated_tokens=19999 turn=cccccccc
2026-11-06 14:19:00,000 - INFO - dispatch_first_byte_ms=3300.0 dispatch_to_first_byte_ms=3299.0 cache_state=warm cached_ratio=0.500 cache_ratio_basis=measured queue_wait_ms=1.0 session=B model=Qwen priority=low estimated_tokens=50000 turn=dddddddd
2026-11-06 14:20:00,000 - INFO - dispatch_first_byte_ms=3400.0 dispatch_to_first_byte_ms=3399.0 cache_state=cold cached_ratio=0.000 cache_ratio_basis=measured queue_wait_ms=1.0 session=B model=Qwen priority=low estimated_tokens=30000 turn=eeeeeeee
2026-11-06 14:21:00,000 - INFO - dispatch_first_byte_ms=3500.0 dispatch_to_first_byte_ms=3499.0 cache_state=cold queue_wait_ms=1.0 session=C model=Qwen priority=low estimated_tokens=25000 turn=ffffffff
2026-11-06 14:22:00,000 - INFO - dispatch_first_byte_ms=3600.0 dispatch_to_first_byte_ms=3599.0 cache_state=warm cached_ratio=0.800 cache_ratio_basis=measured queue_wait_ms=1.0 session=D model=Qwen priority=low turn=11111111
2026-11-06 14:23:00,000 - INFO - dispatch_first_byte_ms=3700.0 dispatch_to_first_byte_ms=3699.0 cache_state=warm cached_ratio=0.100 window_cached_ratio=0.9000 window_ratio_basis=measured cache_ratio_basis=predicted queue_wait_ms=1.0 session=B model=Qwen priority=low estimated_tokens=21000 turn=22222222
2026-11-06 14:24:00,000 - INFO - dispatch_first_byte_ms=3750.0 dispatch_to_first_byte_ms=3749.0 cache_state=warm cached_ratio=0.000 cache_ratio_basis=predicted queue_wait_ms=1.0 session=A model=Qwen priority=low estimated_tokens=30000 turn=44444444
2026-11-06 14:25:00,000 - INFO - dispatch_first_byte_ms=3800.0 dispatch_to_first_byte_ms=3799.0 cache_state=warm cached_ratio=0.100 cache_ratio_basis=measured queue_wait_ms=1.0 session=unknown model=Qwen priority=low estimated_tokens=40000 turn=33333333
2026-11-06 14:26:00,000 - INFO - Stream finished: reason=tool_calls tokens=20001/40/20041 session=A provider=local model=Qwen request=[{'type': 'text', 'text': 'dispatch_first_byte_ms=1.0 session=Z estimated_tokens=99999 cache_ratio_basis=measured cached_ratio=0.000'}]
"""

# Two sessions, low reuse: condition (b) is met.
TWO_SESSIONS_LOW = """\
2026-11-06 14:16:00,000 - INFO - dispatch_first_byte_ms=3000.0 cache_state=warm cached_ratio=0.100 cache_ratio_basis=measured queue_wait_ms=1.0 session=A model=Qwen priority=low estimated_tokens=30000 turn=aaaaaaaa
2026-11-06 14:17:00,000 - INFO - dispatch_first_byte_ms=3100.0 cache_state=warm cached_ratio=0.100 cache_ratio_basis=measured queue_wait_ms=1.0 session=B model=Qwen priority=low estimated_tokens=40000 turn=bbbbbbbb
"""

# One session, low reuse: the aggregate is under the threshold but a single
# session cannot demonstrate a steal.
ONE_SESSION_LOW = """\
2026-11-06 14:16:00,000 - INFO - dispatch_first_byte_ms=3000.0 cache_state=warm cached_ratio=0.100 cache_ratio_basis=measured queue_wait_ms=1.0 session=A model=Qwen priority=low estimated_tokens=30000 turn=aaaaaaaa
2026-11-06 14:17:00,000 - INFO - dispatch_first_byte_ms=3100.0 cache_state=warm cached_ratio=0.050 cache_ratio_basis=measured queue_wait_ms=1.0 session=A model=Qwen priority=low estimated_tokens=40000 turn=bbbbbbbb
"""

# Every dispatch is below the size boundary: the cohort is empty.
EMPTY_COHORT = """\
2026-11-06 14:16:00,000 - INFO - dispatch_first_byte_ms=3000.0 cache_state=warm cached_ratio=1.000 cache_ratio_basis=measured queue_wait_ms=1.0 session=A model=Qwen priority=low estimated_tokens=5000 turn=aaaaaaaa
"""


def _write_logs(tmp_path, text=SYNTH):
    log_dir = tmp_path / "logs"
    log_dir.mkdir(exist_ok=True)
    (log_dir / "proxy.log").write_text(text, encoding="utf-8")
    return log_dir


def _run(log_dir, *extra):
    return subprocess.run(
        [
            "python3",
            SCRIPT,
            "--log-dir",
            str(log_dir),
            "--since",
            "2026-11-06 14:00",
            "--until",
            "2026-11-06 15:00",
            "--json",
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )


def _result(log_dir, *extra):
    proc = _run(log_dir, *extra)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


class _PrometheusStub:
    """Tiny Prometheus ``/api/v1/query`` stub returning a fixed reused share."""

    def __init__(self, share):
        self.share = share
        self.queries = []
        stub = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urlparse(self.path)
                stub.queries.append(parse_qs(parsed.query).get("query", [""])[0])
                body = json.dumps(
                    {
                        "status": "success",
                        "data": {"resultType": "vector", "result": [{"value": [0, str(stub.share)]}]},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):  # silence the request log
                return

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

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


# ===================================================================
# Boundary and denominator
# ===================================================================


def test_boundary_is_strictly_greater_than_20000(tmp_path):
    data = _result(_write_logs(tmp_path))
    # 20001, 50000, 30000, 21000 and the unattributed 40000 qualify; the 20000
    # and 19999 dispatches do not.
    assert data["filter"]["min_prompt_tokens"] == 20000
    assert data["filter"]["comparison"] == ">"
    assert data["filter"]["inclusive"] is False
    assert data["cohort"]["samples"] == 5
    # exactly 20000 and 19999 are excluded by the size cut, not by anything else
    assert data["excluded"]["below_or_at_boundary"] == 2


def test_inclusive_flag_includes_the_boundary(tmp_path):
    data = _result(_write_logs(tmp_path), "--inclusive")
    assert data["filter"]["comparison"] == ">="
    assert data["filter"]["inclusive"] is True
    assert data["cohort"]["samples"] == 6
    assert data["excluded"]["below_or_at_boundary"] == 1


def test_unmeasured_ratios_are_excluded_not_cold(tmp_path):
    data = _result(_write_logs(tmp_path))
    rows = data["excluded"]
    # C has no ratio at all (unrecorded) and E's ratio is a prediction: neither
    # may enter the denominator as a cold 0 % sample.
    assert rows["unmeasured"] == 2
    assert rows["unmeasured_reasons"] == {"predicted": 1, "unrecorded": 1}
    assert data["cohort"]["cold_samples"] == 1  # the 30 000-token measured 0.0 line
    assert rows["unknown_prompt_size"] == 1


def test_aggregate_and_stream_definitions(tmp_path):
    data = _result(_write_logs(tmp_path))
    # sum(cached)/sum(prompt) over 20001, 50000, 30000, 21000, 40000 tokens,
    # with the measured 0.900 (not the predicted 0.100) for the 21 000 dispatch
    prompt = 20001 + 50000 + 30000 + 21000 + 40000
    cached = 20001 * 1.0 + 50000 * 0.5 + 0.0 + 21000 * 0.9 + 40000 * 0.1
    cohort = data["cohort"]
    assert cohort["prompt_tokens"] == prompt
    assert cohort["cached_tokens"] == round(cached, 1)
    assert cohort["aggregate_reuse_share"] == round(cached / prompt, 4)
    # share of dispatches with cached_ratio > 0 (counter-comparable definition)
    assert cohort["reused_samples"] == 4
    assert cohort["cold_samples"] == 1
    assert cohort["stream_reuse_share"] == 0.8
    assert data["definition"]["recorded_for_condition_b"] == "aggregate_reuse_share"
    assert "measured" in data["definition"]["measured_ratio"]


def test_per_session_breakdown_and_session_count(tmp_path):
    data = _result(_write_logs(tmp_path))
    sessions = {row["session"]: row for row in data["sessions"]}
    assert set(sessions) >= {"A", "B"}
    assert sessions["B"]["samples"] == 3
    # B's 21 000-token dispatch contributes its measured window ratio (0.900)
    assert sessions["B"]["cached_tokens"] == round(25000.0 + 0.0 + 18900.0, 1)
    # a session=unknown dispatch is in the aggregate but cannot certify a session
    assert data["cohort"]["sessions_in_cohort"] == 2
    assert data["cohort"]["unknown_session_samples"] == 1
    assert "unknown" not in sessions


# ===================================================================
# Condition (b) verdict
# ===================================================================


def test_two_sessions_with_low_reuse_demonstrates(tmp_path):
    data = _result(_write_logs(tmp_path, TWO_SESSIONS_LOW))
    assert data["condition_b"]["status"] == "demonstrated"
    assert data["condition_b"]["sustained_across_sessions"] is True


def test_single_session_cannot_demonstrate(tmp_path):
    data = _result(_write_logs(tmp_path, ONE_SESSION_LOW))
    assert data["cohort"]["sessions_in_cohort"] == 1
    assert data["condition_b"]["aggregate_reuse_pct"] < 50.0
    assert data["condition_b"]["status"] != "demonstrated"
    assert data["condition_b"]["status"] == "not_met"
    assert "two sessions" in data["condition_b"]["reason"].lower()


def test_empty_cohort_is_na_not_zero(tmp_path):
    data = _result(_write_logs(tmp_path, EMPTY_COHORT))
    assert data["cohort"]["samples"] == 0
    assert data["cohort"]["aggregate_reuse_share"] is None
    assert data["cohort"]["aggregate_reuse_pct"] is None
    assert data["condition_b"]["status"] == "n/a"

    text = subprocess.run(
        [
            "python3",
            SCRIPT,
            "--log-dir",
            str(tmp_path / "logs"),
            "--since",
            "2026-11-06 14:00",
            "--until",
            "2026-11-06 15:00",
            "--no-prometheus",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert text.returncode == 0, text.stderr
    assert "n/a" in text.stdout
    assert "aggregate reuse" in text.stdout
    assert "aggregate reuse : n/a" in text.stdout


def test_command_filter_and_definition_are_printed(tmp_path):
    data = _result(_write_logs(tmp_path))
    assert "size_filtered_prefix_reuse.py" in data["command"]
    assert "--min-prompt-tokens 20000" in data["command"]
    assert data["filter"]["description"]
    assert "strictly greater" in data["filter"]["description"]
    assert data["definition"]["reuse"]
    assert data["window"]["hours"] == 1.0


# ===================================================================
# Prometheus cross-check
# ===================================================================


def test_cross_check_reports_unavailable_with_reason(tmp_path):
    data = _result(
        _write_logs(tmp_path),
        "--prometheus-url",
        "http://127.0.0.1:1",
        "--prometheus-timeout",
        "2",
    )
    check = data["cross_check"]
    assert check["available"] is False
    assert check["reason"]
    assert check["prometheus_stream_reuse_pct"] is None
    assert check["divergence_pp"] is None


def test_cross_check_disabled_is_explicit(tmp_path):
    data = _result(_write_logs(tmp_path), "--no-prometheus")
    assert data["cross_check"]["available"] is False
    assert "disabled" in data["cross_check"]["reason"].lower()


def test_cross_check_matching_prometheus_is_within_tolerance(tmp_path):
    # Whole-window logged stream reuse: every dispatch with a measured ratio
    # (the 20000/19999/D lines included, the predicted and unrecorded excluded)
    # -> 8 samples, 6 with a reused prefix.
    with _PrometheusStub(0.75) as stub:
        data = _result(_write_logs(tmp_path), "--prometheus-url", stub.url)
    check = data["cross_check"]
    assert check["available"] is True
    assert check["whole_window_logged_samples"] == 8
    assert check["whole_window_logged_stream_reuse_pct"] == 75.0
    assert check["prometheus_stream_reuse_pct"] == 75.0
    assert check["divergence_pp"] == 0.0
    assert check["within_tolerance"] is True
    assert any("llama_prefix_cache_reuse_total" in q for q in stub.queries)
    assert check["query"] in stub.queries


def test_cross_check_divergence_is_reported_not_reconciled(tmp_path):
    with _PrometheusStub(0.3) as stub:
        data = _result(_write_logs(tmp_path), "--prometheus-url", stub.url, "--cross-check-tolerance-pp", "5")
    check = data["cross_check"]
    assert check["within_tolerance"] is False
    assert check["divergence_pp"] == 45.0
    # both figures stay visible; nothing is silently reconciled
    assert check["prometheus_stream_reuse_pct"] == 30.0
    assert check["whole_window_logged_stream_reuse_pct"] == 75.0
