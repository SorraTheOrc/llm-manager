"""Unit tests for the llama-server eval-timing parser (decode/generation speed).

Covers: eval-timing line parsing (decode + prompt eval), Qwen child-port
discovery, log-file discovery, streaming iteration, fast/cheap speed
aggregation, and the end-to-end report/CSV additions.

Fixtures are derived from real lines in /var/log/llama-proxy/llama-server.log
(see tests/fixtures.py).
"""

from __future__ import annotations

import csv
import gzip
import os
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import bucketing
import llama_log_parser
import reporting

from tests import fixtures

WINDOW_START = datetime(2026, 8, 2, 14, 0, 0)
WINDOW_END = datetime(2026, 8, 2, 15, 0, 0)

MOCK_MTIME = datetime(2026, 8, 2, 14, 30, 0)


def _schedule() -> bucketing.SlotSchedule:
    return bucketing.schedule_from_entries([("23:59", 8), ("10:00", 6)])


def _set_mtime(path: Path, ts: datetime) -> None:
    os.utime(path, (ts.timestamp(), ts.timestamp()))


# ---------------------------------------------------------------------------
# Eval-timing line parsing
# ---------------------------------------------------------------------------


class TestEvalLineParsing:
    def test_decode_line(self):
        ev = llama_log_parser.parse_eval_line(fixtures.DECODE_EVAL_REAL)
        assert ev is not None
        assert ev.kind == "decode"
        assert ev.port == 32999
        assert ev.ms == pytest.approx(3776.71)
        assert ev.tokens == 153
        assert ev.tok_s == pytest.approx(40.51)

    def test_prompt_eval_line(self):
        ev = llama_log_parser.parse_eval_line(fixtures.PROMPT_EVAL_REAL)
        assert ev is not None
        assert ev.kind == "prompt_eval"
        assert ev.port == 32999
        assert ev.ms == pytest.approx(29504.01)
        assert ev.tokens == 11449
        assert ev.tok_s == pytest.approx(388.05)

    def test_decode_line_second_sample(self):
        ev = llama_log_parser.parse_eval_line(fixtures.DECODE_EVAL_REAL2)
        assert ev is not None
        assert ev.kind == "decode"
        assert ev.tok_s == pytest.approx(41.21)

    def test_prompt_eval_line_without_port(self):
        ev = llama_log_parser.parse_eval_line(fixtures.PROMPT_EVAL_NO_PORT)
        assert ev is not None
        assert ev.kind == "prompt_eval"
        assert ev.port is None
        assert ev.tok_s == pytest.approx(99.53)

    @pytest.mark.parametrize(
        "line",
        [
            fixtures.TOTAL_TIME_LINE,       # no tok/s in the line
            fixtures.SLOT_PRINT_TIMING_IGNORED,
            fixtures.SLOT_RELEASE_IGNORED,
            fixtures.SRV_LOAD_IGNORED,
            fixtures.MALFORMED_EVAL_LINE,
            "srv          load:   --port",
            "",
            None,
        ],
    )
    def test_ignored_lines(self, line):
        assert llama_log_parser.parse_eval_line(line) is None

    def test_other_port_line_parses_but_is_filterable(self):
        # Embeddings child (mxbai-embed) on a different port: the line parses,
        # but the Qwen-port filter in iter_eval_timings drops it.
        line = (
            "[51973]        eval time =      10.00 ms /     1 tokens "
            "(   10.00 ms per token,   100.00 tokens per second)"
        )
        ev = llama_log_parser.parse_eval_line(line)
        assert ev is not None
        assert ev.port == 51973
        assert ev.kind == "decode"


# ---------------------------------------------------------------------------
# New ``slot print_timing`` timing shape (LP-0MXHNBRC2005GBOV red-first,
# LP-0MXHNBS2S009WCPA parses it)
# ---------------------------------------------------------------------------
# The current llama-server build interposes
# ``<sec>.<msec>.<usec> I slot print_timing: id N | task N |`` between the
# ``[<port>]`` prefix and the eval-timing body (fixtures.SLOT_PRINT_TIMING_*).
# ``EVAL_LINE_RE`` used to anchor the timing body at line start, so these lines
# parsed to nothing and the report's decode speed, prompt eval speed and engine
# cross-check went dark (parent LP-0MXHMJTE0007GZS7); the anchor is relaxed
# now, so the interposed prefix is tolerated while its content stays free of
# ``=`` and the timing body still ends the line.
#
# These expectations were pinned red-first under ``xfail(strict=True)`` by
# LP-0MXHNBRC2005GBOV; LP-0MXHNBS2S009WCPA relaxed the anchor, so they are now
# plain passing tests. The legacy-shape guard below keeps the pre-change shapes
# green, so the relaxed anchor can never "fix" the new shape by regression.

NEW_SHAPE_PORT = fixtures.SLOT_PRINT_TIMING_PORT


class TestSlotPrintTimingShape:
    def test_prompt_eval_line_parses(self):
        ev = llama_log_parser.parse_eval_line(fixtures.SLOT_PRINT_TIMING_PROMPT_EVAL)
        assert ev is not None
        assert ev.kind == "prompt_eval"
        assert ev.port == NEW_SHAPE_PORT
        assert ev.ms == pytest.approx(445.67)
        assert ev.tokens == 29
        assert ev.tok_s == pytest.approx(65.07)

    def test_decode_line_parses(self):
        ev = llama_log_parser.parse_eval_line(fixtures.SLOT_PRINT_TIMING_DECODE)
        assert ev is not None
        assert ev.kind == "decode"
        assert ev.port == NEW_SHAPE_PORT
        assert ev.ms == pytest.approx(266.53)
        assert ev.tokens == 8
        assert ev.tok_s == pytest.approx(26.26)

    def test_streams_one_prefill_and_one_decode_for_the_prefix_port(self, tmp_path):
        log = fixtures.write_llama_log(tmp_path, fixtures.SLOT_PRINT_TIMING_LINES)
        _set_mtime(log, MOCK_MTIME)
        timings = list(
            llama_log_parser.iter_eval_timings(
                log, NEW_SHAPE_PORT, WINDOW_START, WINDOW_END
            )
        )
        assert [t.kind for t in timings] == ["prompt_eval", "decode"]
        assert all(t.port == NEW_SHAPE_PORT for t in timings)
        assert all(t.model == "Qwen" for t in timings)
        assert timings[0].ms == pytest.approx(445.67)
        assert timings[0].tokens == 29
        assert timings[0].tok_s == pytest.approx(65.07)
        assert timings[1].ms == pytest.approx(266.53)
        assert timings[1].tokens == 8
        assert timings[1].tok_s == pytest.approx(26.26)

    def test_speed_stats_attribute_new_shape_to_the_prefix_port(self, tmp_path):
        log_dir = tmp_path / "logs_new_shape"
        log = fixtures.write_llama_log(log_dir, fixtures.SLOT_PRINT_TIMING_LINES)
        _set_mtime(log, MOCK_MTIME)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(
            files, WINDOW_START, WINDOW_END, _schedule(), log_dir=log_dir
        )
        assert stats.decode["total"].count == 1
        # SpeedBucket percentiles are rounded to one decimal by design.
        assert stats.decode["total"].median == pytest.approx(26.3)
        assert stats.prompt_eval["total"].count == 1
        assert stats.prompt_eval["total"].median == pytest.approx(65.1)
        # The prefix is the only attribution source: with no spawn line the
        # single unannounced port is inferred from it.
        diagnostic = stats.file_diagnostics[0]
        assert diagnostic.status == llama_log_parser.STATUS_PARSED
        assert diagnostic.port == NEW_SHAPE_PORT
        assert diagnostic.port_source == "inferred"
        assert diagnostic.eval_lines_matched == 2
        # Engine totals sum the same samples (parent AC / engine cross-check).
        assert stats.engine_seconds["prompt_eval"] == pytest.approx(0.44567)
        assert stats.engine_seconds["decode"] == pytest.approx(0.26653)

    def test_only_the_non_qwen_port_yields_no_qwen_samples(self, tmp_path):
        # mxbai-embed child announced on 51973; the new-shape timing lines carry
        # only that port, so nothing may be attributed to the chat model — and
        # the file is skipped with the existing named reason.
        log_dir = tmp_path / "logs_mxbai"
        log = fixtures.write_llama_log(
            log_dir,
            [fixtures.SRV_LOAD_IGNORED, *fixtures.slot_print_timing_lines(51973)],
        )
        _set_mtime(log, MOCK_MTIME)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(
            files, WINDOW_START, WINDOW_END, _schedule(), log_dir=log_dir
        )
        assert stats.decode["total"].count == 0
        assert stats.prompt_eval["total"].count == 0
        assert stats.files_skipped == 1
        diagnostic = stats.file_diagnostics[0]
        assert diagnostic.status == llama_log_parser.STATUS_MISSING_PORT
        assert "non-Qwen child port" in diagnostic.reason
        assert "51973" in diagnostic.reason
        assert any(
            "attribution" in reason
            for reason in llama_log_parser.empty_window_reasons(stats)
        )

    def test_ambiguous_multi_port_file_is_still_skipped(self, tmp_path):
        # Two otherwise-unannounced ports in the new shape: still ambiguous, so
        # the file contributes nothing and names both ports.
        log_dir = tmp_path / "logs_ambiguous"
        log = fixtures.write_llama_log(
            log_dir,
            [
                fixtures.slot_print_timing_lines(50193)[0],
                fixtures.slot_print_timing_lines(51973)[1],
            ],
        )
        _set_mtime(log, MOCK_MTIME)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(
            files, WINDOW_START, WINDOW_END, _schedule(), log_dir=log_dir
        )
        assert stats.decode["total"].count == 0
        assert stats.prompt_eval["total"].count == 0
        diagnostic = stats.file_diagnostics[0]
        assert diagnostic.status == llama_log_parser.STATUS_MISSING_PORT
        assert "50193" in diagnostic.reason and "51973" in diagnostic.reason
        assert "ambiguous" in diagnostic.reason

    def test_legacy_shapes_still_parse_unchanged(self):
        # The pre-change shapes are pinned unchanged, so relaxing the anchor can
        # never "fix" the new shape by regressing the legacy ones.
        expected = {
            fixtures.PROMPT_EVAL_REAL: ("prompt_eval", 32999, 29504.01, 11449, 388.05),
            fixtures.DECODE_EVAL_REAL: ("decode", 32999, 3776.71, 153, 40.51),
            fixtures.PROMPT_EVAL_NO_PORT: ("prompt_eval", None, 190.91, 19, 99.53),
        }
        for line, (kind, port, ms, tokens, tok_s) in expected.items():
            ev = llama_log_parser.parse_eval_line(line)
            assert ev is not None, line
            assert ev.kind == kind
            assert ev.port == port
            assert ev.ms == pytest.approx(ms)
            assert ev.tokens == tokens
            assert ev.tok_s == pytest.approx(tok_s)
        # A bare ``slot print_timing`` prefix with no timing body stays ignored.
        assert llama_log_parser.parse_eval_line(fixtures.SLOT_PRINT_TIMING_IGNORED) is None

    def test_interposed_prefix_containing_equals_stays_unparsed(self):
        # Tolerance is bounded: the interposed prefix may not contain "=", so a
        # stray key=value fragment before the body can never be mistaken for a
        # timing line (only the real log prefix, which carries no "=", is
        # tolerated).
        line = fixtures.SLOT_PRINT_TIMING_PROMPT_EVAL.replace(
            "slot print_timing: id  0 | task 0 |", "slot print_timing: id=0 | task 0 |"
        )
        assert "id=0" in line
        assert llama_log_parser.parse_eval_line(line) is None

    def test_fixtures_keep_the_interposed_prefix(self):
        # Guard: if the fixtures were "tidied" back to the legacy shape these
        # tests would stop exercising the interposed prefix at all.
        for line in fixtures.SLOT_PRINT_TIMING_LINES:
            assert line.startswith(f"[{NEW_SHAPE_PORT}] 0.09.488.34")
            assert " I slot print_timing: id  0 | task 0 |" in line
            interposed = line.split("slot print_timing:", 1)[1].split("task 0 |", 1)[0]
            assert "=" not in interposed
        assert len(fixtures.SLOT_PRINT_TIMING_LINES) == 2


# ---------------------------------------------------------------------------
# Qwen child-port discovery
# ---------------------------------------------------------------------------


class TestQwenPort:
    def test_port_found_live_name(self, tmp_path):
        """The live identity is ``name=Qwen`` (LP-0MXFC2AGX003PAQV)."""
        log = tmp_path / "llama-server.log"
        log.write_text(f"{fixtures.QWEN_SPAWN_LINE}\n[32999] slot print_timing: id 1 | task 2 |\n")
        assert llama_log_parser.qwen_port(log) == 32999

    def test_port_found_historical_name(self, tmp_path):
        """``name=Qwen3`` lines written before the rename are still attributed."""
        log = tmp_path / "llama-server.log"
        log.write_text(f"{fixtures.QWEN3_SPAWN_LINE}\n[32999] slot print_timing: id 1 | task 2 |\n")
        assert llama_log_parser.qwen_port(log) == 32999

    def test_port_missing_returns_none(self, tmp_path):
        log = tmp_path / "llama-server.log"
        log.write_text("srv load: spawning server instance with name=mxbai-embed on port 51973\n")
        assert llama_log_parser.qwen_port(log) is None

    def test_empty_file_returns_none(self, tmp_path):
        log = tmp_path / "llama-server.log"
        log.write_text("")
        assert llama_log_parser.qwen_port(log) is None


# ---------------------------------------------------------------------------
# Log-file discovery
# ---------------------------------------------------------------------------


class TestDiscovery:
    def _write_files(self, tmp_path: Path) -> Path:
        log_dir = tmp_path / "llama_logs"
        log_dir.mkdir()
        (log_dir / "llama-server.log").write_text("live\n")
        (log_dir / "llama-server.1.log").write_text("rotated\n")
        (log_dir / "llama-server.2.log").write_text("old\n")
        (log_dir / "proxy.log").write_text("not a llama log\n")
        (log_dir / "unrelated.txt").write_text("no\n")
        _set_mtime(log_dir / "llama-server.1.log", datetime(2026, 8, 2, 16, 0))
        _set_mtime(log_dir / "llama-server.2.log", datetime(2026, 8, 2, 12, 0))
        return log_dir

    def test_discovery_includes_live_and_in_window_rotated(self, tmp_path):
        log_dir = self._write_files(tmp_path)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        names = [p.name for p in files]
        assert "llama-server.log" in names
        assert "llama-server.1.log" in names
        assert "llama-server.2.log" not in names  # mtime < window start
        assert "proxy.log" not in names
        assert "unrelated.txt" not in names

    def test_discovery_missing_dir_returns_empty(self, tmp_path):
        assert llama_log_parser.discover_llama_logs(tmp_path / "nope", WINDOW_START) == []

    def test_discovery_empty_dir_returns_empty(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        assert llama_log_parser.discover_llama_logs(empty, WINDOW_START) == []


# ---------------------------------------------------------------------------
# Streaming iteration
# ---------------------------------------------------------------------------


class TestIterEvalTimings:
    def _write_log(self, tmp_path: Path) -> Path:
        log = tmp_path / "llama-server.log"
        log.write_text(
            "\n".join(
                [
                    fixtures.QWEN3_SPAWN_LINE,
                    "[51973] srv  log_server_r: done request: GET /slots 127.0.0.1 200",
                    fixtures.PROMPT_EVAL_REAL,
                    fixtures.DECODE_EVAL_REAL,
                    fixtures.TOTAL_TIME_LINE,
                    fixtures.MALFORMED_EVAL_LINE,
                    fixtures.PROMPT_EVAL_REAL2,
                    fixtures.DECODE_EVAL_REAL2,
                    "",
                ]
            )
            + "\n"
        )
        _set_mtime(log, MOCK_MTIME)
        return log

    def test_streams_qwen_port_lines_only(self, tmp_path):
        log = self._write_log(tmp_path)
        timings = list(
            llama_log_parser.iter_eval_timings(log, 32999, WINDOW_START, WINDOW_END)
        )
        kinds = [t.kind for t in timings]
        assert kinds == ["prompt_eval", "decode", "prompt_eval", "decode"]
        assert all(t.port == 32999 for t in timings)
        assert all(t.model == "Qwen" for t in timings)
        # ts is approximated from the file's last-write time.
        assert all(t.ts == MOCK_MTIME for t in timings)

    def test_wrong_port_yields_nothing(self, tmp_path):
        log = self._write_log(tmp_path)
        timings = list(
            llama_log_parser.iter_eval_timings(log, 51973, WINDOW_START, WINDOW_END)
        )
        assert timings == []

    def test_out_of_window_rotated_file_yields_nothing(self, tmp_path):
        # Rotated files (llama-server.N.log) are filtered by mtime; a file
        # whose last write is after the window end yields nothing.
        log = tmp_path / "llama-server.1.log"
        log.write_text(
            fixtures.QWEN3_SPAWN_LINE + "\n" + fixtures.DECODE_EVAL_REAL + "\n"
        )
        _set_mtime(log, datetime(2026, 8, 2, 17, 0))  # after window end
        timings = list(
            llama_log_parser.iter_eval_timings(log, 32999, WINDOW_START, WINDOW_END)
        )
        assert timings == []

    def test_live_file_written_after_window_end_still_included(self, tmp_path):
        # The live llama-server.log is appended to continuously, so its mtime
        # can exceed the window end; samples are clamped to window_end.
        log = tmp_path / "llama-server.log"
        log.write_text(
            fixtures.QWEN3_SPAWN_LINE + "\n" + fixtures.DECODE_EVAL_REAL + "\n"
        )
        _set_mtime(log, datetime(2026, 8, 2, 16, 0))  # mtime after window end 15:00
        timings = list(
            llama_log_parser.iter_eval_timings(log, 32999, WINDOW_START, WINDOW_END)
        )
        assert len(timings) == 1
        assert timings[0].ts == WINDOW_END

    def test_live_file_skipped_when_window_ended_before_its_span(self, tmp_path):
        # The live file's content begins at the previous rotation (live_span_start);
        # a window that ended before that rotation must not read it.
        log = tmp_path / "llama-server.log"
        log.write_text(
            fixtures.QWEN3_SPAWN_LINE + "\n" + fixtures.DECODE_EVAL_REAL + "\n"
        )
        _set_mtime(log, datetime(2026, 8, 2, 16, 0))
        live_span_start = datetime(2026, 8, 2, 17, 0)  # rotation after window end
        timings = list(
            llama_log_parser.iter_eval_timings(
                log, 32999, WINDOW_START, WINDOW_END, live_span_start=live_span_start
            )
        )
        assert timings == []

    def test_missing_file_yields_nothing(self, tmp_path):
        timings = list(
            llama_log_parser.iter_eval_timings(tmp_path / "nope.log", 32999, WINDOW_START, WINDOW_END)
        )
        assert timings == []


# ---------------------------------------------------------------------------
# Speed aggregation
# ---------------------------------------------------------------------------


class TestSpeedStats:
    def _log_dir(self, tmp_path: Path, lines: list[str]) -> Path:
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        (log_dir / "llama-server.log").write_text(
            fixtures.QWEN3_SPAWN_LINE + "\n" + "\n".join(lines) + "\n"
        )
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        return log_dir

    def test_percentiles_and_buckets(self, tmp_path):
        lines = [
            # 14:30 (mtime) is fast under the test schedule.
            "[32999]        eval time =    100.00 ms /    10 tokens (   10.00 ms per token,    40.00 tokens per second)",
            "[32999]        eval time =    100.00 ms /    10 tokens (   10.00 ms per token,    50.00 tokens per second)",
            "[32999]        eval time =    100.00 ms /    10 tokens (   10.00 ms per token,    60.00 tokens per second)",
            "[32999]        eval time =    100.00 ms /    10 tokens (   10.00 ms per token,    70.00 tokens per second)",
            "[32999] prompt eval time =     10.00 ms /    10 tokens (    1.00 ms per token,   200.00 tokens per second)",
            "[32999] prompt eval time =     10.00 ms /    10 tokens (    1.00 ms per token,   400.00 tokens per second)",
        ]
        log_dir = self._log_dir(tmp_path, lines)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(files, WINDOW_START, WINDOW_END, _schedule())

        dec = stats.decode
        assert dec["total"].count == 4
        # linear-interpolation percentiles over [40, 50, 60, 70]
        assert dec["total"].median == 55.0
        assert dec["total"].p90 == 67.0
        assert dec["total"].p10 == 43.0
        assert dec["fast"].count == 4
        assert dec["cheap"].count == 0
        assert dec["cheap"].median is None

        pe = stats.prompt_eval
        assert pe["total"].count == 2
        # linear interpolation over [200, 400]
        assert pe["total"].median == 300.0
        assert pe["total"].p90 == 380.0
        assert pe["total"].p10 == 220.0
        assert stats.files_parsed == 1
        assert stats.files_skipped == 0

    def test_files_without_qwen_port_are_counted_and_skipped(self, tmp_path):
        # Fixture: eval lines present, but no discoverable Qwen child port
        # (only a non-Qwen spawn line). Parses without error and reports zero
        # samples — the "undiscoverable Qwen port" empty-eval diagnostic path
        # (LP-0MVJN025B001I8AL AC6).
        log_dir = tmp_path / "logs2"
        log_dir.mkdir()
        (log_dir / "llama-server.log").write_text(
            fixtures.LLAMA_LOG_UNDISCOVERABLE_QWEN3_PORT + "\n"
        )
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(files, WINDOW_START, WINDOW_END, _schedule())
        assert stats.files_parsed == 0
        assert stats.files_skipped == 1
        assert stats.decode["total"].count == 0
        assert stats.prompt_eval["total"].count == 0

    def test_empty_files_no_stats(self, tmp_path):
        # Fixture: spawn line present but no eval-timing lines at all. The
        # file is parsed (port discovered), yields zero samples, and does not
        # error — the empty-eval diagnostic path (LP-0MVJN025B001I8AL AC6).
        log_dir = tmp_path / "logs3"
        log_dir.mkdir()
        (log_dir / "llama-server.log").write_text(fixtures.LLAMA_LOG_NO_EVAL_LINES + "\n")
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(files, WINDOW_START, WINDOW_END, _schedule())
        assert stats.files_parsed == 1
        assert stats.files_skipped == 0
        assert stats.decode["total"].count == 0
        assert stats.prompt_eval["total"].count == 0

    def test_missing_dir_no_stats(self, tmp_path):
        stats = llama_log_parser.build_speed_stats([], WINDOW_START, WINDOW_END, _schedule())
        assert stats.decode["total"].count == 0
        assert stats.files_parsed == 0

    def test_night_bucket(self, tmp_path):
        log_dir = tmp_path / "logs4"
        log_dir.mkdir()
        (log_dir / "llama-server.log").write_text(
            fixtures.QWEN3_SPAWN_LINE
            + "\n[32999]        eval time =    100.00 ms /    10 tokens (   10.00 ms per token,    42.00 tokens per second)\n"
        )
        # mtime at 23:59+ → cheap bucket.
        _set_mtime(log_dir / "llama-server.log", datetime(2026, 8, 2, 23, 59, 30))
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(
            files,
            datetime(2026, 8, 2, 0, 0),
            datetime(2026, 8, 3, 0, 0),
            _schedule(),
        )
        assert stats.decode["fast"].count == 0
        assert stats.decode["cheap"].count == 1
        assert stats.decode["cheap"].median == 42.0

    def test_priority_window_buckets_night_samples_cheap(self, tmp_path):
        """With no mode timeline, the configured ``server.priority_window``
        decides the fast/cheap speed buckets (LP-0MVKSXXIR006OBI2)."""
        log_dir = tmp_path / "logs_pw"
        log_dir.mkdir()
        (log_dir / "llama-server.log").write_text(
            fixtures.QWEN3_SPAWN_LINE
            + "\n[32999]        eval time =    100.00 ms /    10 tokens (   10.00 ms per token,    42.00 tokens per second)\n"
        )
        # mtime at 03:00 (inside the 01:00-10:00 priority window).
        _set_mtime(log_dir / "llama-server.log", datetime(2026, 8, 2, 3, 0, 0))
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        window_start = datetime(2026, 8, 2, 0, 0)
        window_end = datetime(2026, 8, 3, 0, 0)
        window_map = bucketing.ModeScheduleMap.from_profiles(
            {"default": {"session_slot_pool_size": 2}},
            None,
            2,
            priority_window=bucketing.PriorityWindow(60.0, 600.0),
        )
        stats = llama_log_parser.build_speed_stats(
            files, window_start, window_end, _schedule(), window_map
        )
        assert stats.decode["total"].count == 1
        assert stats.decode["cheap"].count == 1
        assert stats.decode["fast"].count == 0

        # A disabled window attributes the same sample to fast.
        disabled_map = bucketing.ModeScheduleMap.from_profiles(
            {"default": {"session_slot_pool_size": 2}}, None, 2
        )
        stats_flat = llama_log_parser.build_speed_stats(
            files, window_start, window_end, _schedule(), disabled_map
        )
        assert stats_flat.decode["cheap"].count == 1  # legacy slot schedule
        flat_schedule = bucketing.schedule_from_config({}, 2)
        stats_no_schedule = llama_log_parser.build_speed_stats(
            files, window_start, window_end, flat_schedule, disabled_map
        )
        assert stats_no_schedule.decode["fast"].count == 1
        assert stats_no_schedule.decode["cheap"].count == 0


# ---------------------------------------------------------------------------
# Engine second totals (LP-0MVNWULLI006ZYXX)
# ---------------------------------------------------------------------------
# ``SpeedStats.engine_seconds`` sums the same Qwen-attributed, in-window
# eval-timing durations that feed the speed percentiles, so it inherits the
# parser's port-attribution rules unchanged: only the Qwen child port counts,
# an mxbai-embed port announced in a spawn line is excluded, an ambiguous
# multi-port file is not attributed at all, and a file whose single
# otherwise-unannounced port is unambiguous keeps its samples.


class TestEngineSecondTotals:
    def _log_dir(
        self, tmp_path: Path, lines: list[str], name: str = "llama-server.log"
    ) -> Path:
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        (log_dir / name).write_text("\n".join(lines) + "\n")
        _set_mtime(log_dir / name, MOCK_MTIME)
        return log_dir

    def _stats(
        self,
        log_dir: Path,
        window_start: datetime = WINDOW_START,
        window_end: datetime = WINDOW_END,
    ) -> llama_log_parser.SpeedStats:
        files = llama_log_parser.discover_llama_logs(log_dir, window_start)
        return llama_log_parser.build_speed_stats(
            files, window_start, window_end, _schedule(), log_dir=log_dir
        )

    def test_totals_sum_in_window_qwen_lines(self, tmp_path):
        """AC1/AC2: per-kind totals are the sums of the attributed durations
        (ms -> s), matching the retained raw duration lists."""
        log_dir = self._log_dir(
            tmp_path,
            [
                fixtures.QWEN3_SPAWN_LINE,
                fixtures.PROMPT_EVAL_REAL,     # 29504.01 ms
                fixtures.DECODE_EVAL_REAL,     # 3776.71 ms
                fixtures.PROMPT_EVAL_REAL2,    # 190.91 ms
                fixtures.DECODE_EVAL_REAL2,    # 1868.57 ms
            ],
        )
        stats = self._stats(log_dir)
        totals = stats.engine_seconds
        assert totals["prompt_eval"] == pytest.approx(29.69492, abs=1e-6)
        assert totals["decode"] == pytest.approx(5.64528, abs=1e-6)
        assert len(stats.prompt_eval_seconds) == 2
        assert len(stats.decode_seconds) == 2
        # The totals are exactly the sums of the retained raw durations, so the
        # two views can never drift.
        assert totals["prompt_eval"] == pytest.approx(sum(stats.prompt_eval_seconds))
        assert totals["decode"] == pytest.approx(sum(stats.decode_seconds))

    def test_mxbai_embed_port_excluded(self, tmp_path):
        """AC2: eval lines of a non-Qwen child port (mxbai-embed, announced in
        its own spawn line) never enter the engine totals."""
        log_dir = self._log_dir(
            tmp_path,
            [
                fixtures.QWEN3_SPAWN_LINE,      # historical name=Qwen3 on port 32999
                fixtures.SRV_LOAD_IGNORED,       # name=mxbai-embed on port 51973
                fixtures.PROMPT_EVAL_REAL,
                "[51973] prompt eval time =   9999.00 ms /  100 tokens "
                "(   99.99 ms per token,    10.00 tokens per second)",
                "[51973]        eval time =   8888.00 ms /  100 tokens "
                "(   88.88 ms per token,    11.00 tokens per second)",
            ],
        )
        stats = self._stats(log_dir)
        assert stats.engine_seconds["prompt_eval"] == pytest.approx(29.50401, abs=1e-6)
        assert stats.engine_seconds["decode"] == pytest.approx(0.0)

    def test_ambiguous_multi_port_file_contributes_nothing(self, tmp_path):
        """AC2: a file with several unannounced ports is not attributed, so it
        contributes no engine seconds (and is diagnosed, not silently used)."""
        log_dir = self._log_dir(
            tmp_path,
            [
                "[50193] prompt eval time =  1000.00 ms /  100 tokens "
                "(   10.00 ms per token,   100.00 tokens per second)",
                "[51973]        eval time =  2000.00 ms /  100 tokens "
                "(   20.00 ms per token,    50.00 tokens per second)",
            ],
        )
        stats = self._stats(log_dir)
        assert stats.engine_seconds == {"prompt_eval": 0.0, "decode": 0.0}
        assert stats.files_skipped == 1
        assert stats.file_diagnostics[0].status == llama_log_parser.STATUS_MISSING_PORT

    def test_inferred_port_file_is_attributed(self, tmp_path):
        """AC2: no spawn line, but a single otherwise-unannounced port — the
        rotation-split case — is inferred and its seconds are counted."""
        log_dir = self._log_dir(
            tmp_path,
            [
                "[50193] prompt eval time =  2000.00 ms /  100 tokens "
                "(   20.00 ms per token,    50.00 tokens per second)",
                "[50193]        eval time =  4000.00 ms /  100 tokens "
                "(   40.00 ms per token,    25.00 tokens per second)",
            ],
        )
        stats = self._stats(log_dir)
        assert stats.engine_seconds["prompt_eval"] == pytest.approx(2.0)
        assert stats.engine_seconds["decode"] == pytest.approx(4.0)
        assert stats.file_diagnostics[0].port_source == "inferred"

    def test_file_outside_window_contributes_nothing(self, tmp_path):
        """AC4: an in-window *filter* is applied — a rotated file whose last
        write is outside the window yields no engine seconds."""
        log_dir = self._log_dir(
            tmp_path,
            [fixtures.QWEN3_SPAWN_LINE, fixtures.PROMPT_EVAL_REAL, fixtures.DECODE_EVAL_REAL],
            name="llama-server.1.log",
        )
        _set_mtime(log_dir / "llama-server.1.log", datetime(2026, 8, 2, 17, 0))
        stats = self._stats(log_dir)
        assert stats.engine_seconds == {"prompt_eval": 0.0, "decode": 0.0}

    def test_file_without_eval_lines_has_zero_totals(self, tmp_path):
        log_dir = self._log_dir(tmp_path, [fixtures.LLAMA_LOG_NO_EVAL_LINES])
        stats = self._stats(log_dir)
        assert stats.engine_seconds == {"prompt_eval": 0.0, "decode": 0.0}
        assert stats.files_parsed == 1

    def test_missing_log_dir_has_zero_totals(self, tmp_path):
        stats = llama_log_parser.build_speed_stats(
            [], WINDOW_START, WINDOW_END, _schedule()
        )
        assert stats.engine_seconds == {"prompt_eval": 0.0, "decode": 0.0}
        assert stats.prompt_eval_seconds == []
        assert stats.decode_seconds == []


# ---------------------------------------------------------------------------
# Date-named rotation discovery (LP-0MVJNIZRO008S031)
# ---------------------------------------------------------------------------
# The live log is rotated daily into ``llama-server.log-YYYY-MM-DD`` and then
# gzip-compressed (``llama-server.log-YYYY-MM-DD.gz``) — the naming scheme the
# original parser did not recognise, which is why eval-timing windows appeared
# empty after a rotation.


class TestDatedRotation:
    def _dir(self, tmp_path: Path) -> Path:
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        return log_dir

    def test_dated_file_discovered_and_parsed(self, tmp_path):
        log_dir = self._dir(tmp_path)
        (log_dir / "llama-server.log-2026-08-02").write_text(
            fixtures.QWEN3_SPAWN_LINE + "\n" + fixtures.DECODE_EVAL_REAL + "\n"
        )
        _set_mtime(log_dir / "llama-server.log-2026-08-02", MOCK_MTIME)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        assert [p.name for p in files] == ["llama-server.log-2026-08-02"]
        stats = llama_log_parser.build_speed_stats(
            files, WINDOW_START, WINDOW_END, _schedule(), log_dir=log_dir
        )
        assert stats.decode["total"].count == 1
        assert stats.files_parsed == 1
        assert stats.file_diagnostics[0].port_source == "spawn_line"

    def test_dated_gz_file_discovered_and_parsed(self, tmp_path):
        log_dir = self._dir(tmp_path)
        raw = (fixtures.QWEN3_SPAWN_LINE + "\n" + fixtures.DECODE_EVAL_REAL + "\n").encode()
        with gzip.open(log_dir / "llama-server.log-2026-08-02.gz", "wb") as fh:
            fh.write(raw)
        _set_mtime(log_dir / "llama-server.log-2026-08-02.gz", MOCK_MTIME)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        assert [p.name for p in files] == ["llama-server.log-2026-08-02.gz"]
        stats = llama_log_parser.build_speed_stats(
            files, WINDOW_START, WINDOW_END, _schedule(), log_dir=log_dir
        )
        assert stats.decode["total"].count == 1
        assert stats.files_parsed == 1

    def test_dated_file_outside_window_not_discovered(self, tmp_path):
        log_dir = self._dir(tmp_path)
        (log_dir / "llama-server.log-2026-08-01").write_text(
            fixtures.QWEN3_SPAWN_LINE + "\n" + fixtures.DECODE_EVAL_REAL + "\n"
        )
        _set_mtime(log_dir / "llama-server.log-2026-08-01", datetime(2026, 8, 1, 12, 0))
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        assert files == []


# ---------------------------------------------------------------------------
# Empty-eval-timing diagnostics (LP-0MVJNIZRO008S031)
# ---------------------------------------------------------------------------
# When the window has no samples the report must state why, naming the log
# path, the files scanned and the lines matched — never an unattributed
# blank. The distinguishable causes: nothing to scan (empty window / missing
# dir), rotation (files outside the window), verbosity/build (no eval-timing
# lines in the files at all), and attribution failure (Qwen child port
# undiscoverable).


class TestEmptyEvalDiagnostics:
    def _dir(self, tmp_path: Path, files: dict) -> Path:
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        for name, content in files.items():
            (log_dir / name).write_text(content)
        return log_dir

    def test_empty_window_reports_no_files(self, tmp_path):
        log_dir = self._dir(tmp_path, {"proxy.log": "no llama logs here\n"})
        stats = llama_log_parser.build_speed_stats(
            [], WINDOW_START, WINDOW_END, _schedule(), log_dir=log_dir
        )
        assert stats.log_dir == str(log_dir)
        assert stats.files_discovered == []
        assert stats.files_parsed == 0
        assert stats.files_skipped == 0
        assert stats.outside_window_files == []
        reasons = llama_log_parser.empty_window_reasons(stats)
        assert len(reasons) == 1
        assert "no llama-server log files" in reasons[0]
        assert str(log_dir) in reasons[0]

    def test_missing_port_diagnostic(self, tmp_path):
        # Fixture: eval lines present but only a non-Qwen spawn line, so the
        # Qwen port cannot be determined (the eval-line port belongs to the
        # announced embed child). Skipped with a named reason, never fatal.
        log_dir = self._dir(
            tmp_path, {"llama-server.log": fixtures.LLAMA_LOG_UNDISCOVERABLE_QWEN3_PORT + "\n"}
        )
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(
            files, WINDOW_START, WINDOW_END, _schedule(), log_dir=log_dir
        )
        assert stats.files_parsed == 0
        assert stats.files_skipped == 1
        d = stats.file_diagnostics[0]
        assert d.status == llama_log_parser.STATUS_MISSING_PORT
        assert d.port is None
        assert d.eval_lines == 2
        assert d.eval_lines_matched == 0
        assert "51973" in d.reason
        reasons = llama_log_parser.empty_window_reasons(stats)
        assert any("attribution" in r for r in reasons)

    def test_outside_window_rotation_diagnostic(self, tmp_path):
        # A rotated file whose last write is after the window end yields no
        # samples and is reported as rotation, not silently dropped.
        log_dir = self._dir(
            tmp_path,
            {"llama-server.1.log": fixtures.QWEN3_SPAWN_LINE + "\n" + fixtures.DECODE_EVAL_REAL + "\n"},
        )
        _set_mtime(log_dir / "llama-server.1.log", datetime(2026, 8, 2, 17, 0))
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(
            files, WINDOW_START, WINDOW_END, _schedule(), log_dir=log_dir
        )
        assert stats.decode["total"].count == 0
        d = stats.file_diagnostics[0]
        assert d.status == llama_log_parser.STATUS_OUTSIDE_WINDOW
        assert "llama-server.1.log" in stats.outside_window_files
        reasons = llama_log_parser.empty_window_reasons(stats)
        assert any("rotation" in r for r in reasons)

    def test_verbosity_build_diagnostic(self, tmp_path):
        # In-window file parses but contains no eval-timing lines at all — the
        # verbosity/build cause.
        log_dir = self._dir(tmp_path, {"llama-server.log": fixtures.LLAMA_LOG_NO_EVAL_LINES + "\n"})
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(
            files, WINDOW_START, WINDOW_END, _schedule(), log_dir=log_dir
        )
        assert stats.files_parsed == 1
        d = stats.file_diagnostics[0]
        assert d.status == llama_log_parser.STATUS_PARSED
        assert d.eval_lines == 0
        # No timing-like text at all: no drift evidence, verbosity/build stands.
        assert d.unparsed_timing_lines == 0
        assert d.unparsed_timing_sample is None
        reasons = llama_log_parser.empty_window_reasons(stats)
        assert any("verbosity" in r and "no `eval time`" in r for r in reasons)
        assert not any("format drift" in r for r in reasons)

    def test_format_drift_diagnostic(self, tmp_path):
        # Timing-like text is present but no supported shape parses it: the
        # diagnostic must name format drift, quote the offending file + line,
        # and never fall back to the verbosity/build misdiagnosis
        # (LP-0MXHNBUPY009OZBO).
        log_dir = self._dir(
            tmp_path, {"llama-server.log": fixtures.LLAMA_LOG_DRIFTED_TIMING_SHAPE + "\n"}
        )
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(
            files, WINDOW_START, WINDOW_END, _schedule(), log_dir=log_dir
        )
        assert stats.decode["total"].count == 0
        d = stats.file_diagnostics[0]
        assert d.status == llama_log_parser.STATUS_PARSED
        assert d.eval_lines == 0
        assert d.unparsed_timing_lines == 2
        assert d.unparsed_timing_sample is not None
        assert "prompt eval time" in d.unparsed_timing_sample

        reasons = llama_log_parser.empty_window_reasons(stats)
        drift = [r for r in reasons if "format drift" in r]
        assert len(drift) == 1
        assert "llama-server.log" in drift[0]
        assert d.unparsed_timing_sample in drift[0]
        # Never the misdiagnosis: no verbosity/build reason at all.
        assert not any(r.startswith("verbosity/build:") for r in reasons)
        assert not any("running without eval-timing output" in r for r in reasons)

    def test_unparsed_sample_is_bounded(self, tmp_path):
        # The retained offending line is bounded so a pathological log line
        # can never blow up the report rendering.
        long_line = "[32999] eval time = " + "x" * 500
        log_dir = self._dir(
            tmp_path,
            {"llama-server.log": "\n".join([fixtures.QWEN_SPAWN_LINE, long_line]) + "\n"},
        )
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(
            files, WINDOW_START, WINDOW_END, _schedule(), log_dir=log_dir
        )
        d = stats.file_diagnostics[0]
        assert d.unparsed_timing_lines == 1
        assert d.unparsed_timing_sample is not None
        assert d.unparsed_timing_sample.endswith("…")
        assert len(d.unparsed_timing_sample) == llama_log_parser.MAX_UNPARSED_SAMPLE_CHARS + 1

    def test_format_drift_surfaces_in_report_and_cross_check(self, tmp_path):
        # The report's no-samples block and the engine cross-check reuse the
        # shared helper, so the drift reason must appear in both with no
        # reporting-side vocabulary of their own (LP-0MXHNBUPY009OZBO).
        log_dir = tmp_path / "logs_drift_e2e"
        log_dir.mkdir()
        (log_dir / "llama-server.log").write_text(
            fixtures.LLAMA_LOG_DRIFTED_TIMING_SHAPE + "\n"
        )
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        (log_dir / "proxy.log").write_text("\n".join(fixtures.E2E_LINES) + "\n")
        out_dir = tmp_path / "out_drift"

        result = reporting.run_analysis(
            log_dir=log_dir,
            window_start=WINDOW_START,
            window_end=WINDOW_END,
            output_dir=out_dir,
            config=None,
        )
        md = (out_dir / "report.md").read_text()
        assert "format drift" in md
        assert "verbosity/build" not in md

        data = reporting.summary_to_json(result.summary)
        speed = data["decode_speed"]
        assert speed["file_diagnostics"][0]["unparsed_timing_lines"] == 2
        assert speed["file_diagnostics"][0]["unparsed_timing_sample"]
        assert any("format drift" in r for r in speed["empty_window_reasons"])
        cross = data["engine_cross_check"]
        assert cross["status"] == "unavailable"
        assert any(
            "format drift" in r for r in cross["engine_unavailable_reasons"]
        )

    def test_port_inference_restores_ingestion(self, tmp_path):
        # No Qwen spawn line, but every eval-timing line carries the same,
        # otherwise-unannounced port (real case: child-log rotation splits the
        # spawn line away, e.g. llama-server.2.log). The port is inferred and
        # the samples are attributed — ingestion restored.
        content = "\n".join(
            [
                "[50193] srv          stop: cancel task, id_task = 109035",
                "[50193]        eval time =    100.00 ms /    10 tokens (   10.00 ms per token,    40.00 tokens per second)",
                "[50193] prompt eval time =     10.00 ms /    10 tokens (    1.00 ms per token,   200.00 tokens per second)",
            ]
        ) + "\n"
        log_dir = self._dir(tmp_path, {"llama-server.log": content})
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(
            files, WINDOW_START, WINDOW_END, _schedule(), log_dir=log_dir
        )
        d = stats.file_diagnostics[0]
        assert d.status == llama_log_parser.STATUS_PARSED
        assert d.port == 50193
        assert d.port_source == "inferred"
        assert d.eval_lines == 2
        assert d.eval_lines_matched == 2
        assert d.samples_in_window == 2
        assert stats.decode["total"].count == 1
        assert stats.prompt_eval["total"].count == 1
        assert stats.qwen3_ports == [50193]

    def test_ambiguous_ports_are_skipped_with_named_reason(self, tmp_path):
        # Two distinct, otherwise-unannounced ports in one file: cannot tell
        # which is the chat model, so the file is skipped with a named reason.
        content = "\n".join(
            [
                "[50193]        eval time =    100.00 ms /    10 tokens (   10.00 ms per token,    40.00 tokens per second)",
                "[51973]        eval time =    100.00 ms /    10 tokens (   10.00 ms per token,    50.00 tokens per second)",
            ]
        ) + "\n"
        log_dir = self._dir(tmp_path, {"llama-server.log": content})
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        files = llama_log_parser.discover_llama_logs(log_dir, WINDOW_START)
        stats = llama_log_parser.build_speed_stats(
            files, WINDOW_START, WINDOW_END, _schedule(), log_dir=log_dir
        )
        d = stats.file_diagnostics[0]
        assert d.status == llama_log_parser.STATUS_MISSING_PORT
        assert "50193" in d.reason and "51973" in d.reason
        assert stats.files_skipped == 1
        assert stats.decode["total"].count == 0

    def test_report_prints_named_diagnostic(self, tmp_path):
        # End-to-end: an empty eval-timing window renders the log path, the
        # files scanned, the lines matched and a named reason — no blank.
        log_dir = self._dir(
            tmp_path, {"llama-server.log": fixtures.LLAMA_LOG_UNDISCOVERABLE_QWEN3_PORT + "\n"}
        )
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        (log_dir / "proxy.log").write_text("\n".join(fixtures.E2E_LINES) + "\n")
        out_dir = tmp_path / "out"
        _ = reporting.run_analysis(
            log_dir=log_dir,
            window_start=WINDOW_START,
            window_end=WINDOW_END,
            output_dir=out_dir,
            config=None,
        )
        md = (out_dir / "report.md").read_text()
        assert "## Decode speed" in md
        decode_section = md.split("## Decode speed", 1)[1].split("## ", 1)[0]
        assert "No llama-server eval timing samples" in decode_section
        assert "Log directory scanned:" in decode_section
        assert "llama-server.log" in decode_section
        assert "attribution" in decode_section.lower()
        assert "51973" in decode_section
        assert str(log_dir) in decode_section


# ---------------------------------------------------------------------------
# End-to-end: report section + CSV column
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def _write_logs(self, tmp_path: Path) -> Path:
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        (log_dir / "proxy.log").write_text("\n".join(fixtures.E2E_LINES) + "\n")
        (log_dir / "llama-server.log").write_text(
            fixtures.QWEN3_SPAWN_LINE
            + "\n"
            + fixtures.PROMPT_EVAL_REAL
            + "\n"
            + fixtures.DECODE_EVAL_REAL
            + "\n"
            + fixtures.PROMPT_EVAL_REAL2
            + "\n"
            + fixtures.DECODE_EVAL_REAL2
            + "\n"
        )
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        return log_dir

    def test_report_and_csv_include_speed_data(self, tmp_path):
        log_dir = self._write_logs(tmp_path)
        out_dir = tmp_path / "out"

        _ = reporting.run_analysis(
            log_dir=log_dir,
            window_start=WINDOW_START,
            window_end=WINDOW_END,
            output_dir=out_dir,
            config=None,
        )

        md = (out_dir / "report.md").read_text()

        # Decode speed section with the real decode samples (40.51, 41.21).
        decode_section = md.split("## Decode speed", 1)[1].split("## ", 1)[0]
        assert "| Model | Bucket | Samples | Median (tok/s) | p90 (tok/s) | p10 (tok/s) |" in decode_section
        assert "| Qwen | Total | 2 | 40.9 | 41.1 | 40.6 |" in decode_section
        assert "| Qwen | Fast | 2 |" in decode_section

        # Prompt eval speed section with the real prompt-eval samples (99.53, 388.05).
        pe_section = md.split("## Prompt eval speed", 1)[1].split("## ", 1)[0]
        assert "| Qwen | Total | 2 | 243.8 | 359.2 | 128.4 |" in pe_section

        # CSV gains the decode tok/s column.
        with (out_dir / "standard_sessions.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert "decode_tok_s" in rows[0].keys()

    def test_new_shape_recovers_report_and_engine_surfaces(self, tmp_path):
        # LP-0MXHNBS2S009WCPA: with the relaxed anchor the new
        # ``slot print_timing`` shape feeds ``## Decode speed`` / ``## Prompt eval
        # speed`` and the engine cross-check engine figures with no separate
        # downstream change (both consume build_speed_stats).
        log_dir = tmp_path / "logs_new_shape_e2e"
        log_dir.mkdir()
        (log_dir / "proxy.log").write_text("\n".join(fixtures.E2E_LINES) + "\n")
        (log_dir / "llama-server.log").write_text(
            fixtures.QWEN_SPAWN_LINE.replace(
                "32999", str(fixtures.SLOT_PRINT_TIMING_PORT)
            )
            + "\n"
            + "\n".join(fixtures.SLOT_PRINT_TIMING_LINES)
            + "\n"
        )
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        out_dir = tmp_path / "out_new_shape"

        result = reporting.run_analysis(
            log_dir=log_dir,
            window_start=WINDOW_START,
            window_end=WINDOW_END,
            output_dir=out_dir,
            config=None,
        )
        md = (out_dir / "report.md").read_text()

        decode_section = md.split("## Decode speed", 1)[1].split("## ", 1)[0]
        assert "No llama-server eval timing samples" not in decode_section
        assert "| Qwen | Total | 1 | 26.3 |" in decode_section
        pe_section = md.split("## Prompt eval speed", 1)[1].split("## ", 1)[0]
        assert "| Qwen | Total | 1 | 65.1 |" in pe_section

        data = reporting.summary_to_json(result.summary)
        assert data["decode_speed"]["samples"] == 1
        assert data["prompt_eval_speed"]["samples"] == 1
        # Engine cross-check: the engine side is populated from the same lines.
        decode_cross = data["engine_cross_check"]["decode"]
        assert decode_cross["engine_samples"] == 1
        assert decode_cross["engine_seconds"] == pytest.approx(0.267)
        prefill_cross = data["engine_cross_check"]["prefill"]
        assert prefill_cross["engine_samples"] == 1
        assert prefill_cross["engine_seconds"] == pytest.approx(0.446)

    def test_no_llama_logs_renders_empty_section(self, tmp_path):
        log_dir = tmp_path / "logs_none"
        log_dir.mkdir()
        (log_dir / "proxy.log").write_text("\n".join(fixtures.E2E_LINES) + "\n")
        out_dir = tmp_path / "out_none"

        _ = reporting.run_analysis(
            log_dir=log_dir,
            window_start=WINDOW_START,
            window_end=WINDOW_END,
            output_dir=out_dir,
            config=None,
        )
        md = (out_dir / "report.md").read_text()
        assert "## Decode speed" in md
        assert "No llama-server eval timing samples" in md
        assert "## Prompt eval speed" in md

    def test_summary_to_json_includes_speed(self, tmp_path):
        log_dir = self._write_logs(tmp_path)
        result = reporting.run_analysis(
            log_dir=log_dir,
            window_start=WINDOW_START,
            window_end=WINDOW_END,
            output_dir=tmp_path / "out_json",
            config=None,
        )
        data = reporting.summary_to_json(result.summary)
        assert data["decode_speed"]["samples"] == 2
        assert data["decode_speed"]["median_tok_s"] == 40.9
        assert data["prompt_eval_speed"]["samples"] == 2

    def test_summary_to_json_includes_diagnostics(self, tmp_path):
        # LP-0MVJNIZRO008S031: the machine-readable summary carries the same
        # diagnostic context the report prints (log dir, files, lines matched).
        log_dir = tmp_path / "logs_json_diag"
        log_dir.mkdir()
        (log_dir / "llama-server.log").write_text(
            fixtures.LLAMA_LOG_UNDISCOVERABLE_QWEN3_PORT + "\n"
        )
        _set_mtime(log_dir / "llama-server.log", MOCK_MTIME)
        (log_dir / "proxy.log").write_text("\n".join(fixtures.E2E_LINES) + "\n")
        result = reporting.run_analysis(
            log_dir=log_dir,
            window_start=WINDOW_START,
            window_end=WINDOW_END,
            output_dir=tmp_path / "out_json_diag",
            config=None,
        )
        speed = reporting.summary_to_json(result.summary)["decode_speed"]
        assert speed["samples"] == 0
        assert speed["log_dir"] == str(log_dir)
        assert speed["files_discovered"] == ["llama-server.log"]
        assert speed["files_parsed"] == 0
        assert speed["files_skipped"] == 1
        assert speed["eval_lines_total"] == 2
        assert speed["eval_lines_matched"] == 0
        assert speed["file_diagnostics"][0]["status"] == llama_log_parser.STATUS_MISSING_PORT
        assert "empty_window_reasons" in speed
        assert any("attribution" in r for r in speed["empty_window_reasons"])
