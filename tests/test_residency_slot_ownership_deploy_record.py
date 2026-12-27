#!/usr/bin/env python3
"""Artefact contract for the residency slot-ownership deploy record (AC1-AC3).

LP-0MXI1CNZ7009SYNX is a deploy, not a code change: its deliverable is
provenance that a later measurement can cite. A prose document cannot be
trusted to keep that provenance self-consistent — an edited timestamp or a
re-written window quietly invalidates a 24 h comparison that can no longer be
re-run. This module makes the promises executable:

1. **The loaded commits are named.** All three fix commits the deploy claims to
   serve are written into the record in full, so "the fixes are deployed" is
   checkable against ``dev`` rather than asserted.
2. **The anchor is one instant.** The record states a single
   ``Proxy restart attribution`` instant, and the serving pid found on it is the
   pid the provenance table names.
3. **The window arithmetic recomputes.** The documented window start is the
   first whole minute at or after the attribution instant (the § 3.4 anchoring
   lesson), and the documented end is exactly 24 h later.
4. **The AC2 evidence shape is present.** The quoted
   ``routing_resident_prefix`` sample line carries both ``slot_candidate=`` and
   ``id_slot_pinned=``, which is the field the pinning fix adds.
5. **The synthetic probe is named.** The deploy's probe requests are excluded
   from the window census, so the record has to name the session a later
   analyst must discount.

No network, no live log, no worklog database: the committed record is the input.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DOC = (
    REPO_ROOT / "docs" / "dev" / "residency-slot-ownership-deploy-2026-12-10.md"
)

#: The three fixes this deploy had to load, in full.
DEPLOYED_COMMITS = (
    "7e4a863deb08cf8ddb8d5781df0eaa341f394a90",  # LP-0MXHNBSR0001E88G
    "209360296d653e4eb75e02afeb15f94512208de3",  # LP-0MXHNB0N2002WBOT
    "25d036ccb75fa414189c031c84c695ddfdb8c228",  # LP-0MXHNBJYD008YTRO
)

#: Session the deploy probe used; its decisions are excluded from the census.
PROBE_SESSION = "LP-0MXI1CNZ7009SYNX-deploy-probe"

#: ``… 2026-12-10 20:59:41,638 - INFO - Proxy restart attribution: source=…``
ATTRIBUTION_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3}) - INFO - "
    r"Proxy restart attribution: source=(\S+) actor=(\S+) reason="
)

#: ``| Window start | `2026-12-10T21:00:00Z` |``
WINDOW_ROW_RE = re.compile(
    r"^\|\s*(Window start|Window end \(≥ 24 h\))\s*\|\s*`([^`]+)`\s*\|",
    re.MULTILINE,
)

#: ``| Proxy pid / start | `853824`, `…` |``
PROXY_PID_RE = re.compile(r"^\|\s*Proxy pid / start\s*\|\s*`(\d+)`", re.MULTILINE)

SAMPLE_LINE_PREFIX = "2026-12-10 21:00:37,134 - INFO - routing_resident_prefix "


def _doc() -> str:
    assert DEPLOY_DOC.is_file(), f"deploy record missing: {DEPLOY_DOC}"
    return DEPLOY_DOC.read_text(encoding="utf-8")


def _parse_iso(value: str) -> datetime:
    parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    return parsed.replace(tzinfo=UTC)


def _attribution_matches(text: str) -> list[re.Match[str]]:
    return list(ATTRIBUTION_RE.finditer(text))


def test_every_deployed_commit_is_named_in_full() -> None:
    text = _doc()
    missing = [sha for sha in DEPLOYED_COMMITS if sha not in text]
    assert not missing, f"deploy record does not name deployed commit(s): {missing}"


def test_the_record_states_exactly_one_attribution_instant() -> None:
    matches = _attribution_matches(_doc())
    assert len(matches) == 1, (
        "the deploy record must quote exactly one `Proxy restart attribution` "
        f"instant (the anchor); found {len(matches)}"
    )
    assert matches[0].group(3) == "manual"


def test_window_start_is_the_first_whole_minute_after_the_anchor() -> None:
    text = _doc()
    match = _attribution_matches(text)[0]
    anchor = datetime.strptime(
        f"{match.group(1)}", "%Y-%m-%d %H:%M:%S"
    ).replace(tzinfo=UTC)
    if match.group(2) != "000":
        anchor += timedelta(seconds=60 - anchor.second)

    rows = dict(WINDOW_ROW_RE.findall(text))
    assert "Window start" in rows, "deploy record has no `Window start` row"
    documented_start = _parse_iso(rows["Window start"])
    assert documented_start == anchor, (
        "window start must be the first whole minute at or after the restart "
        f"attribution instant {anchor.isoformat()}, not "
        f"{documented_start.isoformat()}"
    )


def test_window_end_is_exactly_24_hours_after_the_start() -> None:
    rows = dict(WINDOW_ROW_RE.findall(_doc()))
    end_key = "Window end (≥ 24 h)"
    assert end_key in rows, "deploy record has no `Window end` row"
    start = _parse_iso(rows["Window start"])
    end = _parse_iso(rows[end_key])
    assert end - start == timedelta(hours=24), (
        f"window must span ≥ 24 h, documented span is {end - start}"
    )


def test_provenance_names_the_serving_pid_on_the_anchor() -> None:
    text = _doc()
    pid_match = PROXY_PID_RE.search(text)
    assert pid_match is not None, "deploy record has no proxy pid row"
    pid = pid_match.group(1)
    assert re.search(rf"pid[= ]`?{pid}`?", text), (
        "the serving pid must appear as `pid <n>` / `pid=<n>` alongside its "
        "evidence, so the anchor can be traced in the live log"
    )


def test_ac2_sample_line_carries_both_required_fields() -> None:
    text = _doc()
    samples = [
        line
        for line in text.splitlines()
        if line.startswith(SAMPLE_LINE_PREFIX)
    ]
    assert samples, (
        "deploy record must quote a post-restart `routing_resident_prefix` line "
        f"beginning {SAMPLE_LINE_PREFIX!r}"
    )
    for line in samples:
        assert "slot_candidate=" in line, "AC2 sample line lacks `slot_candidate=`"
        assert "id_slot_pinned=" in line, "AC2 sample line lacks `id_slot_pinned=`"


def test_the_synthetic_probe_session_is_named_and_excluded() -> None:
    text = _doc()
    assert PROBE_SESSION in text, (
        "the deploy probe session must be named so the window census can "
        "discount its requests"
    )
    assert "excluded" in text.lower(), (
        "the record must state that the probe is excluded from the census"
    )
