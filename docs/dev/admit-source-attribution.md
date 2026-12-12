# Residency admits by ladder rung

LP-0MXKDLVCA008GFJ9. The 2026-12-11/12 window showed **93 % of admissions coming
from `session_slot`** — the rung that admits on *ownership only*
(`n_past_actual=none`, no measurement) — while the credited rungs built during
that work accounted for 86 of 1 316. This tool decides whether that is sound
local serving or unpriced GPU work.

## Usage

```bash
./scripts/attribute_admits_by_source.py              # since last restart
./scripts/attribute_admits_by_source.py --hours 6
./scripts/attribute_admits_by_source.py --json
```

## What it measures

Per rung: admits, **measured** dispatches attributable to it, reuse p50 and the
share above 0.5, and prefill-ETA evictions.

Reuse comes from `cache_ratio_basis=measured` dispatches only. The priced ratio
is a prediction; including it would let a guess be compared with a guess.

Attribution is **time ordered** per session with a 600 s lookback, because a
session-to-session join without ordering attributes events that happened *before*
an admission to it — the error that produced a false finding on 2026-12-11.

## Admit ≠ served

The metric that matters most is the one the admit rate hides: **an admission is a
decision, not a dispatch**. A decision repeats for every request of a session, and
an admit does not guarantee the request is served locally (it can be overridden,
queued out, or answered remotely).

Measured on 2026-12-12 (6 h): **955 admits across 31 sessions, 90 local
dispatches, 14 of 31 admitted sessions ever dispatched locally (45 %)**. So the
headline "44.7 % admit rate" describes *decision behaviour*, and roughly half of
admitted sessions were served locally at all. Any claim of the form "the proxy
now serves 45 % locally" needs the conversion rate quoted beside it.

## Verdict rules

- Below **30 measured dispatches** in the window the tool returns *undecidable*
  rather than comparing rungs on single-digit samples.
- Otherwise it names reading 1 (**benign** — ownership admits realise as much
  reuse as credited ones) or reading 2 (**unpriced risk** — they do not).

Current state: **undecidable**. Only 29 measured dispatches in 6 h, and none of
them attributable to a `session_slot` admit, so whether ownership-only admission
is sound is not yet measured. The conversion figure is the reliable output.
