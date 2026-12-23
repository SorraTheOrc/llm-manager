"""Pin the served llama-server slot to the slot the session owns (H3 fix).

LP-0MXHNBJYD008YTRO / parent LP-0MXHML0OJ0045WL6 AC2.

What these tests pin
--------------------

* **AC1 — pin only with ownership.** A main local dispatch whose admission
  holds a slot candidate forwards ``id_slot=<candidate>`` upstream; a dispatch
  with no candidate forwards the client body **byte-for-byte unchanged**.
* **AC2 — owning slot N measures slot N (also parent LP-0MXHML0OJ0045WL6 AC2).** A session whose registry binding is
  slot N is measured against slot N and is admitted on a *measured* ratio
  (``measurement=measured``), never ``unavailable:no_slot``.
* **AC3 — no ownership is still attributed.** A session with no binding keeps
  reporting ``measurement=unavailable:no_slot`` with the parent AC1 cause
  label (``no_slot_cause=…``) and ``id_slot_pinned=false``.
* **AC4 — fail-open and measurable.** A build that rejects ``id_slot``
  degrades to the unpinned dispatch after one non-generating retry (no
  user-visible error, a ``slot_pin_fallback`` line), and every decision line
  records ``id_slot_pinned=true|false``.
* **AC5 — the frozen regression population.** The committed fixture
  ``fixtures/residency_slot_pin_baseline_2026_12_10.jsonl`` reproduces the
  pre-change 13.6 % resident-admit share and shows the pinned path growing the
  measured-reuse population.

The dispatch tests drive the real ``proxy_to_local`` with a mocked upstream
(the same harness shape as ``test_dispatch_log_measurement_fields.py``) and
assert the bytes llama-server actually receives; the ladder tests stub only
the two documented residency sources (the ``/slots`` snapshot and the
in-process ownership registry).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import proxy.observability as observability
import proxy.provider as provider
import proxy.session as session_registry
import pytest

from proxy import slot_pin

FIXTURES = Path(__file__).parent / "fixtures"
BASELINE_FIXTURE = FIXTURES / "residency_slot_pin_baseline_2026_12_10.jsonl"

ENDPOINT = "http://192.168.0.199:8080"
POOL_SIZE = 2
MODEL = "Qwen"
SESSION = "slot-pin-session"
COLD_THRESHOLD = 25_000
MIN_RATIO = 0.5
ESTIMATED_TOKENS = 130_000


# ---------------------------------------------------------------------------
# Registry + snapshot plumbing (the two documented residency sources)
# ---------------------------------------------------------------------------

def _install_pool(
    *,
    owners: dict[tuple, str],
    slots: list[dict],
    age: float = 0.5,
    bind_age: float = 0.5,
) -> None:
    """Install the ownership registry and the cached ``/slots`` snapshot."""
    session_registry._slot_owners.clear()
    session_registry._slot_owners.update(owners)
    session_registry._slot_bound_at.clear()
    now = time.monotonic()
    for key in owners:
        session_registry._slot_bound_at[key] = now - bind_age
    session_registry._slot_pool_exhausted_state.clear()
    observability._last_slot_details_cache[:] = [dict(s) for s in slots]
    observability._last_slot_details_at = time.monotonic() - age


def _slot(slot_id: int, context_tokens: int | None, *, processing: bool = False) -> dict:
    return {
        "slot_id": slot_id,
        "is_processing": processing,
        "n_decoded": None,
        "context_tokens": context_tokens,
        # LP-0MXUAJQS60060IO4: the residency ladder measures the cached
        # prefix; the fixtures supply the same value as the resident prefix.
        "cached_prefix_tokens": context_tokens,
    }


@pytest.fixture(autouse=True)
def _reset_slot_state():
    def _clear() -> None:
        session_registry._slot_owners.clear()
        session_registry._slot_bound_at.clear()
        session_registry._slot_last_tenant.clear()
        session_registry._slot_pool_exhausted_state.clear()
        observability._last_slot_details_cache[:] = []
        observability._last_slot_details_at = 0.0

    _clear()
    yield
    _clear()


@pytest.fixture
def server_config(tmp_path):
    """The live slot-bookkeeping gate: pool size + a save path."""
    return {
        "session_slot_pool_size": POOL_SIZE,
        "session_slot_save_path": str(tmp_path / "slots"),
    }


def _decision_message(caplog) -> str:
    return next(
        r.getMessage()
        for r in caplog.records
        if "routing_resident_prefix" in r.getMessage()
    )


def _fields(message: str) -> dict[str, str]:
    return dict(re.findall(r"\b([a-z_]+)=(\S+)", message))


# ---------------------------------------------------------------------------
# AC1 — the pin is a copy on the body that goes upstream
# ---------------------------------------------------------------------------

class TestPinBody:
    def test_pin_is_added_to_a_copy(self):
        body = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}
        pinned = slot_pin.pin_body(body, 1)
        assert pinned is not None
        assert json.loads(pinned)["id_slot"] == 1
        # The parsed client payload is what the proxy records/stores: it must
        # never gain the internal key.
        assert "id_slot" not in body

    def test_non_mapping_body_is_never_touched(self):
        assert slot_pin.pin_body(None, 0) is None
        assert slot_pin.pin_body([], 0) is None
        assert slot_pin.pin_body({}, 0) is None
        assert slot_pin.pin_body("not json", 0) is None

    def test_client_supplied_pin_is_never_rewritten(self):
        body = {"model": MODEL, "id_slot": 0}
        assert slot_pin.pin_body(body, 1) is None
        assert body["id_slot"] == 0

    def test_invalid_slot_id_is_not_pinned(self):
        assert slot_pin.pin_body({"model": MODEL}, -1) is None
        assert slot_pin.pin_body({"model": MODEL}, True) is None  # bool, not int

    def test_plan_without_ownership_is_none(self):
        assert slot_pin.plan_pin(SESSION, {"model": MODEL}, b"{}") is None
        assert slot_pin.plan_pin("", {"model": MODEL}, b"{}") is None

    def test_plan_pins_the_owned_slot(self):
        _install_pool(owners={("", 1): SESSION}, slots=[_slot(0, 0), _slot(1, 10)])
        body = {"model": MODEL}
        pin = slot_pin.plan_pin(SESSION, body, b"raw-client-body")
        assert pin is not None
        assert pin.slot_id == 1
        assert json.loads(pin.body())["id_slot"] == 1
        # The unpinned body is the original bytes, unchanged.
        assert pin.unpinned_body == b"raw-client-body"


class TestRegistryLookup:
    def test_lookup_never_assigns(self):
        """``pinned_slot_id`` is read-only: a pool with no binding stays empty."""
        assert slot_pin.pinned_slot_id(SESSION) is None
        assert session_registry._slot_owners == {}

    def test_endpoint_scope_prefers_the_request_endpoint(self):
        _install_pool(
            owners={(ENDPOINT, 1): SESSION, ("", 0): "someone-else"},
            slots=[_slot(0, 0), _slot(1, 0)],
        )
        assert slot_pin.pinned_slot_id(SESSION, endpoint=ENDPOINT) == 1
        # Legacy single-server keys use the empty endpoint; the whole-registry
        # fallback keeps them working when the router resolved a URL.
        assert slot_pin.pinned_slot_id("someone-else", endpoint=ENDPOINT) == 0

    def test_rollback_switch_disables_the_lookup(self):
        _install_pool(owners={("", 0): SESSION}, slots=[_slot(0, 10), _slot(1, 0)])
        assert slot_pin.pinned_slot_id(SESSION) == 0
        assert (
            slot_pin.pinned_slot_id(
                SESSION, server_config={"local_slot_pin_enabled": False}
            )
            is None
        )

    @pytest.mark.parametrize(
        "value, expected",
        [
            (True, True),
            ("true", True),
            ("on", True),
            (1, True),
            (False, False),
            ("false", False),
            ("0", False),
            ("off", False),
            (0, False),
            ("nonsense", True),  # malformed keeps the shipped default
            (object(), True),
        ],
    )
    def test_rollback_switch_resolution(self, value, expected):
        assert (
            slot_pin.slot_pin_enabled({"local_slot_pin_enabled": value}) is expected
        )


class TestRejectionDetection:
    @pytest.mark.parametrize(
        "status, message, expected",
        [
            (400, '{"error":{"message":"id_slot is out of range"}}', True),
            (400, b'{"error":"invalid slot id"}', True),
            (422, "slot out of range", True),
            (404, "no such slot", True),
            # A genuine bad request keeps its existing behaviour.
            (400, '{"error":"the prompt is too long for the slot context"}', False),
            (500, "id_slot is out of range", False),  # 5xx is a backend failure
            (200, "id_slot", False),
            (None, "id_slot", False),
            (400, None, False),
        ],
    )
    def test_rejection_markers(self, status, message, expected):
        assert slot_pin.is_slot_pin_rejection(status, message) is expected

    def test_degrade_is_one_way_and_logged_once(self, caplog):
        pin = slot_pin.SlotPin(
            slot_id=1, pinned_body=b'{"id_slot": 1}', unpinned_body=b"{}"
        )
        assert pin.can_degrade() is True
        with caplog.at_level(logging.INFO, logger="llama-proxy"):
            assert pin.degrade(400, session_id=SESSION, endpoint=ENDPOINT) is True
            assert pin.degrade(400, session_id=SESSION, endpoint=ENDPOINT) is False
        assert pin.body() == b"{}"
        assert pin.can_degrade() is False
        lines = [
            r.getMessage()
            for r in caplog.records
            if r.getMessage().startswith("slot_pin_fallback")
        ]
        assert len(lines) == 1
        assert "slot=1" in lines[0]
        assert "status=400" in lines[0]
        assert "reason=upstream_rejected" in lines[0]


# ---------------------------------------------------------------------------
# AC2 / AC3 — the ladder measures the owned slot and labels the two cases
# ---------------------------------------------------------------------------

def _decide(
    session_id: str,
    server_config: dict,
    *,
    estimated_tokens: int = ESTIMATED_TOKENS,
) -> tuple[bool, str | None]:
    return provider._should_skip_local(
        MODEL,
        session_id,
        {"messages": []},
        COLD_THRESHOLD,
        estimated_tokens=estimated_tokens,
        resident_prefix_min_ratio=MIN_RATIO,
        endpoint=ENDPOINT,
        server_config=server_config,
    )


def test_owned_slot_is_measured_and_admitted(caplog, server_config):
    """AC2: owning slot 1 measures slot 1 and admits on that measured ratio."""
    _install_pool(
        owners={(ENDPOINT, 1): SESSION},
        slots=[_slot(0, 0), _slot(1, ESTIMATED_TOKENS)],
    )
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, reason = _decide(SESSION, server_config)

    assert (skip, reason) == (False, None)
    fields = _fields(_decision_message(caplog))
    assert fields["measurement"] == provider.MEASUREMENT_MEASURED
    assert fields["slot_owner_session"] == SESSION
    assert fields["slot_candidate"] == "1"
    assert fields["n_past_actual"] == str(ESTIMATED_TOKENS)
    # AC4: the decision line says the dispatch will pin the owned slot.
    assert fields["id_slot_pinned"] == "true"


def test_session_without_ownership_reports_no_slot_with_its_cause(
    caplog, server_config
):
    """AC3: no ownership ⇒ ``unavailable:no_slot`` + the parent AC1 cause."""
    _install_pool(
        owners={(ENDPOINT, 0): "holder-a", (ENDPOINT, 1): "holder-b"},
        slots=[_slot(0, ESTIMATED_TOKENS), _slot(1, 0)],
    )
    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        skip, reason = _decide("newcomer", server_config)

    assert skip is True
    fields = _fields(_decision_message(caplog))
    assert fields["measurement"] == provider.MEASUREMENT_UNAVAILABLE_NO_SLOT
    assert fields["no_slot_cause"] == provider.NO_SLOT_CAUSE_POOL_EXHAUSTED
    assert fields["id_slot_pinned"] == "false"


# ---------------------------------------------------------------------------
# AC1 / AC4 — what llama-server actually receives (real dispatch, mocked HTTP)
# ---------------------------------------------------------------------------

class _MockStreamResponse:
    def __init__(self, chunks: list[str], status: int = 200, body: bytes = b"",
                 content_type: str = "text/event-stream"):
        self.chunks = chunks
        self.status = status
        self._body = body
        self._read = False
        self.status_code = status
        self.headers = {"content-type": content_type}

    async def aread(self) -> bytes:
        self._read = True
        return self._body

    async def aiter_bytes(self) -> AsyncGenerator[bytes, None]:
        for chunk in self.chunks:
            yield chunk.encode("utf-8")

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None


class _MockStreamContext:
    def __init__(self, response: _MockStreamResponse):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *exc):
        return None


class _MockBufferedResponse:
    def __init__(self, status: int, content: bytes):
        self.status_code = status
        self.content = content
        self.headers = {"content-type": "application/json"}

    def json(self):
        return json.loads(self.content)


class _MockClient:
    """Records the exact bytes each upstream attempt receives."""

    def __init__(self, stream_responses=None, buffered_responses=None):
        self.contents: list[bytes] = []
        self._streams = list(stream_responses or [])
        self._buffered = list(buffered_responses or [])

    def stream(self, method: str, url: str, headers=None, content: bytes = b""):
        self.contents.append(content)
        return _MockStreamContext(self._streams.pop(0))

    async def post(self, url: str, headers=None, content: bytes = b""):
        self.contents.append(content)
        # The proxy may re-send after an empty response; keep the last one
        # available so the mock never runs out (the retry is not under test).
        if len(self._buffered) > 1:
            return self._buffered.pop(0)
        return self._buffered[0]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def aclose(self):
        pass


def _sse_chunks() -> list[str]:
    payload = json.dumps({"choices": [{"index": 0, "delta": {"content": "hello"}}]})
    final = json.dumps(
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    )
    return [f"data: {payload}\n\n", f"data: {final}\n\n", "data: [DONE]\n\n"]


@pytest.fixture(autouse=True)
def _server_state(monkeypatch):
    _install_server_state(monkeypatch)


def _install_server_state(monkeypatch):
    """(Re)install the minimal local-dispatch server state and a fresh session."""
    from proxy import server as srv_module

    config = {
        "server": {
            "llama_router_mode": False,
            "llama_server_port": 8080,
        }
    }
    monkeypatch.setattr(srv_module, "config", config)
    monkeypatch.setattr(srv_module, "llama_process", MagicMock())
    srv_module.llama_process.poll.return_value = None
    monkeypatch.setattr(srv_module, "backend_ready", True)
    monkeypatch.setattr(srv_module, "current_model", MODEL)
    monkeypatch.setattr(srv_module, "active_queries", 0)
    monkeypatch.setattr(srv_module, "local_active_queries", 0)
    monkeypatch.setattr(srv_module, "local_generating_queries", 0)
    monkeypatch.setattr(srv_module, "local_prefill_in_flight", {})
    monkeypatch.setattr(srv_module, "local_dispatch_records", {})
    monkeypatch.setattr(srv_module, "active_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv_module, "local_active_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv_module, "local_generating_queries_lock", asyncio.Lock())
    monkeypatch.setattr(srv_module, "local_prefill_in_flight_lock", asyncio.Lock())
    monkeypatch.setattr(srv_module, "local_dispatch_records_lock", asyncio.Lock())
    monkeypatch.setattr(srv_module, "local_generating_sessions", set())

    mock_sm = MagicMock()
    from proxy.session_manager import Session

    mock_session = MagicMock(spec=Session)
    mock_session.session_id = SESSION
    mock_session.message_count = 0
    mock_session.restore_confirmed = False
    mock_session.messages = []
    mock_session.invalidated = False
    mock_sm.get_or_create = AsyncMock(return_value=(mock_session, True))
    mock_sm.get = AsyncMock(return_value=mock_session)
    monkeypatch.setattr(srv_module, "session_manager", mock_sm)


def _body(stream: bool) -> bytes:
    return json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": stream,
        }
    ).encode("utf-8")


async def _drive(client: _MockClient, *, stream: bool = True):
    from fastapi import Request as FastAPIRequest
    from proxy.router import proxy_to_local

    body = _body(stream)
    request = MagicMock(spec=FastAPIRequest)
    request.method = "POST"
    request.url = type("U", (), {"path": "/v1/chat/completions"})()
    request.headers = {"content-type": "application/json"}
    request._body = body

    async def _body_fn():
        return body

    request.body = _body_fn
    request.state = MagicMock()

    with patch("proxy.router.httpx.AsyncClient", return_value=client):
        response = await proxy_to_local(request, "v1/chat/completions")
        if stream and hasattr(response, "body_iterator"):
            async for _ in response.body_iterator:
                pass
    return response


@pytest.mark.asyncio
async def test_streaming_dispatch_pins_the_owned_slot():
    """AC1: the upstream body carries ``id_slot`` for the owned candidate."""
    _install_pool(owners={("", 1): SESSION}, slots=[_slot(0, 0), _slot(1, 0)])
    client = _MockClient(stream_responses=[_MockStreamResponse(_sse_chunks())])

    response = await _drive(client)

    assert response.status_code == 200
    assert len(client.contents) == 1
    assert json.loads(client.contents[0])["id_slot"] == 1
    # The client-visible payload (what the proxy records) keeps no internal key.
    assert json.loads(client.contents[0])["messages"][0]["content"] == "hello"


@pytest.mark.asyncio
async def test_no_ownership_forwards_the_body_byte_for_byte(monkeypatch):
    """AC1: with no candidate the request body is unchanged, byte for byte.

    The comparator is the same dispatch with the pin rolled back: the proxy's
    own body rewrites (session delta, ``stream_options``, ``return_progress``)
    are unrelated to slot affinity, so the two dispatches must send identical
    bytes.
    """
    from proxy import server as srv_module

    _install_pool(owners={}, slots=[_slot(0, 0), _slot(1, 0)])
    srv_module.config["server"]["local_slot_pin_enabled"] = 0
    reference = _MockClient(stream_responses=[_MockStreamResponse(_sse_chunks())])
    await _drive(reference)

    _install_server_state(monkeypatch)
    _install_pool(owners={}, slots=[_slot(0, 0), _slot(1, 0)])
    client = _MockClient(stream_responses=[_MockStreamResponse(_sse_chunks())])
    await _drive(client)

    assert client.contents == reference.contents
    assert "id_slot" not in json.loads(client.contents[0])


def _buffered_ok() -> _MockBufferedResponse:
    return _MockBufferedResponse(
        200, json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
    )


@pytest.mark.asyncio
async def test_non_streaming_dispatch_pins_the_owned_slot():
    _install_pool(owners={("", 0): SESSION}, slots=[_slot(0, 0), _slot(1, 0)])
    client = _MockClient(buffered_responses=[_buffered_ok()])

    response = await _drive(client, stream=False)

    assert response.status_code == 200
    assert json.loads(client.contents[0])["id_slot"] == 0


@pytest.mark.asyncio
async def test_rejected_pin_degrades_to_an_unpinned_stream(caplog):
    """AC4: a rejected ``id_slot`` degrades silently to the unpinned body."""
    _install_pool(owners={("", 1): SESSION}, slots=[_slot(0, 0), _slot(1, 0)])
    rejection = _MockStreamResponse(
        [],
        status=400,
        body=b'{"error":{"message":"id_slot is out of range"}}',
        content_type="application/json",
    )
    client = _MockClient(
        stream_responses=[rejection, _MockStreamResponse(_sse_chunks())]
    )

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        response = await _drive(client)

    assert response.status_code == 200, "the client never sees the pin failure"
    assert len(client.contents) == 2
    assert json.loads(client.contents[0])["id_slot"] == 1
    assert "id_slot" not in json.loads(client.contents[1])
    lines = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("slot_pin_fallback")
    ]
    assert len(lines) == 1
    assert "status=400" in lines[0]


@pytest.mark.asyncio
async def test_rejected_pin_degrades_to_an_unpinned_buffered_request(caplog):
    _install_pool(owners={("", 0): SESSION}, slots=[_slot(0, 0), _slot(1, 0)])
    client = _MockClient(
        buffered_responses=[
            _MockBufferedResponse(
                422, b'{"error":{"message":"no such slot: 0"}}'
            ),
            _buffered_ok(),
        ]
    )

    with caplog.at_level(logging.INFO, logger="llama-proxy"):
        response = await _drive(client, stream=False)

    assert response.status_code == 200
    # The first attempt is pinned; the rejection degrades every later attempt
    # (the non-streaming path re-sends via its empty-response retry, an
    # existing behaviour unrelated to the pin).
    assert json.loads(client.contents[0])["id_slot"] == 0
    assert len(client.contents) >= 2
    assert all(
        "id_slot" not in json.loads(content) for content in client.contents[1:]
    )
    assert any(
        r.getMessage().startswith("slot_pin_fallback") for r in caplog.records
    )


@pytest.mark.asyncio
async def test_rollback_restores_the_unpinned_dispatch(monkeypatch):
    """AC4: ``local_slot_pin_enabled: 0`` restores the pre-change body."""
    from proxy import server as srv_module

    # Reference body: an owned slot with pinning enabled carries ``id_slot``.
    _install_pool(owners={("", 1): SESSION}, slots=[_slot(0, 0), _slot(1, 0)])
    pinned_client = _MockClient(
        stream_responses=[_MockStreamResponse(_sse_chunks())]
    )
    await _drive(pinned_client)
    assert json.loads(pinned_client.contents[0])["id_slot"] == 1

    # Same ownership, pin rolled back: no ``id_slot`` at all.
    _install_server_state(monkeypatch)
    srv_module.config["server"]["local_slot_pin_enabled"] = 0
    _install_pool(owners={("", 1): SESSION}, slots=[_slot(0, 0), _slot(1, 0)])
    client = _MockClient(stream_responses=[_MockStreamResponse(_sse_chunks())])
    await _drive(client)

    assert "id_slot" not in json.loads(client.contents[0])


# ---------------------------------------------------------------------------
# AC5 — the frozen pre-change population, replayed with and without the pin
# ---------------------------------------------------------------------------

def _load_baseline() -> tuple[dict, list[dict]]:
    meta = None
    rows: list[dict] = []
    with BASELINE_FIXTURE.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "_meta" in record:
                meta = record["_meta"]
            else:
                rows.append(record)
    assert meta is not None, "the frozen fixture must document its provenance"
    return meta, rows


def _replay_row(row: dict, *, pinned: bool) -> tuple[bool, str | None]:
    """Replay one frozen decision through the shipped ladder.

    Pre-change the measured prefix is what the *unpinned* dispatch observed
    (the fixture's ``measured_prefix_pre_change`` column); pinned it is the
    owned slot's held prefix (``owned_prefix_tokens``), which is the slot the
    session owns now that the dispatch asks for it.
    """
    owned = row.get("owned_slot")
    if owned is None:
        # No ownership at all: both slots are held by other sessions.
        _install_pool(
            owners={(ENDPOINT, 0): "holder-a", (ENDPOINT, 1): "holder-b"},
            slots=[_slot(0, ESTIMATED_TOKENS), _slot(1, ESTIMATED_TOKENS)],
        )
    else:
        prefix = (
            row["owned_prefix_tokens"]
            if pinned
            else row["measured_prefix_pre_change"]
        )
        _install_pool(
            owners={(ENDPOINT, owned): row["session"]},
            slots=[_slot(sid, prefix if sid == owned else 0) for sid in (0, 1)],
        )
    return _decide(
        row["session"],
        _server_config_for_row(),
        estimated_tokens=row["estimated_tokens"],
    )


def _server_config_for_row() -> dict:
    return {"session_slot_pool_size": POOL_SIZE, "session_slot_save_path": "/tmp/x"}


def _replay(rows: list[dict], *, pinned: bool):
    admits = 0
    measured_reuse = 0
    for row in rows:
        skip, _reason = _replay_row(row, pinned=pinned)
        if row.get("owned_slot") is not None:
            prefix = (
                row["owned_prefix_tokens"]
                if pinned
                else row["measured_prefix_pre_change"]
            )
            if prefix and prefix > 0:
                measured_reuse += 1
        if not skip:
            admits += 1
    return admits, measured_reuse


def test_frozen_population_reproduces_the_pre_change_share():
    """AC5: the frozen fixture reproduces the 13.6 % resident-admit share."""
    meta, rows = _load_baseline()
    admits, measured_reuse = _replay(rows, pinned=False)

    assert meta["pre_change_census"]["decisions"] == 1_596
    assert meta["pre_change_census"]["resident_admits"] == 217
    assert meta["pre_change_census"]["resident_admit_share"] == 0.136
    # 3 of 22 rows = 13.64 % ≈ the frozen 217/1,596 = 13.60 %.
    assert admits == 3
    assert round(admits / len(rows), 3) == 0.136
    assert measured_reuse == 3


def test_pinning_grows_the_measured_reuse_population():
    """AC5: the pinned path measures the owned slot and admits the population."""
    _meta, rows = _load_baseline()
    pre_admits, pre_measured = _replay(rows, pinned=False)
    pinned_admits, pinned_measured = _replay(rows, pinned=True)

    assert pinned_admits > pre_admits
    assert pinned_measured > pre_measured
    # Every row whose owned slot holds at least half the prompt is measured and
    # admitted; the genuinely cold owned slots and the no-ownership rows stay
    # refusals (the pin never fabricates a measurement).
    assert pinned_admits == 16
    assert pinned_measured == 19
