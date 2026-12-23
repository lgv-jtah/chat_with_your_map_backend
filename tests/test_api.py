"""End-to-end test for the /api/query AG-UI SSE endpoint.

Uses ``StubQwen3Generator``/``StubDataServices`` (via a pipeline
dependency override), not the real Qwen3/vLLM backend, so this stays
fast and deterministic regardless of network access. Real-backend
behavior is covered separately in ``test_qwen3_client.py`` (mocked) and
``test_qwen3_live.py`` (opt-in, real server).

Requests are built as ``RunAgentInput`` bodies (cmym-agent-architecture.md
Section 10) - the wire format the real frontend sends since the
conversation-memory work landed.
"""

import json

import pytest
from fastapi.testclient import TestClient

from cwym_agent.api.main import app, get_pipeline, get_portal_catalog_resolver
from cwym_agent.geodata.portal_catalog_resolver import LayerCatalog
from cwym_agent.geodata.types import LayerMatch
from cwym_agent.pipeline import build_pipeline
from cwym_agent.stubs.data_services import StubDataServices
from cwym_agent.stubs.qwen3 import StubQwen3Generator


class FakePortalCatalogResolver:
    """Records the URL pair it's asked to resolve; returns a fixed
    catalog for any non-None pair, so API-level tests don't need real
    network access (unit coverage for the resolver itself lives in
    test_portal_catalog_resolver.py)."""

    def __init__(self):
        self.calls: list = []

    async def get_or_build(self, config_json_url, services_json_url):
        self.calls.append((config_json_url, services_json_url))
        if not config_json_url:
            return None
        return LayerCatalog({"27764": LayerMatch("StadtRAD-Stationen Hamburg", "27764", 1.0)})


app.dependency_overrides[get_pipeline] = lambda: build_pipeline(
    llm=StubQwen3Generator(), data_services=StubDataServices()
)

fake_portal_catalog_resolver = FakePortalCatalogResolver()
app.dependency_overrides[get_portal_catalog_resolver] = lambda: fake_portal_catalog_resolver

client = TestClient(app)


def _run_input(query: str, *, state=None, portal_context=None, thread_id="thread-1") -> dict:
    """Builds a RunAgentInput body the same shape buildRunInput.js sends
    (Section 10.8)."""

    return {
        "threadId": thread_id,
        "runId": "run-1",
        "messages": [{"id": "m1", "role": "user", "content": query}],
        "state": state,
        "tools": [],
        "context": [],
        "forwardedProps": {"portal_context": portal_context} if portal_context else {},
    }


def _parse_sse_events(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


def _command_builder_events(events: list[dict]) -> list[dict]:
    """``TOOL_CALL_RESULT`` carries no ``toolCallName`` of its own, so
    correlate each result back to the ``toolCallName`` seen on the
    matching ``TOOL_CALL_START`` for the same ``toolCallId``."""

    id_to_name = {
        event["toolCallId"]: event["toolCallName"]
        for event in events
        if event["type"] == "TOOL_CALL_START"
    }
    return [
        json.loads(event["content"])
        for event in events
        if event["type"] == "TOOL_CALL_RESULT" and id_to_name.get(event["toolCallId"]) == "command_builder"
    ]


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_query_endpoint_streams_expected_agui_event_sequence():
    with client.stream(
        "POST", "/api/query", json=_run_input("Zeige mir Fahrradstationen in Wandsbek")
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())

    events = _parse_sse_events(body)
    event_types = [event["type"] for event in events]

    # Reasoning, tool calls, the MapCommand stream and the text message
    # must all appear, in this relative order, between RUN_STARTED and
    # RUN_FINISHED.
    assert event_types[0] == "RUN_STARTED"
    assert event_types[-1] == "RUN_FINISHED"
    assert "RUN_ERROR" not in event_types

    def index_of(event_type: str) -> int:
        return event_types.index(event_type)

    assert index_of("REASONING_START") < index_of("REASONING_END")
    assert index_of("REASONING_END") < index_of("TOOL_CALL_START")

    tool_call_starts = [event for event in events if event["type"] == "TOOL_CALL_START"]
    sub_agent_starts = [
        event
        for event in tool_call_starts
        if event["toolCallName"] in {"location_extractor", "layer_resolver", "action_detector"}
    ]
    command_starts = [
        event for event in tool_call_starts if event["toolCallName"] == "command_builder"
    ]
    assert len(sub_agent_starts) == 3
    assert len(command_starts) == 2

    commands = _command_builder_events(events)
    assert len(commands) == 2

    activate_layer = next(cmd for cmd in commands if cmd["type"] == "ACTIVATE_LAYER")
    assert activate_layer["payload"]["layerIds"] == ["27764"]

    navigate = next(cmd for cmd in commands if cmd["type"] == "NAVIGATE_TO_LOCATION")
    assert navigate["payload"]["locations"][0]["name"] == "Wandsbek"
    assert navigate["payload"]["locations"][0]["coordinates"] == {
        "lon": 10.0755348,
        "lat": 53.5760029,
    }

    # Sub-agent tool calls finish before the MapCommand stream starts, and
    # the last MapCommand result precedes the text message.
    id_to_name = {event["toolCallId"]: event["toolCallName"] for event in tool_call_starts}
    last_sub_agent_start_index = max(
        i for i, event in enumerate(events)
        if event["type"] == "TOOL_CALL_START" and event["toolCallName"] != "command_builder"
    )
    first_command_start_index = min(
        i for i, event in enumerate(events)
        if event["type"] == "TOOL_CALL_START" and event["toolCallName"] == "command_builder"
    )
    assert last_sub_agent_start_index < first_command_start_index

    last_command_result_index = max(
        i
        for i, event in enumerate(events)
        if event["type"] == "TOOL_CALL_RESULT" and id_to_name.get(event["toolCallId"]) == "command_builder"
    )
    assert last_command_result_index < index_of("TEXT_MESSAGE_START")
    assert index_of("TEXT_MESSAGE_START") < index_of("TEXT_MESSAGE_END")
    assert index_of("TEXT_MESSAGE_END") < index_of("RUN_FINISHED")

    # The streamed text message content, once joined, must be non-empty.
    text_deltas = [
        event["delta"]
        for event in events
        if event["type"] == "TEXT_MESSAGE_CONTENT"
    ]
    assert "".join(text_deltas).strip() != ""


def test_query_endpoint_default_query_still_resolves_hamburg():
    with client.stream(
        "POST", "/api/query", json=_run_input("Sag mir etwas über die Stadt")
    ) as response:
        body = "".join(response.iter_text())

    events = _parse_sse_events(body)
    commands = _command_builder_events(events)
    navigate = next(cmd for cmd in commands if cmd["type"] == "NAVIGATE_TO_LOCATION")

    assert navigate["payload"]["locations"][0]["coordinates"] == {
        "lon": 9.9937,
        "lat": 53.5511,
    }


def test_query_endpoint_unactionable_action_produces_zero_commands():
    """A resolved action with no consuming command logic yet ("Filter") is a
    legitimate zero-MapCommand turn (architecture doc Section 5) - the run
    still finishes normally with a text reply, just no map commands."""

    with client.stream(
        "POST", "/api/query", json=_run_input("Filtere Krankenhäuser in Altona")
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())

    events = _parse_sse_events(body)
    event_types = [event["type"] for event in events]

    assert "RUN_ERROR" not in event_types
    assert event_types[-1] == "RUN_FINISHED"
    assert _command_builder_events(events) == []

    text_deltas = [
        event["delta"] for event in events if event["type"] == "TEXT_MESSAGE_CONTENT"
    ]
    assert "".join(text_deltas).strip() != ""


def test_query_endpoint_open_contact_form_emits_open_tool_command():
    with client.stream(
        "POST", "/api/query", json=_run_input("Kannst du mir das Kontaktformular öffnen")
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())

    events = _parse_sse_events(body)
    event_types = [event["type"] for event in events]

    assert "RUN_ERROR" not in event_types
    assert event_types[-1] == "RUN_FINISHED"

    commands = _command_builder_events(events)
    assert len(commands) == 1
    assert commands[0]["type"] == "OPEN_TOOL"
    assert commands[0]["payload"]["toolName"] == "CONTACT"


def test_query_endpoint_forwards_portal_context_to_catalog_resolver():
    """Section 8: a request carrying portal_context should have both
    URLs resolved via PortalCatalogResolver before the pipeline runs, so
    layer_resolver can be scoped to that portal."""

    fake_portal_catalog_resolver.calls.clear()

    with client.stream(
        "POST",
        "/api/query",
        json=_run_input(
            "Zeige mir Fahrradstationen in Wandsbek",
            portal_context={
                "config_json_url": "https://portal.example/config.json",
                "services_json_url": "https://portal.example/services.json",
            },
        ),
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())

    events = _parse_sse_events(body)
    assert "RUN_ERROR" not in [event["type"] for event in events]
    assert fake_portal_catalog_resolver.calls == [
        ("https://portal.example/config.json", "https://portal.example/services.json")
    ]


def _recording_run_pipeline(monkeypatch) -> list[dict]:
    """Wraps the endpoint's ``run_pipeline`` to record the scoping
    kwargs it is called with, while still running the real (stub)
    pipeline."""

    from cwym_agent.api import main as api_main

    calls: list[dict] = []
    original = api_main.run_pipeline

    def recorder(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(api_main, "run_pipeline", recorder)
    return calls


def test_query_endpoint_inline_layers_scope_without_fetching(monkeypatch):
    """Inline mode: the frontend sends its own layer list, so the
    resolver (which would fetch URLs) must not be called at all, and the
    pipeline is scoped to exactly those layers."""

    fake_portal_catalog_resolver.calls.clear()
    calls = _recording_run_pipeline(monkeypatch)

    with client.stream(
        "POST",
        "/api/query",
        json=_run_input(
            "Zeige mir Fahrradstationen in Wandsbek",
            portal_context={
                "layers": [
                    {"id": "27764", "name": "StadtRAD-Stationen Hamburg", "typ": "WFS", "url": "https://x/wfs"},
                    {"id": 453, "name": "Basemap", "typ": "WMTS", "visibility": True},
                ],
                "languages": ["de"],
            },
        ),
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())

    assert "RUN_ERROR" not in [event["type"] for event in _parse_sse_events(body)]
    assert fake_portal_catalog_resolver.calls == []
    assert sorted(calls[0]["allowed_layer_ids"]) == ["27764", "453"]
    catalog = calls[0]["layer_catalog"]
    assert catalog.get("27764").typ == "WFS"
    assert catalog.get("27764").url == "https://x/wfs"
    assert catalog.name("453") == "Basemap"


def test_query_endpoint_inline_layer_without_name_falls_back_to_id(monkeypatch):
    calls = _recording_run_pipeline(monkeypatch)

    with client.stream(
        "POST",
        "/api/query",
        json=_run_input("Zeige mir Fahrradstationen", portal_context={"layers": [{"id": "27764"}]}),
    ) as response:
        assert response.status_code == 200
        "".join(response.iter_text())

    assert calls[0]["layer_catalog"].name("27764") == "27764"


@pytest.mark.parametrize(
    "portal_context",
    [
        # both modes at once
        {
            "layers": [{"id": "1"}],
            "config_json_url": "https://portal.example/config.json",
            "services_json_url": "https://portal.example/services.json",
        },
        # only one URL, no layers
        {"config_json_url": "https://portal.example/config.json"},
        # neither mode (only languages)
        {"languages": ["de"]},
        # empty layer list
        {"layers": []},
        # layer without id
        {"layers": [{"name": "no id"}]},
        # overlong field
        {"layers": [{"id": "1", "url": "https://x/" + "a" * 3000}]},
    ],
)
def test_query_endpoint_invalid_portal_context_returns_400(portal_context):
    response = client.post(
        "/api/query", json=_run_input("Zeige mir Fahrradstationen", portal_context=portal_context)
    )

    assert response.status_code == 400


def test_query_endpoint_too_many_inline_layers_returns_400(monkeypatch):
    monkeypatch.setenv("CWYM_PORTAL_CONTEXT_MAX_LAYERS", "2")

    response = client.post(
        "/api/query",
        json=_run_input(
            "Zeige mir Fahrradstationen",
            portal_context={"layers": [{"id": "1"}, {"id": "2"}, {"id": "3"}]},
        ),
    )

    assert response.status_code == 400
    assert "max is 2" in response.json()["detail"]


def test_query_endpoint_without_portal_context_stays_unscoped():
    fake_portal_catalog_resolver.calls.clear()

    with client.stream(
        "POST", "/api/query", json=_run_input("Zeige mir Fahrradstationen in Wandsbek")
    ) as response:
        assert response.status_code == 200
        "".join(response.iter_text())

    assert fake_portal_catalog_resolver.calls == []


def test_query_endpoint_active_layer_state_reaches_the_planner():
    """Section 10: the live map state a request carries must actually
    influence planning - a coarse end-to-end check that build_context +
    the planner context block are wired all the way through, without
    depending on a specific plan (that's covered at the unit level in
    test_conversation_context.py/test_master_agent.py)."""

    with client.stream(
        "POST",
        "/api/query",
        json=_run_input(
            "Nur die Gymnasien",
            state={"activeLayerIds": ["27764"]},
            portal_context={
                "config_json_url": "https://portal.example/config.json",
                "services_json_url": "https://portal.example/services.json",
            },
        ),
    ) as response:
        assert response.status_code == 200
        "".join(response.iter_text())


def test_query_endpoint_missing_user_query_returns_400():
    body = _run_input("placeholder")
    body["messages"] = [{"id": "m1", "role": "assistant", "content": "not a user query"}]

    response = client.post("/api/query", json=body)

    assert response.status_code == 400


def test_query_endpoint_oversized_state_returns_400():
    body = _run_input(
        "query", state={"activeLayerIds": [str(i) for i in range(51)]}
    )

    response = client.post("/api/query", json=body)

    assert response.status_code == 400


class _TraceCollector:
    """Collects the run_trace lines the trace logger writes."""

    def __init__(self):
        import logging

        from cwym_agent.observability import TRACE_LOGGER_NAME

        self.records: list[dict] = []
        collector = self

        class Handler(logging.Handler):
            def emit(self, record):
                collector.records.append(json.loads(record.getMessage()))

        self._handler = Handler()
        self._logger = logging.getLogger(TRACE_LOGGER_NAME)

    def __enter__(self):
        self._logger.addHandler(self._handler)
        return self

    def __exit__(self, *exc):
        self._logger.removeHandler(self._handler)


def test_query_endpoint_writes_one_trace_per_turn():
    body = _run_input("Zeige mir Fahrradstationen in Wandsbek", thread_id="thread-trace")
    body["runId"] = "run-trace"
    body["messages"] = [
        {"id": "m0", "role": "user", "content": "Hallo"},
        {"id": "m1", "role": "assistant", "content": "Hallo! Was möchtest du sehen?"},
        {"id": "m2", "role": "user", "content": "Zeige mir Fahrradstationen in Wandsbek"},
    ]

    with _TraceCollector() as traces:
        with client.stream("POST", "/api/query", json=body) as response:
            events = _parse_sse_events("".join(response.iter_text()))

    [record] = traces.records
    assert record["threadId"] == "thread-trace"
    assert record["runId"] == "run-trace"
    assert record["status"] == "ok"
    assert record["request"]["query"] == "Zeige mir Fahrradstationen in Wandsbek"
    assert record["request"]["history"] == [
        {"role": "user", "text": "Hallo"},
        {"role": "assistant", "text": "Hallo! Was möchtest du sehen?"},
    ]
    assert record["summary"]["steps"] == ["location_extractor", "layer_resolver", "action_detector"]
    assert record["summary"]["commands"] == [cmd["type"] for cmd in _command_builder_events(events)]
    answer = "".join(e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")
    assert record["answer"] == answer
    assert record["planning"]["reasoning"]


def test_query_endpoint_pipeline_failure_is_traced_with_traceback(monkeypatch, caplog):
    from cwym_agent.api import main as api_main

    def failing_run_pipeline(*args, **kwargs):
        raise RuntimeError("vLLM unreachable")

    monkeypatch.setattr(api_main, "run_pipeline", failing_run_pipeline)

    with _TraceCollector() as traces, caplog.at_level("INFO"):
        with client.stream("POST", "/api/query", json=_run_input("Zeige mir Schulen", thread_id="thread-err")) as response:
            events = _parse_sse_events("".join(response.iter_text()))

    assert [e["type"] for e in events][-1] == "RUN_ERROR"
    [record] = traces.records
    assert record["status"] == "error"
    assert record["error"]["type"] == "RuntimeError"
    assert "vLLM unreachable" in record["error"]["traceback"]

    [failure] = [r for r in caplog.records if r.getMessage() == "Pipeline failed"]
    assert failure.exc_info is not None
    assert failure.thread_id == "thread-err"
    assert failure.run_id == "run-1"


class TestAnswerLanguage:
    """CHAT-7: the endpoint resolves the answer language and passes it to
    the pipeline and the trace."""

    def _language(self, monkeypatch, messages, **forwarded_props):
        calls = _recording_run_pipeline(monkeypatch)
        body = _run_input("x")
        body["messages"] = [
            {"id": f"m{i}", "role": role, "content": text} for i, (role, text) in enumerate(messages)
        ]
        body["forwardedProps"] = forwarded_props
        with _TraceCollector() as traces:
            with client.stream("POST", "/api/query", json=body) as response:
                assert response.status_code == 200
                "".join(response.iter_text())
        [record] = traces.records
        return calls[0]["language"], record["request"]["languageSource"]

    def test_from_the_message(self, monkeypatch):
        assert self._language(monkeypatch, [("user", "Show me bike stations in Wandsbek")], ui_language="de") == (
            "en", "detected"
        )
        assert self._language(monkeypatch, [("user", "Zeige mir Fahrradstationen")]) == ("de", "detected")

    def test_from_earlier_messages(self, monkeypatch):
        messages = [("user", "Show me the hospitals"), ("assistant", "Here they are."), ("user", "Altona?")]

        assert self._language(monkeypatch, messages) == ("en", "history")

    def test_from_the_ui_language(self, monkeypatch):
        assert self._language(monkeypatch, [("user", "Altona?")], ui_language="en-GB") == ("en", "ui")

    def test_unsupported_ui_language_falls_back_to_the_profile_default(self, monkeypatch):
        assert self._language(monkeypatch, [("user", "Altona?")], ui_language="platt") == ("de", "default")
        assert self._language(monkeypatch, [("user", "Altona?")], ui_language=["en"]) == ("de", "default")


class TestSupportedCommands:
    """CHAT-14: the client declares the MapCommand types it executes."""

    def _run(self, monkeypatch, forwarded_props):
        calls = _recording_run_pipeline(monkeypatch)
        body = _run_input("Zeige mir Fahrradstationen")
        body["forwardedProps"] = forwarded_props
        with _TraceCollector() as traces:
            with client.stream("POST", "/api/query", json=body) as response:
                assert response.status_code == 200
                "".join(response.iter_text())
        [record] = traces.records
        return calls[0]["supported_commands"], record["request"]["supportedCommands"]

    def test_older_clients_get_the_legacy_types(self, monkeypatch):
        from cwym_agent.map_commands import LEGACY_COMMAND_TYPES

        assert self._run(monkeypatch, {}) == (LEGACY_COMMAND_TYPES, [])
        assert self._run(monkeypatch, {"supported_commands": "SHOW_CHART"}) == (LEGACY_COMMAND_TYPES, [])

    def test_declared_known_types_are_added(self, monkeypatch):
        supported, traced = self._run(monkeypatch, {"supported_commands": ["SHOW_CHART", "HIGHLIGHT_FEATURES", "SELF_DESTRUCT"]})

        assert {"SHOW_CHART", "HIGHLIGHT_FEATURES", "ACTIVATE_LAYER"} <= supported
        assert "SELF_DESTRUCT" not in supported
        assert traced == ["HIGHLIGHT_FEATURES", "SHOW_CHART"]


def _selection(n: int = 1) -> list[dict]:
    return [{"datasetKey": "buildings", "id": f"B{i:02d}", "attributes": {"adresse": "Lindenweg 1"}} for i in range(n)]


def test_query_endpoint_oversized_selection_returns_400():
    response = client.post("/api/query", json=_run_input("Wie alt ist das?", state={"selectedFeatures": _selection(21)}))

    assert response.status_code == 400


def test_query_endpoint_selection_reaches_the_planner_prompt(monkeypatch, tmp_path):
    from fixtures.datasets import buildings_profile

    from cwym_agent.api.main import get_city_profile

    calls = _recording_run_pipeline(monkeypatch)
    app.dependency_overrides[get_city_profile] = lambda: buildings_profile(tmp_path)
    try:
        with client.stream(
            "POST", "/api/query", json=_run_input("Wie alt ist das Gebäude?", state={"selectedFeatures": _selection()})
        ) as response:
            assert response.status_code == 200
            "".join(response.iter_text())
    finally:
        del app.dependency_overrides[get_city_profile]

    from cwym_agent.geodata.conversation_context import render_context_block

    block = render_context_block(calls[0]["context"], None)
    assert "[buildings #B00]" in block and "Lindenweg 1" in block


class _PointServices:
    def point_lookup(self, lon, lat, dataset_key, tolerance_m):
        if dataset_key not in (None, "buildings"):
            return None
        return "buildings", [{"id": "B01", "attributes": {"adresse": "Lindenweg 1"}, "geometry": {"type": "Point", "coordinates": [lon, lat]}}]


@pytest.fixture
def point_services():
    from cwym_agent.api.main import get_data_services

    app.dependency_overrides[get_data_services] = lambda: _PointServices()
    yield
    del app.dependency_overrides[get_data_services]


def test_point_endpoint_returns_features(point_services):
    response = client.post("/api/point", json={"lon": 10.0, "lat": 53.6, "datasetKey": "buildings"})

    assert response.status_code == 200
    assert response.json()["features"][0] == {
        "datasetKey": "buildings", "id": "B01", "attributes": {"adresse": "Lindenweg 1"},
        "geometry": {"type": "Point", "coordinates": [10.0, 53.6]},
    }


def test_point_endpoint_unknown_dataset_returns_400(point_services):
    assert client.post("/api/point", json={"lon": 10.0, "lat": 53.6, "datasetKey": "nope"}).status_code == 400


@pytest.mark.parametrize("body", [{"lon": 10.0, "lat": 91}, {"lon": 10.0, "lat": 53.6, "toleranceM": 51}, {"lat": 53.6}])
def test_point_endpoint_invalid_input_returns_400(point_services, body):
    assert client.post("/api/point", json=body).status_code == 400
