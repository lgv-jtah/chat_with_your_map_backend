"""Unit tests for the UDP agent client (cmym-agent-architecture.md Section 13)."""

import json
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest

from cwym_agent import observability
from cwym_agent.components.command_builder import CommandBuilderComponent
from cwym_agent.geodata.settings import GeodataSettings
from cwym_agent.city_profile import load_profile
from cwym_agent.geodata import udp_analysis
from cwym_agent.geodata.udp_analysis import UdpAnalysisClient, format_history_and_query

_EXTENT = load_profile("hamburg").extent


def parse_response(data):
    return udp_analysis.parse_response(data, _EXTENT)

_FC = {
    "type": "FeatureCollection",
    "features": [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [9.93, 53.55]}, "properties": {}}],
}


def _layer(**overrides):
    return {
        "label": "StadtRAD-Stationen in Altona",
        "role": "result",
        "geometry_type": "Point",
        "feature_count": 1,
        "total_features": 1,
        "truncated": False,
        "bbox": [9.93, 53.55, 9.93, 53.55],
        "features": _FC,
        **overrides,
    }


class TestParseResponse:
    def test_answer_and_layers(self):
        result = parse_response({"result": {"answer": "19 Stationen.", "map_layers": {"stations": _layer()}}})

        assert result.answer == "19 Stationen."
        assert result.error is None
        [layer] = result.layers
        assert layer.key == "stations"
        assert layer.role == "result"
        assert layer.feature_count == 1
        assert layer.bbox == (9.93, 53.55, 9.93, 53.55)

    def test_plain_string_result_means_no_layers(self):
        """A UDP deployment without map-layer support still answers."""

        result = parse_response({"result": "19 Stationen."})

        assert result.answer == "19 Stationen."
        assert result.layers == []

    def test_malformed_and_empty_layers_dropped(self):
        result = parse_response(
            {
                "result": {
                    "answer": "a",
                    "map_layers": {
                        "ok": _layer(),
                        "not_a_dict": "x",
                        "no_fc": _layer(features={"type": "Feature"}),
                        "empty": _layer(features={"type": "FeatureCollection", "features": []}),
                    },
                }
            }
        )

        assert [layer.key for layer in result.layers] == ["ok"]

    def test_unknown_role_falls_back_to_result(self):
        [layer] = parse_response({"result": {"answer": "a", "map_layers": {"k": _layer(role="highlight")}}}).layers

        assert layer.role == "result"

    def test_bbox_derived_from_features_not_the_udp_field(self):
        [layer] = parse_response({"result": {"answer": "a", "map_layers": {"k": _layer(bbox=[1, 2])}}}).layers

        assert layer.bbox == (9.93, 53.55, 9.93, 53.55)

    def test_out_of_extent_geometry_ignored_for_bbox(self):
        """The StadtRAD data has a station at [0, 0]; its 200m buffer must
        not stretch the zoom extent beyond the city's extent."""

        def ring(cx, cy, d=0.002):
            return [[[cx - d, cy - d], [cx + d, cy - d], [cx + d, cy + d], [cx - d, cy - d]]]

        union = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "MultiPolygon", "coordinates": [ring(0.0, 0.0), ring(9.99, 53.56)]},
                    "properties": {},
                }
            ],
        }
        [layer] = parse_response(
            {"result": {"answer": "a", "map_layers": {"k": _layer(features=union, bbox=[-0.002, -0.002, 9.992, 53.562])}}}
        ).layers

        assert layer.bbox == pytest.approx((9.988, 53.558, 9.992, 53.562))
        assert len(layer.features["features"][0]["geometry"]["coordinates"]) == 2

    def test_no_in_extent_geometry_means_no_bbox(self):
        null_island = {
            "type": "FeatureCollection",
            "features": [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}, "properties": {}}],
        }
        [layer] = parse_response({"result": {"answer": "a", "map_layers": {"k": _layer(features=null_island)}}}).layers

        assert layer.bbox is None

    def test_unexpected_shape_is_an_error(self):
        result = parse_response({"something": "else"})

        assert result.answer is None
        assert result.error


class TestFormatHistoryAndQuery:
    def test_format_matches_udp_history_parser(self):
        text = format_history_and_query("StadtRAD", [("user", "Wie viele?"), ("assistant", "Welche meinen Sie?")])

        assert text.startswith("Chat History: [")
        assert text.endswith(" Current Question: StadtRAD")
        history = json.loads(text[len("Chat History: ") : text.index(" Current Question:")])
        assert history == [
            {"role": "user", "content": "Wie viele?"},
            {"role": "assistant", "content": "Welche meinen Sie?"},
        ]

    def test_empty_history(self):
        assert format_history_and_query("q", []) == "Chat History: [] Current Question: q"


class TestUdpAnalysisClient:
    def _client(self, handler, **settings):
        return UdpAnalysisClient(
            _EXTENT,
            GeodataSettings(udp_agent_url="http://udp:1416/", **settings),
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    def test_posts_query_with_map_layers_opt_in(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["form"] = parse_qs(request.content.decode())
            return httpx.Response(200, json={"result": {"answer": "a", "map_layers": {}}})

        result = self._client(handler).analyze("Wie viele?", [("user", "x"), ("assistant", "y")])

        assert result.answer == "a"
        assert seen["url"] == "http://udp:1416/udp_agent/run"
        assert seen["form"]["include_map_layers"] == ["true"]
        assert seen["form"]["query"][0].endswith("Current Question: Wie viele?")

    def test_history_trimmed_to_setting(self):
        seen = {}

        def handler(request):
            seen["query"] = parse_qs(request.content.decode())["query"][0]
            return httpx.Response(200, json={"result": "a"})

        history = [("user", f"m{i}") for i in range(10)]
        self._client(handler, udp_agent_history_messages=2).analyze("q", history)

        assert '"m8"' in seen["query"] and '"m9"' in seen["query"]
        assert '"m7"' not in seen["query"]

    def test_http_error_becomes_error_result(self):
        result = self._client(lambda r: httpx.Response(500)).analyze("q")

        assert result.answer is None
        assert result.error

    def test_timeout_becomes_error_result(self):
        def handler(request):
            raise httpx.ReadTimeout("timed out", request=request)

        result = self._client(handler).analyze("q")

        assert result.answer is None
        assert "timed out" in result.error


def _square(cx, cy, d=0.002, hole=False):
    ring = [[cx - d, cy - d], [cx + d, cy - d], [cx + d, cy + d], [cx - d, cy + d], [cx - d, cy - d]]
    rings = [ring]
    if hole:
        h = d / 2
        rings.append([[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h], [cx - h, cy - h]])
    return {"type": "Polygon", "coordinates": rings}


def _fc(*geometries):
    return {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": g, "properties": {"i": i}} for i, g in enumerate(geometries)],
    }


def _point(x, y):
    return {"type": "Point", "coordinates": [x, y]}


def _parse(result_fc, context_fc):
    return parse_response(
        {
            "result": {
                "answer": "a",
                "map_layers": {
                    "buffers": _layer(role="context", features=context_fc),
                    "schools": _layer(role="result", features=result_fc),
                },
            }
        }
    ).layers


class TestContextSafetyNet:
    """A proximity analysis can publish a buffer around every reference
    feature as context; only the buffers with a result inside are kept."""

    def test_drops_context_polygons_without_a_result(self):
        layers = _parse(
            _fc(_point(9.95, 53.55)),
            _fc(_square(9.95, 53.55), _square(10.05, 53.60), _square(10.10, 53.50)),
        )

        context = next(layer for layer in layers if layer.role == "context")
        assert [f["properties"]["i"] for f in context.features["features"]] == [0]
        assert context.feature_count == 1
        assert context.bbox == pytest.approx((9.948, 53.548, 9.952, 53.552))

    def test_multipolygon_kept_if_any_part_contains_a_result(self):
        multi = {"type": "MultiPolygon", "coordinates": [_square(10.10, 53.50)["coordinates"], _square(9.95, 53.55)["coordinates"]]}
        layers = _parse(_fc(_point(9.95, 53.55)), _fc(multi, _square(10.05, 53.60)))

        context = next(layer for layer in layers if layer.role == "context")
        assert context.feature_count == 1

    def test_result_in_a_hole_does_not_count(self):
        layers = _parse(_fc(_point(9.95, 53.55)), _fc(_square(9.95, 53.55, hole=True), _square(9.95, 53.551)))

        context = next(layer for layer in layers if layer.role == "context")
        assert [f["properties"]["i"] for f in context.features["features"]] == [1]

    def test_layer_untouched_if_no_polygon_contains_a_result(self):
        """E.g. a district boundary with the results just outside it."""

        context_fc = _fc(_square(10.05, 53.60), _square(10.10, 53.50))
        layers = _parse(_fc(_point(9.95, 53.55)), context_fc)

        context = next(layer for layer in layers if layer.role == "context")
        assert context.feature_count == 2

    def test_point_context_left_alone(self):
        layers = _parse(_fc(_point(9.95, 53.55)), _fc(_point(10.05, 53.60), _point(10.10, 53.50)))

        context = next(layer for layer in layers if layer.role == "context")
        assert context.feature_count == 2

    def test_no_result_layer_means_no_filtering(self):
        [context] = parse_response(
            {"result": {"answer": "a", "map_layers": {"b": _layer(role="context", features=_fc(_square(10.05, 53.60)))}}}
        ).layers

        assert context.feature_count == 1


_FIXTURES = Path(__file__).parent / "fixtures" / "udp"
_STATIONS_ID = "ea6b9d19-81c4-4f72-a050-883eb67c95f7"
_DISTRICT_ID = "46d9ee5c-3f9d-4182-9b5c-b72d934fcb3e"
_GEOJSON_PATH = "/udp_agent/geojson/"


def _fixture(name: str):
    return json.loads((_FIXTURES / name).read_text(encoding="utf-8"))


def _ref_response(**layers):
    return {"result": {"answer": "ans", "status": "answer", "map_layers": layers}}


def _ref(geojson_id: str, **meta):
    return {"geojson_id": geojson_id, "label": "L", "role": "result", **meta}


def _uuid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012x}"


def _fc_of(n: int) -> dict:
    return {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [9.9, 53.5]}, "properties": {}}
            for _ in range(n)
        ],
    }


class _Udp:
    """MockTransport-backed UDP agent: POST /run -> ``run_json``; GET
    /geojson/<id> -> ``geojson[id]`` (a dict is a 200 body, an int a
    status, a str a non-JSON body, an Exception is raised)."""

    def __init__(self, run_json, geojson=None, **settings):
        self.run_json = run_json
        self.geojson = geojson or {}
        self.gets: list[str] = []
        self.client = UdpAnalysisClient(
            _EXTENT,
            GeodataSettings(udp_agent_url="http://udp:1416/", **settings),
            http_client=httpx.Client(transport=httpx.MockTransport(self._handle)),
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json=self.run_json)
        assert request.url.path.startswith(_GEOJSON_PATH)
        geojson_id = request.url.path.removeprefix(_GEOJSON_PATH)
        self.gets.append(geojson_id)
        value = self.geojson[geojson_id]
        if isinstance(value, list):  # a sequence of per-call outcomes
            value = value.pop(0)
        if isinstance(value, Exception):
            raise value
        if isinstance(value, int):
            return httpx.Response(value)
        if isinstance(value, str):
            return httpx.Response(200, text=value)
        return httpx.Response(200, json=value)


def _flag_udp(**geojson) -> _Udp:
    return _Udp(
        _fixture("resp_flag.json"),
        {
            _STATIONS_ID: _fixture(f"layer_{_STATIONS_ID}.json"),
            _DISTRICT_ID: _fixture(f"layer_{_DISTRICT_ID}.json"),
            **geojson,
        },
    )


class TestLayersByReference:
    def test_fetches_both_layers_and_builds_commands(self):
        udp = _flag_udp()

        result = udp.client.analyze("Wie viele StadtRAD-Stationen?")

        assert sorted(udp.gets) == sorted([_STATIONS_ID, _DISTRICT_ID])
        assert result.error is None
        assert "48 StadtRAD-Stationen" in result.answer
        by_key = {layer.key: layer for layer in result.layers}
        assert by_key["stadtrad_altona"].role == "result"
        assert by_key["stadtrad_altona"].feature_count == 3
        assert by_key["stadtrad_altona"].total_features == 48
        assert by_key["altona_bezirk"].role == "context"
        # bbox recomputed from the fetched coordinates, not the response's
        assert by_key["stadtrad_altona"].bbox != (9.758500000000014, 53.54390600090117, 9.969250000000049, 53.60470199675017)
        assert by_key["stadtrad_altona"].bbox is not None

    def test_commands_clear_context_result_zoom(self):
        result = _flag_udp().client.analyze("q")
        commands = CommandBuilderComponent()._build_commands(
            {"query": "", "locations": [], "layer": None, "action": None, "filter_result": None, "analysis_result": result}
        )

        assert [c["type"] for c in commands] == [
            "CLEAR_RESULT_LAYERS",
            "ADD_RESULT_LAYER",
            "ADD_RESULT_LAYER",
            "ZOOM_TO_EXTENT",
        ]
        assert [c["payload"]["role"] for c in commands[1:3]] == ["context", "result"]
        assert all(c["payload"]["features"]["features"] for c in commands[1:3])

    def test_404_drops_only_that_layer_and_notes_it(self):
        trace = observability.start_run("thread-1", "run-1")
        udp = _flag_udp(**{_DISTRICT_ID: 404})

        result = udp.client.analyze("q")

        assert [layer.key for layer in result.layers] == ["stadtrad_altona"]
        assert result.error is None and result.answer
        assert any("altona_bezirk dropped" in note for note in trace.notes)

    def test_transient_timeout_is_retried(self):
        timeout = httpx.ReadTimeout("slow")
        udp = _flag_udp(**{_STATIONS_ID: [timeout, _fixture(f"layer_{_STATIONS_ID}.json")]})

        result = udp.client.analyze("q")

        assert {layer.key for layer in result.layers} == {"stadtrad_altona", "altona_bezirk"}
        assert udp.gets.count(_STATIONS_ID) == 2

    def test_persistent_timeout_drops_layer_keeps_answer(self):
        timeout = httpx.ReadTimeout("slow")
        udp = _flag_udp(**{_STATIONS_ID: [timeout, timeout]})

        result = udp.client.analyze("q")

        assert [layer.key for layer in result.layers] == ["altona_bezirk"]
        assert result.answer and result.error is None

    def test_clarification_ignores_layers_and_does_not_fetch(self):
        udp = _Udp(
            {"result": {"answer": "Welcher Bezirk?", "status": "clarification",
                        "map_layers": {"a": _ref(_STATIONS_ID)}}}
        )

        result = udp.client.analyze("q")

        assert result.answer == "Welcher Bezirk?"
        assert result.layers == []
        assert udp.gets == []

    def test_status_error_is_an_error_result(self):
        udp = _Udp(_fixture("resp_flag_failed1.json"))

        result = udp.client.analyze("q")

        assert result.answer is None
        assert result.error.startswith("UDP agent status error: I apologize")

    def test_unknown_status_is_treated_as_answer(self):
        data = _ref_response(a=_ref(_STATIONS_ID))
        data["result"]["status"] = "something-new"
        udp = _Udp(data, {_STATIONS_ID: _fc_of(1)})

        assert len(udp.client.analyze("q").layers) == 1

    @pytest.mark.parametrize(
        "bad_id",
        [
            "../run",
            "http://evil/x",
            "ea6b9d19-81c4-1f72-a050-883eb67c95f7",  # uuid1
            "EA6B9D19-81C4-4F72-A050-883EB67C95F7",  # uppercase
            42,
        ],
    )
    def test_invalid_ids_are_never_requested(self, bad_id):
        udp = _Udp(_ref_response(a=_ref(bad_id)))

        result = udp.client.analyze("q")

        assert udp.gets == []
        assert result.layers == [] and result.answer == "ans"

    @pytest.mark.parametrize(
        "payload",
        [
            "not json",
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [9.9, 53.5]}},
            {"type": "FeatureCollection", "features": []},
            {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": None}, "x"]},
            ["a", "list"],
        ],
    )
    def test_malformed_geojson_drops_layer(self, payload):
        udp = _Udp(_ref_response(a=_ref(_STATIONS_ID)), {_STATIONS_ID: payload})

        result = udp.client.analyze("q")

        assert udp.gets == [_STATIONS_ID]
        assert result.layers == [] and result.answer == "ans"

    def test_features_without_geometry_are_removed(self):
        fc = _fc_of(2)
        fc["features"].append({"type": "Feature", "geometry": None})
        udp = _Udp(_ref_response(a=_ref(_STATIONS_ID)), {_STATIONS_ID: fc})

        layer = udp.client.analyze("q").layers[0]

        assert layer.feature_count == 2 and len(layer.features["features"]) == 2
        assert layer.total_features == 3

    def test_over_cap_is_truncated(self):
        udp = _Udp(_ref_response(a=_ref(_STATIONS_ID, total_features=2500)), {_STATIONS_ID: _fc_of(2500)})

        layer = udp.client.analyze("q").layers[0]

        assert layer.feature_count == udp_analysis.MAX_LAYER_FEATURES == 2000
        assert len(layer.features["features"]) == 2000
        assert layer.truncated is True
        assert layer.total_features == 2500

    def test_exhausted_budget_means_no_fetch(self):
        udp = _Udp(_ref_response(a=_ref(_STATIONS_ID)), {_STATIONS_ID: _fc_of(1)})

        fetched = udp.client._fetch_layers([("a", _STATIONS_ID)], deadline=0.0)

        assert fetched == {"a": None} and udp.gets == []

    def test_budget_exhausted_by_the_run_keeps_the_answer(self):
        udp = _Udp(_ref_response(a=_ref(_STATIONS_ID)), {_STATIONS_ID: _fc_of(1)}, udp_agent_timeout=0.5)

        result = udp.client.analyze("q")

        assert udp.gets == []
        assert result.layers == [] and result.answer == "ans"

    def test_only_first_five_layers_are_processed(self):
        ids = [_uuid(n) for n in range(6)]
        udp = _Udp(
            _ref_response(**{f"k{n}": _ref(i) for n, i in enumerate(ids)}),
            {i: _fc_of(1) for i in ids},
        )

        result = udp.client.analyze("q")

        assert sorted(udp.gets) == sorted(ids[:5])
        assert [layer.key for layer in result.layers] == [f"k{n}" for n in range(5)]

    def test_inline_layers_still_work_next_to_references(self):
        udp = _Udp(
            _ref_response(inline=_layer(), ref=_ref(_STATIONS_ID)),
            {_STATIONS_ID: _fc_of(1)},
        )

        result = udp.client.analyze("q")

        assert [layer.key for layer in result.layers] == ["inline", "ref"]
        assert udp.gets == [_STATIONS_ID]

    def test_plain_string_result_unchanged(self):
        udp = _Udp({"result": "just text"})

        result = udp.client.analyze("q")

        assert result.answer == "just text" and result.layers == [] and udp.gets == []

    def test_reference_without_fetcher_is_dropped(self):
        result = parse_response(_ref_response(a=_ref(_STATIONS_ID)))

        assert result.layers == [] and result.answer == "ans"


class TestEmptyAnswer:
    @pytest.mark.parametrize("data", [{"result": ""}, {"result": "  \n"}, {"result": {"answer": "  ", "map_layers": {}}}])
    def test_empty_answer_is_a_failure(self, data):
        trace = observability.start_run("thread-1", "run-1")

        result = parse_response(data)

        assert result.answer is None
        assert result.error == "UDP agent returned an empty answer"
        assert result.layers == []
        assert "udp_analysis: empty answer" in trace.notes
