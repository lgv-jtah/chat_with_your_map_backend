"""Unit tests for ``RealDataServices``.

Uses a fake ``layer_search``/``locations`` double (so retrieval
quality itself isn't exercised here - that's ``test_layer_search.py`` +
the opt-in live test) and a ``Qwen3Client`` mocked via
``httpx2.MockTransport`` (same approach as ``test_qwen3_client.py``) to
deterministically test the expansion -> merge -> dedupe ->
disambiguation flow that bridges colloquial terms to official layer
names.
"""

import json
import threading

import httpx2
import pytest

from cwym_agent.city_profile import load_profile
from cwym_agent.geodata.actions import detect_action_type
from cwym_agent import observability
from cwym_agent.geodata.real_data_services import RealDataServices, _sanitize_expansion
from cwym_agent.geodata.settings import GeodataSettings
from cwym_agent.geodata.types import ActionMatch, LayerMatch, LocationMatch
from cwym_agent.llm.qwen3_client import Qwen3Client
from cwym_agent.settings import Qwen3Settings


class FakeLayerSearch:
    """Returns canned candidates per query, recording calls made."""

    def __init__(self, results_by_query: dict[str, list[LayerMatch]]):
        self.results_by_query = results_by_query
        self.queries: list[str] = []
        self.allowed_layer_ids_seen: list = []

    def search(self, query: str, allowed_layer_ids=None) -> list[LayerMatch]:
        self.queries.append(query)
        self.allowed_layer_ids_seen.append(allowed_layer_ids)
        return self.results_by_query.get(query, [])


class FakeLocations:
    def __init__(self, result: LocationMatch | None):
        self.result = result
        self.queries: list[str] = []

    def resolve(self, query: str) -> LocationMatch | None:
        self.queries.append(query)
        return self.result


_PROFILE = load_profile("hamburg")


def _service(**kwargs) -> RealDataServices:
    kwargs.setdefault("locations", FakeLocations(None))
    kwargs.setdefault("layer_search", FakeLayerSearch({}))
    # One sample keeps the LLM call sequence deterministic; sampling has its own tests.
    kwargs.setdefault("settings", GeodataSettings(layer_expansion_samples=1))
    return RealDataServices(_PROFILE, **kwargs)


def _sse_text_response(text: str) -> str:
    chunk = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
    }
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"


def _mock_llm(replies: list[str]) -> Qwen3Client:
    """A Qwen3Client that returns each of ``replies`` in order, one per call."""

    call_index = {"value": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        index = call_index["value"]
        call_index["value"] += 1
        text = replies[index] if index < len(replies) else replies[-1]
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_text_response(text),
        )

    http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
    return Qwen3Client(Qwen3Settings(base_url="http://test.invalid/v1"), http_client=http_client)


class TestResolveLayer:
    def test_expands_query_and_disambiguates_with_llm(self):
        wrong_match = LayerMatch("Fahrradluftstationen", "1", 0.9)
        right_match = LayerMatch("StadtRAD-Stationen Hamburg", "2", 0.4, "Bike-Sharing")

        layer_search = FakeLayerSearch(
            {
                "Fahrradstationen": [wrong_match],
                "StadtRAD": [right_match],
            }
        )
        # First LLM call: query expansion -> "StadtRAD". Second call:
        # disambiguation among the merged [wrong, right] candidates -> "2".
        llm = _mock_llm(["StadtRAD", "2"])

        service = _service(layer_search=layer_search, llm=llm)
        result = service.resolve_layer("Fahrradstationen")

        assert result == right_match
        assert "Fahrradstationen" in layer_search.queries
        assert "StadtRAD" in layer_search.queries

    def test_forwards_allowed_layer_ids_to_layer_search(self):
        match = LayerMatch("StadtRAD-Stationen Hamburg", "27764", 0.9)
        layer_search = FakeLayerSearch({"Fahrradstationen": [match]})
        llm = _mock_llm([""])  # no expansion terms; single candidate, no disambiguation

        service = _service(layer_search=layer_search, llm=llm)
        service.resolve_layer("Fahrradstationen", allowed_layer_ids={"27764", "18105"})

        assert layer_search.allowed_layer_ids_seen == [{"27764", "18105"}]

    def test_no_allowed_layer_ids_means_unscoped(self):
        match = LayerMatch("StadtRAD-Stationen Hamburg", "27764", 0.9)
        layer_search = FakeLayerSearch({"Fahrradstationen": [match]})
        llm = _mock_llm([""])

        service = _service(layer_search=layer_search, llm=llm)
        service.resolve_layer("Fahrradstationen")

        assert layer_search.allowed_layer_ids_seen == [None]

    def test_no_candidates_returns_none(self):
        layer_search = FakeLayerSearch({})
        llm = _mock_llm([""])

        service = _service(layer_search=layer_search, llm=llm)

        assert service.resolve_layer("nichts passendes") is None

    def test_single_candidate_skips_llm_disambiguation(self):
        only_match = LayerMatch("Krankenhäuser", "5", 0.5)
        layer_search = FakeLayerSearch({"Krankenhäuser": [only_match]})
        # Expansion call returns no extra terms; no disambiguation call
        # should be needed/made since there's only one candidate.
        llm = _mock_llm([""])

        service = _service(layer_search=layer_search, llm=llm)
        result = service.resolve_layer("Krankenhäuser")

        assert result == only_match

    def test_llm_reply_of_zero_means_no_match(self):
        a = LayerMatch("A", "1", 0.5)
        b = LayerMatch("B", "2", 0.4)
        layer_search = FakeLayerSearch({"query": [a, b]})
        llm = _mock_llm(["", "0"])

        service = _service(layer_search=layer_search, llm=llm)
        result = service.resolve_layer("query")

        assert result is None

    def test_unparseable_llm_reply_falls_back_to_top_candidate(self):
        a = LayerMatch("A", "1", 0.5)
        b = LayerMatch("B", "2", 0.4)
        layer_search = FakeLayerSearch({"query": [a, b]})
        llm = _mock_llm(["", "not a number"])

        service = _service(layer_search=layer_search, llm=llm)
        result = service.resolve_layer("query")

        assert result == a

    def test_dedupes_candidates_by_name_keeping_highest_confidence(self):
        low = LayerMatch("StadtRAD-Stationen Hamburg", "1", 0.3)
        high = LayerMatch("StadtRAD-Stationen Hamburg", "2", 0.9)
        layer_search = FakeLayerSearch({"query": [low, high]})
        llm = _mock_llm([""])  # single candidate after dedup -> no disambiguation call

        service = _service(layer_search=layer_search, llm=llm)
        result = service.resolve_layer("query")

        assert result == high


class TestRankFusion:
    def test_rank_fusion_keeps_layer_pushed_out_by_inflated_scores_of_loose_term(self):
        school = LayerMatch("Staatliche Schulen Hamburg", "s", 0.2)
        own = [
            LayerMatch("Eigene 1", "o1", 0.3),
            school,
            LayerMatch("Eigene 3", "o3", 0.15),
            LayerMatch("Eigene 4", "o4", 0.12),
            LayerMatch("Eigene 5", "o5", 0.1),
        ]
        schulstandorte = [
            LayerMatch("Standort 1", "t1", 0.5),
            LayerMatch("Standort 2", "t2", 0.4),
            LayerMatch("Staatliche Schulen Hamburg", "s", 0.35),
        ]
        libraries = [LayerMatch(f"Bibliothek {i}", f"b{i}", 0.95 - 0.35 * (i - 1) / 15) for i in range(1, 17)]
        layer_search = FakeLayerSearch(
            {"alle Schulen": own, "Schulstandorte": schulstandorte, "Bildungseinrichtungen": libraries}
        )

        # Sanity: the old raw-score sort would have put the school beyond 15.
        raw = sorted([*own, *schulstandorte, *libraries], key=lambda c: c.confidence, reverse=True)
        assert [c.name for c in raw].index("Staatliche Schulen Hamburg") >= 15

        llm = _mock_llm(["Schulstandorte, Bildungseinrichtungen", "1"])
        service = _service(
            layer_search=layer_search, llm=llm, settings=GeodataSettings(layer_result_top_k=15)
        )
        candidates = service._fuse_by_rank(
            [layer_search.search(t) for t in ["alle Schulen", "Schulstandorte", "Bildungseinrichtungen"]]
        )

        assert candidates[0].name == "Staatliche Schulen Hamburg"
        assert "Staatliche Schulen Hamburg" in [c.name for c in candidates[:15]]
        assert service.resolve_layer("alle Schulen") == candidates[0]

    def test_rank_fusion_weights_user_query_double(self):
        a = LayerMatch("A", "1", 0.5)
        b = LayerMatch("B", "2", 0.9)

        # Rank 1 in the user's query beats rank 1 in an expansion term.
        assert RealDataServices._fuse_by_rank([[a], [b]]) == [a, b]

    def test_rank_fusion_sums_across_terms(self):
        both = LayerMatch("Both", "1", 0.4)
        only_expansion = LayerMatch("Only", "2", 0.9)
        filler = LayerMatch("Filler", "3", 0.5)

        fused = RealDataServices._fuse_by_rank(
            [[filler, both], [only_expansion, both]]
        )

        # "Both" (rank 2 in both terms) beats "Only" (rank 1 in one term).
        assert [c.name for c in fused] == ["Both", "Filler", "Only"]
        assert fused.index(both) < fused.index(only_expansion)

    def test_rank_fusion_returns_highest_confidence_instance_of_a_name(self):
        low = LayerMatch("Schulen", "1", 0.3)
        high = LayerMatch("schulen ", "2", 0.8)

        fused = RealDataServices._fuse_by_rank([[low], [high]])

        assert fused == [high]

    def test_empty_expansion_term_list_adds_nothing(self):
        a = LayerMatch("A", "1", 0.5)
        b = LayerMatch("B", "2", 0.4)

        assert RealDataServices._fuse_by_rank([[a, b], []]) == [a, b]
        assert RealDataServices._fuse_by_rank([[], []]) == []


class TestResolveLocations:
    _CITY = LocationMatch("Hamburg", 53.5511, 9.9937, 0.9, extent=_PROFILE.extent)

    def test_city_names_use_the_city_location_without_calling_the_resolver(self):
        locations = FakeLocations(LocationMatch("Hamburg-Harburg", 1.0, 2.0, 0.9))
        service = _service(locations=locations)

        assert service.resolve_locations("Hamburg") == [self._CITY]
        assert service.resolve_locations(" freie und hansestadt hamburg ") == [self._CITY]
        assert locations.queries == []

    def test_resolved_match_is_returned(self):
        match = LocationMatch("Wandsbek", 53.6, 10.1, 0.8)
        service = _service(locations=FakeLocations(match))

        assert service.resolve_locations("Wandsbek") == [match]

    def test_unresolved_query_falls_back_to_the_city_location(self):
        service = _service(locations=FakeLocations(None))

        assert service.resolve_locations("kompletter nonsens") == [self._CITY]

    def test_city_location_comes_from_the_profile(self):
        profile = _PROFILE.model_copy(
            update={
                "name": "Teststadt",
                "official_name": "Freie Teststadt",
                "default_location": _PROFILE.default_location.model_copy(
                    update={"name": "Teststadt Mitte", "lat": 53.0, "lon": 10.0}
                ),
            }
        )
        locations = FakeLocations(None)
        service = RealDataServices(profile, locations=locations, layer_search=FakeLayerSearch({}))

        assert service.resolve_locations("Teststadt") == [
            LocationMatch("Teststadt Mitte", 53.0, 10.0, 0.9, extent=_PROFILE.extent)
        ]
        assert service.resolve_locations("Hamburg") == service.resolve_locations("x")
        assert locations.queries == ["Hamburg", "x"]


class TestDetectAction:
    def test_keyword_matches(self):
        service = _service(locations=FakeLocations(None))

        assert service.detect_action("Navigiere nach Altona") == ActionMatch("Navigieren", 0.9)
        assert service.detect_action("Filtere die Ergebnisse") == ActionMatch("Filter", 0.9)
        assert service.detect_action("Öffne die Karte") == ActionMatch("Öffne", 0.9)

    def test_default_action(self):
        service = _service(locations=FakeLocations(None))

        assert service.detect_action("Zeige mir Fahrradstationen") == ActionMatch("Zeigen", 0.85)


@pytest.mark.parametrize(
    "query, action",
    [
        ("Navigiere nach Altona", "Navigieren"),
        ("Fahre nach Wandsbek", "Navigieren"),
        ("Take me to Altona", "Navigieren"),
        ("Go to the harbour", "Navigieren"),
        ("Zoom to Wandsbek", "Navigieren"),
        ("Filtere Krankenhäuser in Wandsbek", "Filter"),
        ("Filter hospitals with more than 100 beds", "Filter"),
        ("Kontaktformular öffnen", "Öffne"),
        ("Open the legend", "Öffne"),
        ("Zeig mir Fahrradstationen", "Zeigen"),
        ("Show me bike stations", "Zeigen"),
        # keywords inside other words are no action
        ("Zeig mir geöffnete Apotheken", "Zeigen"),
        ("Show me the opening hours of pools", "Zeigen"),
        ("Wo gibt es Luftfilter-Messstationen?", "Zeigen"),
    ],
)
def test_detect_action_keywords(query, action):
    assert detect_action_type(query) == action


class TestApplyFilterRouting:
    """CHAT-44: a declared dataset's layer is filtered by tier 1."""

    def test_dataset_layer_goes_to_tier_1(self):
        from unittest.mock import MagicMock

        service = RealDataServices(
            load_profile("munich"), locations=FakeLocations(None), layer_search=FakeLayerSearch({}),
            filter_agent=MagicMock(),
        )
        service.tier1 = MagicMock()
        service.tier1.dataset_for_layer.return_value = object()
        layer = LayerMatch("Gebäude", "gsm:ascend_gebaeude_gfi", 0.9)

        result = service.apply_filter("q", layer, None, mode="refine", prior_conditions=[])

        assert result is service.tier1.filter_dataset.return_value
        service.tier1.filter_dataset.assert_called_once_with("q", layer, None, "refine", [])
        service.filter_agent.filter.assert_not_called()

    def test_other_layer_goes_to_the_filter_agent(self):
        from unittest.mock import MagicMock

        service = RealDataServices(
            _PROFILE, locations=FakeLocations(None), layer_search=FakeLayerSearch({}), filter_agent=MagicMock()
        )
        layer = LayerMatch("Schulen", "1732", 0.9, typ="OAF")

        result = service.apply_filter("q", layer)

        assert result is service.filter_agent.filter.return_value


class _RecordingLlm:
    def __init__(self, reply: str):
        self.reply = reply
        self.prompts: list[tuple[str, str]] = []

    def generate(self, prompt: str, max_tokens: int = 0, label: str = "") -> str:
        self.prompts.append((label, prompt))
        return "" if label == "layer_query_expansion" else self.reply


class _CentralLayerSearch(FakeLayerSearch):
    """A ``FakeLayerSearch`` that also knows central layers by id."""

    def __init__(self, results_by_query: dict[str, list[LayerMatch]], central: list[LayerMatch]):
        super().__init__(results_by_query)
        self.central = {layer.layer_id: layer for layer in central}

    def get(self, layer_id: str) -> LayerMatch | None:
        return self.central.get(layer_id)


class _FailingWfs:
    def schema(self, url: str, feature_type: str):
        raise RuntimeError("down")


class _WfsFilterAgent:
    wfs = _FailingWfs()


_OWNER_LAYER = LayerMatch("Eigentümer Gebäude", "test_eigentuemer", 1.0, "Gebäude nach Eigentümer")
_FIRST_LAYER = LayerMatch("Gebäude", "test_gebaeude", 1.0)
_UNRELATED = [LayerMatch("Radwege", "r1", 0.9), LayerMatch("Parks", "p1", 0.8)]


def _dataset_service(tmp_path, central, llm, results=None):
    from fixtures.datasets import buildings_profile

    search = _CentralLayerSearch({"Gebäude von Wohnbau": _UNRELATED if results is None else results}, central)
    service = RealDataServices(
        buildings_profile(tmp_path), locations=FakeLocations(None), layer_search=search, llm=llm,
        settings=GeodataSettings(layer_expansion_samples=1),
    )
    return service, search


class TestDatasetValueHint:
    def test_injects_display_layer_first_and_hints_the_llm(self, tmp_path):
        llm = _RecordingLlm("1")
        service, _ = _dataset_service(tmp_path, [_OWNER_LAYER, _FIRST_LAYER], llm)

        result = service.resolve_layer("Gebäude von Wohnbau")

        assert result is not None and result.layer_id == "test_eigentuemer"
        prompt = dict(llm.prompts)["layer_disambiguation"]
        assert "1. Eigentümer Gebäude - Gebäude nach Eigentümer (Enthält Werte: Eigentümer: Wohnbau)" in prompt
        assert "Ein Kandidat mit „Enthält Werte“" in prompt
        assert "2. Radwege" in prompt

    def test_hint_replaces_candidate_of_same_name(self, tmp_path):
        llm = _RecordingLlm("1")
        service, _ = _dataset_service(
            tmp_path, [_OWNER_LAYER], llm, results=[LayerMatch("Eigentümer Gebäude", "other", 0.9), *_UNRELATED]
        )

        service.resolve_layer("Gebäude von Wohnbau")

        assert dict(llm.prompts)["layer_disambiguation"].count("Eigentümer Gebäude") == 1

    def test_hint_outside_allowed_layers_is_not_injected(self, tmp_path):
        llm = _RecordingLlm("1")
        service, _ = _dataset_service(tmp_path, [_OWNER_LAYER], llm)

        result = service.resolve_layer("Gebäude von Wohnbau", allowed_layer_ids={"r1", "p1"})

        assert result is not None and result.layer_id == "r1"
        assert "Enthält Werte" not in dict(llm.prompts)["layer_disambiguation"]

    def test_falls_back_to_first_dataset_layer(self, tmp_path):
        llm = _RecordingLlm("1")
        service, _ = _dataset_service(tmp_path, [_FIRST_LAYER], llm)

        result = service.resolve_layer("Gebäude von Wohnbau")

        assert result is not None and result.layer_id == "test_gebaeude"

    def test_no_layer_in_index_means_no_injection(self, tmp_path):
        llm = _RecordingLlm("1")
        service, _ = _dataset_service(tmp_path, [], llm)

        result = service.resolve_layer("Gebäude von Wohnbau")

        assert result is not None and result.layer_id == "r1"
        assert "Enthält Werte" not in dict(llm.prompts)["layer_disambiguation"]

    def test_hint_is_sole_candidate_when_search_finds_nothing(self, tmp_path):
        llm = _RecordingLlm("1")
        service, _ = _dataset_service(tmp_path, [_OWNER_LAYER], llm, results=[])

        result = service.resolve_layer("Gebäude von Wohnbau")

        assert result is not None and result.layer_id == "test_eigentuemer"
        assert llm.prompts[0][0] == "layer_query_expansion"
        assert len(llm.prompts) == 1

    def test_no_dataset_leaves_prompt_unchanged(self):
        llm = _RecordingLlm("1")
        layer_search = FakeLayerSearch({"query": [LayerMatch("A", "1", 0.5), LayerMatch("B", "2", 0.4)]})

        _service(layer_search=layer_search, llm=llm).resolve_layer("query")

        prompt = dict(llm.prompts)["layer_disambiguation"]
        assert "Enthält" not in prompt
        assert prompt.endswith("Kandidaten:\n1. A\n2. B")

    def test_failing_wfs_schema_in_warm_up_gives_labels_only(self, tmp_path):
        from fixtures.datasets import buildings_profile

        def to_wfs(data: dict) -> None:
            data["datasets"]["buildings"]["source"] = {"type": "wfs", "url": "http://wfs.invalid/ows", "feature_type": "x:y"}

        search = _CentralLayerSearch({}, [_OWNER_LAYER])
        search.warm_up = lambda: None  # type: ignore[attr-defined]
        service = RealDataServices(
            buildings_profile(tmp_path, to_wfs),
            locations=FakeLocations(None),
            layer_search=search,
            filter_agent=_WfsFilterAgent(),  # type: ignore[arg-type]
            llm=_RecordingLlm("1"),
        )

        service.warm_up()

        assert service.dataset_terms.match("Wohnbau") == []
        assert [h.label for h in service.dataset_terms.match("nach Eigentümer")] == ["Eigentümer"]


class _SamplingLlm:
    """Thread-safe fake LLM: expansion calls get the next of ``expansions``
    (an Exception instance is raised), disambiguation answers ``selection``."""

    def __init__(self, expansions: list, selection: str = "1"):
        self._expansions = list(expansions)
        self._selection = selection
        self._lock = threading.Lock()
        self.labels: list[str] = []

    def generate(self, prompt: str, max_tokens: int = 0, label: str = "") -> str:
        with self._lock:
            self.labels.append(label)
            if label != "layer_query_expansion":
                return self._selection
            reply = self._expansions.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def expansion_calls(self) -> int:
        return self.labels.count("layer_query_expansion")


def _sampling_service(llm, search=None, **settings) -> tuple[RealDataServices, FakeLayerSearch]:
    search = search or FakeLayerSearch({})
    service = _service(
        layer_search=search, llm=llm, settings=GeodataSettings(**{"layer_expansion_samples": 3, **settings})
    )
    return service, search


class TestExpansionSampling:
    def test_samples_are_merged_and_each_term_searched_once(self):
        llm = _SamplingLlm(["Fahrradluftstation", "StadtRAD, Leihrad", "Bike-Sharing"])
        match = LayerMatch("StadtRAD-Stationen", "2", 0.4)
        service, search = _sampling_service(llm, FakeLayerSearch({"StadtRAD": [match]}))

        assert service.resolve_layer("Fahrradstationen") == match
        assert llm.expansion_calls() == 3
        assert "StadtRAD" in search.queries
        assert len(search.queries) == len(set(search.queries))
        assert search.queries[0] == "Fahrradstationen"

    def test_failing_sample_does_not_hide_the_others(self):
        llm = _SamplingLlm([RuntimeError("boom"), "StadtRAD", "Leihrad"])
        service, search = _sampling_service(llm)
        service.resolve_layer("Fahrradstationen")
        assert sorted(search.queries[1:]) == ["Leihrad", "StadtRAD"]

    def test_all_samples_failing_searches_only_the_query(self):
        llm = _SamplingLlm([RuntimeError("a"), RuntimeError("b"), RuntimeError("c")])
        service, search = _sampling_service(llm)
        service.resolve_layer("Fahrradstationen")
        assert search.queries == ["Fahrradstationen"]

    def test_cap_keeps_the_first_term_of_each_sample(self):
        llm = _SamplingLlm(["A1, A2", "B1, B2", "C1, C2"])
        service, search = _sampling_service(llm, layer_expansion_max_terms=2)
        service.resolve_layer("Fahrradstationen")
        assert search.queries[1:] == ["A1", "B1"]

    def test_merge_drops_the_query_itself_and_duplicates(self):
        # Round-robin: the first sample's own query term is dropped, then the
        # first-seen spelling of the duplicated term wins.
        llm = _SamplingLlm(["fahrradstationen, Kita", "KITA", "Kita"])
        service, search = _sampling_service(llm)
        service.resolve_layer("Fahrradstationen")
        assert search.queries[1:] == ["KITA"]

    def test_every_sample_lands_in_the_run_trace(self):
        import contextvars

        class TracingLlm(_SamplingLlm):
            def generate(self, prompt: str, max_tokens: int = 0, label: str = "") -> str:
                observability.record_llm_call(label, 0.0)
                return super().generate(prompt, max_tokens, label)

        service, _ = _sampling_service(TracingLlm(["A", "B", "C"]))

        def run():
            trace = observability.start_run("thread-x", "run-x")
            service.resolve_layer("Fahrradstationen")
            return trace

        trace = contextvars.copy_context().run(run)
        labels = [call["label"] for call in trace.llm_calls]
        assert labels.count("layer_query_expansion") == 3


class TestSanitizeExpansion:
    @pytest.mark.parametrize(
        ("reply", "expected"),
        [
            ("StadtRAD", ["StadtRAD"]),
            ("Bike + Ride", ["Bike + Ride"]),
            ("„Kita“", ["Kita"]),
            ("1. StadtRAD", ["StadtRAD"]),
            ("StadtRAD.", ["StadtRAD"]),
            ("StadtRAD, Leihrad\nKita", ["StadtRAD", "Leihrad", "Kita"]),
            ("自行车租赁", []),
            ("No—just answer the terms", []),
            ("x" * 60, []),
            ("Hinweis: nur Begriffe", []),
            ("", []),
        ],
    )
    def test_sanitize(self, reply, expected):
        assert _sanitize_expansion(reply) == expected
