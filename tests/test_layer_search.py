"""Unit tests for ``layer_search.py`` that need no embedding model.
The catalog fetch is tested with its adapter (test_hamburg_layers_es.py).
"""

import pytest

from cwym_agent.geodata.layer_search import LayerSearchService, _layer_id_filter, _match_from_meta
from cwym_agent.geodata.wfs_capabilities import FeatureTypeInfo


class TestLayerIdFilter:
    def test_none_allowed_ids_means_unscoped(self):
        assert _layer_id_filter(None) is None

    def test_builds_haystack_in_filter(self):
        result = _layer_id_filter({"27764", "18105"})

        assert result["field"] == "meta.layer_id"
        assert result["operator"] == "in"
        assert sorted(result["value"]) == ["18105", "27764"]

    def test_coerces_ids_to_strings(self):
        result = _layer_id_filter([1234])

        assert result["value"] == ["1234"]


def test_needs_a_source_or_documents():
    with pytest.raises(ValueError):
        LayerSearchService()



class TestGetById:
    @staticmethod
    def _service() -> LayerSearchService:
        service = LayerSearchService(documents=[])
        service._by_id = {
            "8712": {"layer_id": "8712", "layer_name": "Schulen", "typ": "WFS", "url": "https://x", "collection": None}
        }
        return service

    def test_known_id_is_a_full_confidence_match_with_service_details(self):
        match = self._service().get("8712")

        assert (match.layer_id, match.name, match.typ, match.url, match.confidence) == (
            "8712", "Schulen", "WFS", "https://x", 1.0
        )

    def test_unknown_id_is_none(self):
        assert self._service().get("nope") is None

    def test_nothing_is_known_before_warm_up(self):
        assert LayerSearchService(documents=[]).get("8712") is None


class _StubResolver:
    def __init__(self, info: FeatureTypeInfo | None):
        self.info = info
        self.calls: list[tuple] = []

    def resolve(self, url: str, layer_name: str, hint: str | None = None) -> FeatureTypeInfo | None:
        self.calls.append((url, layer_name, hint))
        return self.info


def _completing(meta: dict, info: FeatureTypeInfo | None) -> tuple[LayerSearchService, _StubResolver]:
    resolver = _StubResolver(info)
    service = LayerSearchService(documents=[], feature_types=resolver)  # type: ignore[arg-type]
    service._by_id = {"1": {"layer_id": "1", "layer_name": "Kitas", "url": "https://x/wfs", **meta}}
    return service, resolver


class TestFeatureTypeCompletion:
    _INFO = FeatureTypeInfo("kitas", "k", "urn:k", "Kitas")

    def test_match_from_meta_carries_the_feature_type(self):
        match = _match_from_meta({"feature_type": "kitas", "feature_ns": "urn:k"}, 1.0)

        assert (match.feature_type, match.feature_ns) == ("kitas", "urn:k")

    def test_get_completes_a_wfs_layer_without_feature_type(self):
        service, resolver = _completing({"typ": "WFS", "feature_type_hint": "kitas"}, self._INFO)

        match = service.get("1")

        assert match is not None and (match.feature_type, match.feature_ns) == ("kitas", "urn:k")
        assert resolver.calls == [("https://x/wfs", "Kitas", "kitas")]

    def test_known_feature_type_is_not_looked_up(self):
        service, resolver = _completing({"typ": "WFS", "feature_type": "a", "feature_ns": "urn:a"}, self._INFO)

        match = service.get("1")

        assert match is not None and match.feature_type == "a"
        assert resolver.calls == []

    def test_non_wfs_is_not_looked_up(self):
        service, resolver = _completing({"typ": "OAF"}, self._INFO)

        service.get("1")

        assert resolver.calls == []

    def test_unresolved_layer_stays_as_it_is(self):
        service, _ = _completing({"typ": "WFS"}, None)

        match = service.get("1")

        assert match is not None and match.feature_type is None

    def test_no_resolver_changes_nothing(self):
        service = LayerSearchService(documents=[])
        service._by_id = {"1": {"layer_id": "1", "layer_name": "K", "typ": "WFS", "url": "https://x"}}

        match = service.get("1")

        assert match is not None and match.feature_type is None
