"""Portal catalog values keep priority over the layer's own."""

from cwym_agent.components.agent_executor import AgentExecutorComponent
from cwym_agent.geodata.real_data_services import RealDataServices
from cwym_agent.geodata.types import LayerMatch, LocationMatch, with_portal_details


def _layer(**kwargs) -> LayerMatch:
    return LayerMatch("Kitas", "1", 1.0, **kwargs)


class TestWithPortalDetails:
    def test_portal_feature_type_wins(self):
        layer = _layer(feature_type="alt", feature_ns="urn:alt")

        merged = with_portal_details(layer, _layer(feature_type="neu", feature_ns="urn:neu"))

        assert (merged.feature_type, merged.feature_ns) == ("neu", "urn:neu")

    def test_portal_without_namespace_keeps_the_layers_namespace(self):
        layer = _layer(feature_type="alt", feature_ns="urn:alt")

        merged = with_portal_details(layer, _layer(feature_type="neu"))

        assert (merged.feature_type, merged.feature_ns) == ("neu", "urn:alt")

    def test_layer_value_kept_without_portal(self):
        layer = _layer(feature_type="alt")

        assert with_portal_details(layer, None) is layer

    def test_portal_without_feature_type_keeps_the_layers(self):
        merged = with_portal_details(_layer(feature_type="alt"), _layer(typ="WFS", url="https://x"))

        assert merged.feature_type == "alt" and merged.typ == "WFS" and merged.url == "https://x"

    def test_other_fields_only_fill_gaps(self):
        merged = with_portal_details(_layer(typ="WFS", url="https://a"), _layer(typ="OAF", url="https://b", collection="c"))

        assert (merged.typ, merged.url, merged.collection) == ("WFS", "https://a", "c")


class _Search:
    def complete(self, match: LayerMatch) -> LayerMatch:
        from dataclasses import replace

        return replace(match, feature_type="kitas")


def _services(search: object) -> RealDataServices:
    services = RealDataServices.__new__(RealDataServices)
    services.layer_search = search  # type: ignore[assignment]
    return services


class TestCompletion:
    _LAYER = _layer(typ="WFS", url="https://x/wfs")
    _RESULTS = {
        "layer_resolver": _LAYER,
        "location_extractor": [LocationMatch("Wandsbek", 53.5, 10.0, 1.0, boundary={"type": "Polygon"})],
    }

    def test_implicit_filter_after_completion_without_portal_catalog(self):
        services = _services(_Search())

        query = AgentExecutorComponent._implicit_filter_query([], self._RESULTS, None, services.complete_layer)

        assert query == "Kitas in Wandsbek"

    def test_not_filterable_without_completion(self):
        assert AgentExecutorComponent._implicit_filter_query([], self._RESULTS, None) is None

    def test_search_double_without_complete_changes_nothing(self):
        assert _services(object()).complete_layer(self._LAYER) is self._LAYER
