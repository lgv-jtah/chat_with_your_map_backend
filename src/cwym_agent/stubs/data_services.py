"""Stub data services - a Hamburg test fixture.

Fakes the vector search over Hamburg's ~7,000 geodata layers and the
geodata/urban-data-platform API for location resolution, so the pipeline
shape can be tested without network access. The canned data is Hamburg's
(matching the Hamburg profile, the default); the core's no-city rule
(tests/test_no_city_in_core.py) exempts this package for that reason.

The demo data intentionally mirrors the mock responses that already exist
in the ``chatWithYourMap`` Masterportal addon frontend
(``ChatWithYourMap.vue``), so that swapping the frontend from its own mock
mode to this backend keeps the same demo experience.
"""

from cwym_agent.geodata.actions import detect_action
from cwym_agent.geodata.analysis import Computed
from cwym_agent.geodata.types import (
    ActionMatch,
    AnalysisResult,
    DatasetAnswer,
    FilterResult,
    LayerMatch,
    LocationMatch,
    ResultLayer,
)


# Very small, deterministic "knowledge base" standing in for the real
# vector search over Hamburg's geodata layers and the geodata API.
_LOCATIONS: dict[str, LocationMatch] = {
    "wandsbek": LocationMatch("Wandsbek", 53.5760029, 10.0755348, 0.95),
    "altona": LocationMatch("Altona", 53.5503, 9.9352, 0.95),
    "hamburg": LocationMatch("Hamburg", 53.5511, 9.9937, 0.9),
}

_LAYERS: list[tuple[tuple[str, ...], LayerMatch]] = [
    (
        ("fahrrad", "bike", "fahrräder", "stadtrad"),
        LayerMatch("StadtRAD-Stationen Hamburg", "27764", 0.92),
    ),
    (
        ("krankenhaus", "krankenhäuser", "hospital"),
        LayerMatch("Krankenhäuser Hamburg", "18452", 0.9),
    ),
    (
        ("schule", "schulen", "school"),
        LayerMatch("Schulstandorte Hamburg", "20391", 0.88),
    ),
]

_DEFAULT_LAYER = LayerMatch("Default Layer", "1234", 0.8)
_DEFAULT_LOCATION = LocationMatch("Hamburg", 53.5511, 9.9937, 0.9)


class StubDataServices:
    """Fake replacement for the vector-search + geodata API layer.

    Every method mirrors the shape the real services are expected to
    return, so the pipeline components built against this stub don't need
    to change once real services are wired in - only this class gets
    replaced.
    """

    def resolve_locations(self, query: str) -> list[LocationMatch]:
        lowered = query.lower()

        for keyword, location in _LOCATIONS.items():
            if keyword in lowered:
                return [location]

        return [_DEFAULT_LOCATION]

    def resolve_layer(self, query: str, allowed_layer_ids=None) -> LayerMatch:
        # allowed_layer_ids (Section 8 portal scoping) is accepted for
        # interface parity with RealDataServices but not honored here -
        # this stub's tiny fixed demo catalog doesn't need scoping.
        lowered = query.lower()

        for keywords, layer in _LAYERS:
            if any(keyword in lowered for keyword in keywords):
                return layer

        return _DEFAULT_LAYER

    def point_lookup(
        self, lon: float, lat: float, dataset_key: str | None, tolerance_m: float
    ) -> tuple[str, list[dict]] | None:
        """One canned building at any point, for the one demo dataset."""

        if dataset_key not in (None, "stub_buildings"):
            return None
        geometry = {"type": "Point", "coordinates": [lon, lat]}
        feature = {"id": "B01", "attributes": {"name": "Stub-Gebäude", "baujahr": 1990}, "geometry": geometry}
        return "stub_buildings", [feature]

    def analyze_dataset(
        self, query: str, operation: str, layer: LayerMatch | None, location: LocationMatch | None = None
    ) -> DatasetAnswer:
        # Counting the demo hospital layer: the canned filter result's one
        # hospital. Every other operation needs a declared dataset.
        if operation != "count":
            return DatasetAnswer(operation=operation, status="needs_dataset", layer_name=layer.name if layer else None)
        result = self.apply_filter(query, layer, location)
        if result is None:
            return DatasetAnswer(operation=operation, status="not_filterable", layer_name=layer.name if layer else None)
        features = result.features["features"]
        return DatasetAnswer(
            operation="count", status="ok", computed=Computed("count", total=len(features)),
            layer_id=layer.layer_id, layer_name=layer.name, features=features,
            area_name=location.name if location and location.boundary else None,
        )

    def apply_filter(
        self,
        query: str,
        layer: LayerMatch | None,
        location: LocationMatch | None = None,
        mode: str = "replace",
        prior_conditions: list | None = None,
    ) -> FilterResult | None:
        # Only the demo hospital layer has a canned filtered result, so
        # tests have something concrete (and a non-OAF-shaped fixture)
        # to assert an APPLY_FILTER MapCommand against.
        if layer is None or layer.layer_id != "18452":
            return None

        return FilterResult(
            layer_id=layer.layer_id,
            features={
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "id": 1,
                        "geometry": {"type": "Point", "coordinates": [10.0, 53.55]},
                        "properties": {"name": "Demo-Krankenhaus"},
                    }
                ],
            },
            number_matched=1,
            label=location.name if location else None,
        )

    def analyze(self, query: str, history=None) -> AnalysisResult:
        return AnalysisResult(
            answer="Im Bezirk Altona gibt es 2 StadtRAD-Stationen.",
            layers=[
                ResultLayer(
                    key="stations_altona",
                    label="StadtRAD-Stationen in Altona",
                    role="result",
                    features={
                        "type": "FeatureCollection",
                        "features": [
                            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [9.93, 53.55]}, "properties": {}},
                            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [9.95, 53.56]}, "properties": {}},
                        ],
                    },
                    feature_count=2,
                    total_features=2,
                    geometry_type="Point",
                    bbox=(9.93, 53.55, 9.95, 53.56),
                )
            ],
        )

    def detect_action(self, query: str) -> ActionMatch:
        return detect_action(query)
