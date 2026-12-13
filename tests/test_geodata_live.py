"""Opt-in end-to-end quality test for the real geodata services.

Skipped by default (set ``CWYM_LIVE_TESTS=1`` to run) - this exercises
the real Hamburg layer catalog fetch, real embedding model, real cross-
encoder reranker, and the real Qwen3 server, so it's slow (fetches and
embeds ~6,500 documents, a few minutes) and network-dependent. This is
the actual acceptance test for the feature though: pure text/embedding
similarity cannot bridge "Fahrradstationen" to "StadtRAD" (verified
empirically - see ``real_data_services.py``'s module docstring), so
this must be tested against the real model, not a mock.
"""

import os
import time

import httpx
import pytest

from cwym_agent.city_profile import load_profile
from cwym_agent.geodata.real_data_services import RealDataServices
from cwym_agent.geodata.types import LayerMatch

pytestmark = pytest.mark.skipif(
    os.environ.get("CWYM_LIVE_TESTS") != "1",
    reason="Set CWYM_LIVE_TESTS=1 to run tests against the real geodata services.",
)


@pytest.fixture(scope="module")
def real_data_services() -> RealDataServices:
    service = RealDataServices(load_profile("hamburg"))
    service.warm_up()
    return service


def test_colloquial_bike_sharing_term_resolves_to_stadtrad(real_data_services: RealDataServices):
    """The LLM steps are non-deterministic. Measured end to end for
    "Fahrradstationen" (CHAT-42, 30 runs each, strictly the StadtRAD-Stationen
    layer): main 11/30 (37%, 95% CI 22-54%), this change with one expansion
    sample 19/30 (63%, CI 46-78%). Requiring >= 2 of 8 attempts fails falsely
    in about 3.5% of runs at p=0.5 and well below 1% at p=0.63, while still
    catching a system that never finds it."""
    names = []
    for _ in range(8):
        result = real_data_services.resolve_layer("Fahrradstationen")
        names.append(result.name if result else None)
    hits = [n for n in names if n and "stadtrad-stationen" in n.lower()]
    assert len(hits) >= 2, f"{len(hits)}/8 hits: {names}"


def test_hospital_term_resolves_to_hamburg_hospitals_not_train_station(
    real_data_services: RealDataServices,
):
    result = real_data_services.resolve_layer("Krankenhäuser")

    assert result is not None
    assert "krankenh" in result.name.lower()


def test_kindergarten_term_resolves_to_hamburg_not_neighboring_state(
    real_data_services: RealDataServices,
):
    result = real_data_services.resolve_layer("Kindergärten")

    assert result is not None
    assert "niedersachsen" not in result.name.lower()
    assert "schleswig" not in result.name.lower()


def test_district_names_resolve_to_district_center_not_a_street(real_data_services: RealDataServices):
    resolver = real_data_services.locations

    wandsbek = resolver.resolve("Wandsbek")
    assert wandsbek is not None
    assert wandsbek.name == "Wandsbek"

    altona = resolver.resolve("Altona")
    assert altona is not None
    assert altona.name == "Altona"


def test_layer_scoping_excludes_layers_outside_allowed_ids(
    real_data_services: RealDataServices,
):
    """Section 8: scoping to a portal's own layer ids must actually
    restrict resolution, not just filter cosmetically - resolving with
    an allowed set that excludes the real answer should come back empty
    or with a different (also-allowed) layer, never the excluded one.

    The unscoped answer X is whatever the (non-deterministic) resolution
    returns for "Krankenhäuser"; the scoping assertions are relative to X,
    not to a hard-coded layer id."""

    unscoped = real_data_services.resolve_layer("Krankenhäuser")
    assert unscoped is not None
    assert "krankenh" in unscoped.name.lower()

    scoped_out = real_data_services.resolve_layer("Krankenhäuser", allowed_layer_ids={"18105"})
    assert scoped_out is None or scoped_out.layer_id != unscoped.layer_id

    # A single allowed candidate is returned without asking the LLM.
    scoped_in = real_data_services.resolve_layer("Krankenhäuser", allowed_layer_ids={unscoped.layer_id})
    assert scoped_in is not None
    assert scoped_in.layer_id == unscoped.layer_id


def test_filter_agent_spatial_predicate_narrows_to_district(
    real_data_services: RealDataServices,
):
    """Section 9: FilterAgent's S_INTERSECTS predicate must actually
    restrict results to the given district, not just accept a filter
    param cosmetically. Uses the known real Krankenhäuser OAF layer
    directly (not resolve_layer's free-text search) so this test
    exercises FilterAgent's own CQL2/HTTP behavior deterministically,
    independent of retrieval/disambiguation nondeterminism - already
    covered by the other tests in this file.

    Asserts a strict narrowing (some hospitals, but fewer than the
    citywide total) rather than an exact count: the geocoder's
    "Wandsbek" match is the Bezirk (borough), not the smaller
    Stadtteil of the same name - a real, pre-existing characteristic
    of the geocoder's own district-selection logic, unrelated to
    FilterAgent - so the exact count isn't a stable thing to pin a
    test to."""

    hospitals_oaf_layer = LayerMatch(
        name="Krankenhäuser",
        layer_id="27714",
        confidence=1.0,
        typ="OAF",
        url="https://api.hamburg.de/datasets/v1/krankenhaeuser",
        collection="gesundheit_krankenhaeuser",
    )
    wandsbek = real_data_services.resolve_locations("Wandsbek")[0]
    assert wandsbek.boundary is not None

    # No attribute condition and no location -> nothing to filter by,
    # a legitimate "skip" per FilterAgent's own design (see
    # command_builder.py's _build_filter_commands) - not the same thing
    # as "return every feature unfiltered".
    assert real_data_services.apply_filter("Krankenhäuser", hospitals_oaf_layer, location=None) is None

    citywide_total = httpx.get(
        f"{hospitals_oaf_layer.url}/collections/{hospitals_oaf_layer.collection}/items", params={"limit": 1}
    ).json()["numberMatched"]

    scoped = real_data_services.apply_filter(
        "Krankenhäuser in Wandsbek", hospitals_oaf_layer, location=wandsbek
    )
    assert scoped is not None
    assert 0 < scoped.number_matched < citywide_total
    assert len(scoped.features["features"]) == scoped.number_matched


def test_bare_hamburg_query_uses_city_center(real_data_services: RealDataServices):
    result = real_data_services.resolve_locations("Hamburg")

    assert result == [result[0]]
    assert result[0].name == "Hamburg"
    assert result[0].latitude == 53.5511
    assert result[0].longitude == 9.9937


def test_wfs_layers_without_portal_catalog_have_filterable_hints(real_data_services: RealDataServices):
    hints = real_data_services.describe_layers(["753", "12868"], None)

    for layer_id in ("753", "12868"):
        assert hints[layer_id].filterable and hints[layer_id].fields, layer_id


def test_kitas_in_wandsbek_can_be_counted(real_data_services: RealDataServices):
    layer = real_data_services.layer_search.get("753")
    assert layer is not None and layer.feature_type
    # The address search is flaky (it drops connections now and then).
    locations = []
    for _ in range(4):
        locations = [loc for loc in real_data_services.resolve_locations("Wandsbek") if loc.boundary]
        if locations:
            break
        time.sleep(2)
    assert locations
    location = locations[0]

    result = real_data_services.filter_agent.filter("Kitas in Wandsbek", layer, location)

    assert result is not None
    count = result.number_matched if result.number_matched is not None else len(result.features["features"])
    assert count >= 0
    print(f"Kitas in Wandsbek: {count} (number_matched={result.number_matched})")
