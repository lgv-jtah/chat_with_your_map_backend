"""Feature type metadata of the Elasticsearch layer index documents."""

import json
from pathlib import Path

import pytest

from cwym_agent.geodata.adapters.es_layer_index import _feature_type_from_source, _hit_to_document

FIXTURES = Path(__file__).parent / "fixtures"
HAMBURG = json.loads((FIXTURES / "hamburg" / "layers_wfs_hits.json").read_text(encoding="utf-8"))
MUNICH = json.loads((FIXTURES / "munich" / "layers_wfs_hit.json").read_text(encoding="utf-8"))

_NS = "https://registry.gdi-de.org/id/de.hh.up"
_NS_APP = "http://www.deegree.org/app"


def test_hamburg_wfs_hits_carry_the_feature_type():
    metas = [_hit_to_document(source).meta for source in HAMBURG]

    assert [(m["feature_type"], m["feature_ns"]) for m in metas] == [("KitaEinrichtungen", _NS_APP), ("sportstaetten", _NS)]


def test_munich_hit_without_wfs_typ_has_no_feature_type_but_a_hint():
    meta = _hit_to_document(MUNICH).meta

    assert meta["feature_type"] is None and meta["feature_ns"] is None
    assert meta["feature_type_hint"] == "ascend_gebaeude_gfi"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ({"typ": "WFS", "layers": "gsm_wfs:foo"}, ("foo", None)),
        ({"typ": "WFS", "layers": ["gsm_wfs:foo"]}, ("foo", None)),
        ({"typ": "WFS", "layers": "foo", "featureNS": "urn:x"}, ("foo", "urn:x")),
        ({"typ": "WFS", "featureType": "p:bar", "layers": "foo"}, ("bar", None)),
        ({"typ": "WFS", "layers": "a,b"}, (None, None)),
        ({"typ": "WFS", "layers": ["a", "b"]}, (None, None)),
        ({"typ": "WFS"}, (None, None)),
        ({"typ": "WMS", "featureType": "foo", "layers": "foo"}, (None, None)),
        ({"featureType": "foo"}, (None, None)),
    ],
)
def test_feature_type_from_source(source: dict, expected: tuple):
    assert _feature_type_from_source(source) == expected


def test_content_is_unchanged():
    assert _hit_to_document(HAMBURG[1]).content == (
        "Layer: Stammdaten Sportstätten Hamburg\nID: 12868\nTyp: WFS\n"
        "Metadatenname: Stammdaten Hamburger Sportstätten\n"
        "Beschreibung: Der Datensatz enthält die Stammdaten Hamburger Sportstätten.\n"
        "Für jede Sportstätte Hamburg werden dargestellt:\n\n- Name\n"
        "- Adresse (Straße, Hausnummer, PLZ, Ort, Geoposition)\n- Träger\n"
        "- Ausstattungsmerkmale (derzeit nur bei bezirklichen Sportplätzen)\n"
        "Schlagwörter: Bezirkliche Sportstätten, Schulsportstätten, Vereinssportstätten, opendata, EDUC, "
        "Behörde, Landesbehörde, Öffentliche Einrichtung, hmbtg_09_geodaten, Geodaten, hmbtg"
    )
