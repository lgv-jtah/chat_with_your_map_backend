"""WFS feature type lookup from GetCapabilities (deegree and GeoServer fixtures)."""

from pathlib import Path

import httpx

from cwym_agent.geodata import wfs_capabilities
from cwym_agent.geodata.settings import GeodataSettings
from cwym_agent.geodata.wfs_capabilities import (
    FeatureTypeInfo,
    WfsFeatureTypeResolver,
    parse_feature_types,
    select_feature_type,
)

FIXTURES = Path(__file__).parent / "fixtures"
DEEGREE = (FIXTURES / "hamburg" / "wfs_capabilities_deegree.xml").read_bytes()
GEOSERVER = (FIXTURES / "munich" / "wfs_capabilities_geoserver.xml").read_bytes()
URL = "https://wfs.example/ows"


class TestParse:
    def test_deegree_prefix_declared_on_the_name(self):
        types = parse_feature_types(DEEGREE)

        assert [t.name for t in types] == ["e_kita_500", "e_kita_100"]
        assert types[-1].prefix == "de.hh.up"
        assert types[-1].namespace == "https://registry.gdi-de.org/id/de.hh.up"

    def test_geoserver_names_without_prefix_and_namespace_resolved(self):
        types = parse_feature_types(GEOSERVER)

        assert types[0] == FeatureTypeInfo(
            "ascend_gebaeude_gfi_wfs", "gsm_wfs", "gsm_wfs", "ASCEND Gebäudeinfo GFI | building information"
        )
        assert all(":" not in t.name for t in types)

    def test_unresolvable_prefix_gives_no_namespace(self):
        xml = "<Caps><FeatureTypeList><FeatureType><Name>x:foo</Name></FeatureType></FeatureTypeList></Caps>"

        assert parse_feature_types(xml) == [FeatureTypeInfo("foo", "x", None, None)]

    def test_broken_xml_gives_nothing(self):
        assert parse_feature_types("<a><b>") == []


def _types() -> list[FeatureTypeInfo]:
    return [
        FeatureTypeInfo("kita_stamm", "ns", "urn:ns", "Kitas Hamburg"),
        FeatureTypeInfo("schulen", "ns", "urn:ns", "Schulen"),
    ]


class TestSelect:
    def test_hint_naming_a_type_wins(self):
        assert select_feature_type(_types(), "irgendwas", "schulen") == _types()[1]

    def test_unknown_hint_is_ignored(self):
        assert select_feature_type(_types(), "Kitas_Hamburg", "foo") == _types()[0]

    def test_only_one_type(self):
        assert select_feature_type(_types()[:1], "egal") == _types()[0]

    def test_title_match_is_normalised(self):
        assert select_feature_type(_types(), "  kitas-hamburg ") == _types()[0]

    def test_name_match(self):
        assert select_feature_type(_types(), "Kita Stamm") == _types()[0]

    def test_no_match_is_none(self):
        assert select_feature_type(_types(), "Kindertagesstätten") is None

    def test_ambiguous_match_is_none(self):
        types = [FeatureTypeInfo("a", None, None, "Schulen"), FeatureTypeInfo("b", None, None, "schulen")]

        assert select_feature_type(types, "Schulen") is None


def _resolver(handler) -> WfsFeatureTypeResolver:
    return WfsFeatureTypeResolver(
        GeodataSettings(filter_queryables_cache_ttl=3600.0), httpx.Client(transport=httpx.MockTransport(handler))
    )


class TestResolver:
    def test_one_request_per_service_regardless_of_query(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, content=GEOSERVER)

        resolver = _resolver(handler)
        first = resolver.resolve(URL + "?a=1", "ASCEND Gebäudeinfo GFI | building information")
        second = resolver.resolve(URL + "?b=2", "ASCEND Gebäudeinfo GFI | building information")

        assert first is not None and first.name == "ascend_gebaeude_gfi_wfs" and first == second
        assert len(requests) == 1
        assert requests[0].url.params["REQUEST"] == "GetCapabilities"
        assert requests[0].url.params["VERSION"] == "2.0.0"

    def test_failure_is_retried_only_after_the_failure_ttl(self, monkeypatch):
        now = [1000.0]
        monkeypatch.setattr(wfs_capabilities.time, "monotonic", lambda: now[0])
        calls: list[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(1)
            return httpx.Response(500)

        resolver = _resolver(handler)
        assert resolver.resolve(URL, "x") is None
        assert resolver.resolve(URL, "x") is None
        assert len(calls) == 1
        now[0] += wfs_capabilities._FAILURE_TTL + 1
        assert resolver.resolve(URL, "x") is None
        assert len(calls) == 2

    def test_timeout_gives_none(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        assert _resolver(handler).resolve(URL, "x") is None

    def test_broken_xml_gives_none(self):
        assert _resolver(lambda request: httpx.Response(200, content=b"<a><b>")).resolve(URL, "x") is None
