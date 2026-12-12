"""WFS feature type lookup from a service's GetCapabilities.

Layer catalogs that don't name a WFS layer's feature type (only the
service URL) are completed from the service itself, so FilterAgent can
query the layer. Only called for the layer the user is working with,
never while searching the catalog.
"""

import logging
import re
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from io import BytesIO

import httpx

from cwym_agent.geodata.settings import GeodataSettings

logger = logging.getLogger(__name__)

_CAPABILITIES_TIMEOUT = 10.0
# A failed lookup is retried after this long, not on every request.
_FAILURE_TTL = 60.0


@dataclass(frozen=True)
class FeatureTypeInfo:
    name: str
    """The feature type name without namespace prefix."""
    prefix: str | None
    namespace: str | None
    title: str | None


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_feature_types(xml: bytes | str) -> list[FeatureTypeInfo]:
    """The feature types a GetCapabilities response lists ([] if the
    response isn't parseable)."""

    data = xml.encode("utf-8") if isinstance(xml, str) else xml
    namespaces: dict[str, str] = {}
    types: list[tuple[str, str | None]] = []
    try:
        # Namespace declarations may sit on the Name element itself
        # (deegree), so the prefix map is collected over the whole document.
        for event, node in ET.iterparse(BytesIO(data), events=("start-ns", "end")):
            if event == "start-ns":
                prefix, uri = node
                namespaces[prefix] = uri
            elif _local(node.tag) == "FeatureType":
                name = next((c.text for c in node if _local(c.tag) == "Name" and c.text), None)
                title = next((c.text for c in node if _local(c.tag) == "Title" and c.text), None)
                if name:
                    types.append((name.strip(), title.strip() if title else None))
    except ET.ParseError:
        logger.warning("WFS capabilities are not valid XML", exc_info=True)
        return []

    result = []
    for qualified, title in types:
        prefix, _, name = qualified.rpartition(":")
        result.append(FeatureTypeInfo(name, prefix or None, namespaces.get(prefix) if prefix else None, title))
    return result


def _normalise(text: str | None) -> str:
    return " ".join(re.sub(r"[_\-]", " ", text or "").casefold().split())


def select_feature_type(
    types: list[FeatureTypeInfo], layer_name: str, hint: str | None = None
) -> FeatureTypeInfo | None:
    """The feature type of a layer: the hint if it names one, the only
    type of the service, or the one type whose title or name equals the
    layer name - None when that is ambiguous (a wrong guess would filter
    the wrong data)."""

    if hint:
        named = [t for t in types if t.name == hint]
        if len(named) == 1:
            return named[0]
    if len(types) == 1:
        return types[0]
    wanted = _normalise(layer_name)
    if wanted:
        matching = [t for t in types if wanted in (_normalise(t.title), _normalise(t.name))]
        if len(matching) == 1:
            return matching[0]
    return None


class WfsFeatureTypeResolver:
    """Finds a layer's feature type in its WFS's GetCapabilities (cached
    per service)."""

    def __init__(self, settings: GeodataSettings, http_client: httpx.Client):
        self._ttl = settings.filter_queryables_cache_ttl
        self._client = http_client
        self._cache: dict[str, tuple[float, list[FeatureTypeInfo] | None]] = {}
        self._lock = threading.Lock()

    def resolve(self, url: str, layer_name: str, hint: str | None = None) -> FeatureTypeInfo | None:
        types = self._types(url)
        return select_feature_type(types, layer_name, hint) if types else None

    def _types(self, url: str) -> list[FeatureTypeInfo] | None:
        key = url.split("?")[0]
        with self._lock:
            entry = self._cache.get(key)
        if entry is not None:
            age = time.monotonic() - entry[0]
            if age < (self._ttl if entry[1] is not None else _FAILURE_TTL):
                return entry[1]

        types: list[FeatureTypeInfo] | None
        try:
            response = self._client.get(
                key,
                params={"SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetCapabilities"},
                timeout=_CAPABILITIES_TIMEOUT,
            )
            response.raise_for_status()
            types = parse_feature_types(response.content) or None
        except httpx.HTTPError as exc:
            logger.warning("WFS GetCapabilities of %s failed: %s", key, exc)
            types = None
        with self._lock:
            self._cache[key] = (time.monotonic(), types)
        return types
