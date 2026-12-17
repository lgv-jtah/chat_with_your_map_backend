"""Client for the UDP agent (cmym-agent-architecture.md Section 13).

The UDP agent is a separate, independently deployed Haystack pipeline
(``udp-chatbot`` repo, self-hosted Hayhooks) that answers analytical
questions about the Urban Data Platform's data: counts, areas, nearest
features, comparisons. CWYM calls it as its slowest sub-agent, only for
questions its own show/filter/navigate tools can't answer.

The contract is the UDP agent's own public API, nothing CWYM-specific:
``POST /{pipeline}/run`` with ``include_map_layers=true`` returns
``{"result": {"answer": str, "status": str, "map_layers": {key: layer}}}``.
Each layer is a WGS84 GeoJSON FeatureCollection the UDP Execution Agent
chose to publish (its ``publish_map_layer`` tool). Current UDP versions
send it by reference (metadata plus a ``geojson_id``) and CWYM fetches the
GeoJSON from ``GET /{pipeline}/geojson/{id}``; older ones inline it under
``features``, which is still accepted. Layers are untrusted input here
like any other remote response: malformed entries are dropped, not passed
on to the map.
"""

import concurrent.futures
import contextvars
import dataclasses
import json
import logging
import re
import time
from collections.abc import Callable

import httpx

from cwym_agent import observability
from cwym_agent.geodata.http_retry import send_with_retry
from cwym_agent.geodata.settings import GeodataSettings
from cwym_agent.geodata.types import AnalysisResult, ResultLayer

Extent = tuple[float, float, float, float]

logger = logging.getLogger(__name__)

_ROLES = ("result", "context")

# UDP geojson ids are uuid4; validating keeps a hostile response from
# steering the GET to another path or host.
_GEOJSON_ID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
MAX_LAYER_FEATURES = 2000
_MAX_LAYERS = 5
_FETCH_TIMEOUT = 30.0

# (key, geojson_id) pairs in -> {key: parsed GeoJSON or None} out.
LayerFetcher = Callable[[list[tuple[str, str]]], dict[str, object | None]]


def format_history_and_query(query: str, history: list[tuple[str, str]]) -> str:
    """The single string the UDP pipeline's DeepsetChatHistoryParser
    expects - same format as the UDP repo's own evaluation client
    (``evaluation/clients/hayhooks.py``)."""

    messages = [{"role": role, "content": text} for role, text in history]
    return f"Chat History: {json.dumps(messages, ensure_ascii=False)} Current Question: {query}"


def _positions(coordinates):
    """Every [x, y, ...] position in a GeoJSON ``coordinates`` array,
    whatever its nesting depth (Point through MultiPolygon)."""

    if not isinstance(coordinates, list) or not coordinates:
        return
    if isinstance(coordinates[0], (int, float)):
        yield coordinates
        return
    for item in coordinates:
        yield from _positions(item)


def _bbox_within(feature_list: list, extent: Extent):
    """The layer's bbox, computed from its own coordinates rather than
    trusting the UDP agent's ``bbox`` field - and only from positions
    inside ``extent`` (the city's). Found live: the StadtRAD dataset has a
    station at [0, 0] ("Bahnhof Dammtor"), so a buffer-around-stations
    analysis published a polygon at Null Island and the union bbox ran
    from the Gulf of Guinea to the city - ZOOM_TO_EXTENT then left the
    map showing nothing useful. Out-of-extent geometry is still drawn,
    it just doesn't drive the zoom."""

    min_x, min_y, max_x, max_y = extent
    xs: list[float] = []
    ys: list[float] = []
    for feature in feature_list:
        geometry = feature.get("geometry") if isinstance(feature, dict) else None
        if not isinstance(geometry, dict):
            continue
        for position in _positions(geometry.get("coordinates")):
            try:
                x, y = float(position[0]), float(position[1])
            except (IndexError, TypeError, ValueError):
                continue
            if min_x <= x <= max_x and min_y <= y <= max_y:
                xs.append(x)
                ys.append(y)
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _layer_from_features(key: str, raw_meta: dict, features, extent: Extent) -> ResultLayer | None:
    """Validates a GeoJSON FeatureCollection and combines it with the
    layer's metadata. The response ``bbox`` is never used."""

    if not isinstance(features, dict) or features.get("type") != "FeatureCollection":
        return None
    original = features.get("features")
    if not isinstance(original, list) or not original:
        return None
    feature_list = [f for f in original if isinstance(f, dict) and isinstance(f.get("geometry"), dict)]
    if not feature_list:
        return None

    truncated = bool(raw_meta.get("truncated", False))
    total = max(_as_int(raw_meta.get("total_features")), len(original))
    if len(feature_list) > MAX_LAYER_FEATURES:
        feature_list = feature_list[:MAX_LAYER_FEATURES]
        truncated = True
    if len(feature_list) != len(original):
        features = {**features, "features": feature_list}

    role = raw_meta.get("role") if raw_meta.get("role") in _ROLES else "result"
    geometry_type = raw_meta.get("geometry_type")
    return ResultLayer(
        key=str(key),
        label=str(raw_meta.get("label") or key),
        role=role,
        features=features,
        feature_count=len(feature_list),
        total_features=total,
        truncated=truncated,
        geometry_type=geometry_type if isinstance(geometry_type, str) else None,
        bbox=_bbox_within(feature_list, extent),
    )


def _as_int(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _parse_layer(key: str, raw, extent: Extent) -> ResultLayer | None:
    """A layer with its GeoJSON inline under ``features`` (older UDP)."""

    if not isinstance(raw, dict):
        return None
    return _layer_from_features(key, raw, raw.get("features"), extent)


def _in_ring(x: float, y: float, ring: list) -> bool:
    """Ray casting point-in-ring test (boundary cases don't matter here)."""

    inside = False
    for (x1, y1, *_), (x2, y2, *_) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _polygons(geometry) -> list | None:
    """A Polygon/MultiPolygon's polygons (lists of rings), or None for
    any other geometry type."""

    if not isinstance(geometry, dict):
        return None
    coordinates = geometry.get("coordinates")
    if not isinstance(coordinates, list):
        return None
    if geometry.get("type") == "Polygon":
        return [coordinates]
    if geometry.get("type") == "MultiPolygon":
        return coordinates
    return None


def _contains_any(polygons: list, points: list[tuple[float, float]]) -> bool:
    for polygon in polygons:
        try:
            outer, holes = polygon[0], polygon[1:]
            xs = [p[0] for p in outer]
            ys = [p[1] for p in outer]
        except (IndexError, TypeError):
            continue
        min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
        for x, y in points:
            if not (min_x <= x <= max_x and min_y <= y <= max_y):
                continue
            if _in_ring(x, y, outer) and not any(_in_ring(x, y, hole) for hole in holes):
                return True
    return False


def _filter_context_layers(layers: list[ResultLayer], extent: Extent) -> list[ResultLayer]:
    """Drop context-layer polygons that contain none of the result
    features - a safety net for proximity questions. Found live: despite
    the UDP prompt's rule to publish only matched reference features, a
    "Schulen im Umkreis von 200m zu einer Fahrradstation" run still
    published a buffer around all 358 stations as context, so the map
    showed every station instead of the 77 with a school nearby.

    Only Polygon/MultiPolygon features are filtered (a point context
    layer, e.g. all stations as points, has no area to test against);
    a layer is left untouched if filtering would remove every polygon,
    so context that legitimately contains no result (e.g. a district
    boundary next to results outside it) still shows."""

    points: list[tuple[float, float]] = []
    for layer in layers:
        if layer.role != "result":
            continue
        for feature in layer.features.get("features", []):
            geometry = feature.get("geometry") if isinstance(feature, dict) else None
            if isinstance(geometry, dict):
                for position in _positions(geometry.get("coordinates")):
                    try:
                        points.append((float(position[0]), float(position[1])))
                    except (IndexError, TypeError, ValueError):
                        continue
    if not points:
        return layers

    filtered = []
    for layer in layers:
        if layer.role != "context":
            filtered.append(layer)
            continue
        feature_list = layer.features["features"]
        kept, kept_polygons, dropped = [], 0, 0
        for feature in feature_list:
            polygons = _polygons(feature.get("geometry") if isinstance(feature, dict) else None)
            if polygons is None:
                kept.append(feature)
            elif _contains_any(polygons, points):
                kept.append(feature)
                kept_polygons += 1
            else:
                dropped += 1
        if dropped == 0 or kept_polygons == 0:
            filtered.append(layer)
            continue
        logger.info(
            "udp_analysis: context layer %r - dropped %d of %d polygons containing no result feature",
            layer.key,
            dropped,
            len(feature_list),
        )
        filtered.append(
            dataclasses.replace(
                layer,
                features={**layer.features, "features": kept},
                feature_count=len(kept),
                total_features=len(kept),
                bbox=_bbox_within(kept, extent),
            )
        )
    return filtered


def _drop(key: str, reason: str) -> None:
    logger.info("udp_analysis: dropping map layer %r (%s)", key, reason)
    observability.note(f"udp_analysis: layer {key} dropped ({reason})")


def _empty_answer() -> AnalysisResult:
    # Seen live: UDP answered 200 after ~6 min with an empty answer; an empty
    # reply would show nothing in the chat, so it gets the failure reply.
    observability.note("udp_analysis: empty answer")
    return AnalysisResult(answer=None, error="UDP agent returned an empty answer")


def parse_response(data, extent: Extent, fetch: LayerFetcher | None = None) -> AnalysisResult:
    """Hayhooks wraps ``run_api_async``'s return value under ``result``.
    A plain-string result means a UDP deployment without map-layer
    support - still a valid answer, just nothing to draw.

    :param extent: the city's WGS84 extent; only geometry inside it
        drives a layer's zoom ``bbox``.
    :param fetch: resolves ``geojson_id`` references; without it,
        by-reference layers are dropped."""

    result = data.get("result") if isinstance(data, dict) else None
    if isinstance(result, str):
        return AnalysisResult(answer=result) if result.strip() else _empty_answer()
    if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
        return AnalysisResult(answer=None, error="unexpected response shape from the UDP agent")

    answer = result["answer"]
    if not answer.strip():
        return _empty_answer()
    status = result.get("status")
    if status == "error":
        observability.note("udp_analysis: status error")
        return AnalysisResult(answer=None, error=f"UDP agent status error: {answer[:200]}")
    if status == "clarification":
        return AnalysisResult(answer=answer)

    raw_layers = result.get("map_layers") or {}
    if not isinstance(raw_layers, dict):
        return AnalysisResult(answer=answer)

    # Order follows map_layers; an entry is either parsed now (inline) or
    # waits for its fetched GeoJSON (by reference).
    entries: list[tuple[str, dict, ResultLayer | None]] = []
    refs: list[tuple[str, str]] = []
    for key, raw in list(raw_layers.items())[:_MAX_LAYERS]:
        if not isinstance(raw, dict):
            _drop(str(key), "malformed")
        elif "features" in raw:
            layer = _parse_layer(key, raw, extent)
            if layer is None:
                _drop(str(key), "malformed or empty GeoJSON")
            else:
                entries.append((str(key), raw, layer))
        elif "geojson_id" in raw:
            geojson_id = raw["geojson_id"]
            if not isinstance(geojson_id, str) or not _GEOJSON_ID.match(geojson_id):
                _drop(str(key), "invalid geojson_id")
            else:
                entries.append((str(key), raw, None))
                refs.append((str(key), geojson_id))
        else:
            _drop(str(key), "malformed")

    fetched = fetch(refs) if refs and fetch else {}
    layers: list[ResultLayer] = []
    for key, raw, layer in entries:
        if layer is None:
            payload = fetched.get(key)
            if payload is None:
                _drop(key, "fetch failed")
                continue
            layer = _layer_from_features(key, raw, payload, extent)
            if layer is None:
                _drop(key, "malformed or empty GeoJSON")
                continue
        layers.append(layer)
    return AnalysisResult(answer=answer, layers=_filter_context_layers(layers, extent))


class UdpAnalysisClient:
    def __init__(
        self, extent: Extent, settings: GeodataSettings | None = None, http_client: httpx.Client | None = None
    ):
        """:param extent: the city's WGS84 extent (profile ``extent``)."""

        self.extent = extent
        self.settings = settings or GeodataSettings()
        self._client = http_client or httpx.Client(timeout=self.settings.udp_agent_timeout)
        base = self.settings.udp_agent_url.rstrip("/")
        self._endpoint = f"{base}/{self.settings.udp_agent_pipeline}/run"
        self._geojson_url = f"{base}/{self.settings.udp_agent_pipeline}/geojson"

    def _fetch_one(self, geojson_id: str, timeout: float) -> dict | None:
        try:
            response = send_with_retry(
                self._client,
                "GET",
                f"{self._geojson_url}/{geojson_id}",
                retry_404=False,
                budget=timeout,
                timeout=timeout,
                headers={"Accept": "application/geo+json, application/json"},
            )
            if not response.is_success:
                logger.warning("udp_analysis: geojson %s fetch returned HTTP %d", geojson_id, response.status_code)
                return None
            payload = response.json()
        except httpx.HTTPError as exc:
            logger.warning("udp_analysis: geojson %s fetch failed (%s)", geojson_id, type(exc).__name__)
            return None
        except ValueError:
            logger.warning("udp_analysis: geojson %s is not JSON", geojson_id)
            return None
        return payload if isinstance(payload, dict) else None

    def _fetch_layers(self, refs: list[tuple[str, str]], deadline: float) -> dict[str, dict | None]:
        """Fetches all referenced GeoJSON in parallel within the overall
        ``deadline`` (a ``time.monotonic`` value); failures map to None."""

        remaining = deadline - time.monotonic()
        if remaining <= 1:
            observability.note("udp_analysis: no time left to fetch layers")
            return {key: None for key, _ in refs}
        per_fetch = min(_FETCH_TIMEOUT, remaining)
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(len(refs), _MAX_LAYERS))
        # Each worker gets its own context copy: one Context can't be entered twice at once.
        futures = {
            key: pool.submit(contextvars.copy_context().run, self._fetch_one, geojson_id, per_fetch)
            for key, geojson_id in refs
        }
        concurrent.futures.wait(futures.values(), timeout=remaining)
        # Don't block on a fetch that is still hanging; it ends at its own timeout.
        pool.shutdown(wait=False, cancel_futures=True)
        return {key: future.result() if future.done() else None for key, future in futures.items()}

    def analyze(self, query: str, history: list[tuple[str, str]] | None = None) -> AnalysisResult:
        recent = (history or [])[-self.settings.udp_agent_history_messages :]
        deadline = time.monotonic() + self.settings.udp_agent_timeout
        try:
            # Multipart form, as current Hayhooks expects for /run.
            response = self._client.post(
                self._endpoint,
                data={"query": format_history_and_query(query, recent), "include_map_layers": "true"},
            )
            response.raise_for_status()
            result = parse_response(
                response.json(), self.extent, fetch=lambda refs: self._fetch_layers(refs, deadline)
            )
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("udp_analysis: UDP agent request failed (%s)", exc)
            return AnalysisResult(answer=None, error=str(exc) or type(exc).__name__)

        logger.info(
            "udp_analysis: answer %d chars, layers %r, truncated %r",
            len(result.answer or ""),
            [(layer.key, layer.role, layer.feature_count) for layer in result.layers],
            [layer.key for layer in result.layers if layer.truncated],
        )
        return result
