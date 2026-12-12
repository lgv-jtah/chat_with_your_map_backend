"""Field hints of active layers for the planner (CHAT-43).

A follow-up like "nur die Gymnasien" refers to a *value of a field* of the
layer already on the map. The planner can only tell that apart from a new
layer ("und jetzt die Bibliotheken") if it sees which fields and values
the active layers have. This module finds them - generically, from whatever
the layer's source offers, with no layer- or city-specific knowledge:

- a declared dataset (city profile): its category/ordinal attributes,
- an OGC API Features layer: ``/queryables`` plus a small sample,
- a WFS layer: ``DescribeFeatureType`` plus a sample (``WfsClient.schema``,
  cached and shared with the FilterAgent),
- anything else (e.g. WMS): not filterable, no fields.

Everything read from a service is untrusted text that ends up in the
planning prompt, so values are sanitised and bounded (``sanitize_value``).
The fetch runs in the background with a time budget: a slow service never
blocks planning for longer than ``layer_fields_timeout`` - the hint is then
name-only and the result still fills the cache for the next turn.
"""

import logging
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import partial
from threading import RLock

import httpx

from cwym_agent.city_profile import AttributeConfig
from cwym_agent.geodata.filter_agent import FilterAgent
from cwym_agent.geodata.portal_catalog_resolver import LayerCatalog
from cwym_agent.geodata.settings import GeodataSettings
from cwym_agent.geodata.tier1 import LoadedDataset, category_values
from cwym_agent.geodata.types import LayerMatch, with_details, with_portal_details

logger = logging.getLogger(__name__)

_MAX_VALUE_CHARS = 40
_MAX_RAW_VALUE_CHARS = 60
_MIN_DISTINCT = 2
_MAX_DISTINCT = 12
_MAX_FIELDS = 5
_MAX_VALUES = 8
_MAX_WORKERS = 4

_NAME_PATTERN = re.compile(r"^[\w.äöüÄÖÜß-]{1,40}$")
_NAME_SPLIT = re.compile(r"[_\-.]")
# Whole name tokens that never name a category: identifiers, free text,
# contact data, geometry, coordinates, dates.
_SKIPPED_NAME_TOKENS = frozenset(
    "id gid fid uuid objectid oid nr nummer name strasse str hausnr hausnummer plz adresse anschrift "
    "telefon tel fax email mail url homepage website link www bemerkung beschreibung kommentar text "
    "geom geometry the_geom shape x y lat lon rechtswert hochwert datum date timestamp".split()
)
_NON_VALUE = re.compile(r"https?://|www\.|^\S+@\S+\.\S+$|^\+?\d[\d\s/().-]{6,}$", re.IGNORECASE)
_CATEGORY_TYPES = frozenset({"string", "boolean"})


@dataclass(frozen=True)
class FieldHint:
    name: str
    label: str | None
    values: tuple[str, ...]
    more: bool
    """More values exist than ``values`` lists."""


@dataclass(frozen=True)
class LayerHint:
    layer_id: str
    name: str
    filterable: bool
    fields: tuple[FieldHint, ...] = ()


def sanitize_value(value: object) -> str | None:
    """``value`` as one short, quote-free line safe to put into a prompt,
    or None if nothing is left."""

    text = "".join(" " if ch.isspace() else ch for ch in str(value))
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C")
    text = re.sub(r"[\"`{}]", "", text)
    text = re.sub(r"\s+", " ", text).strip()[:_MAX_VALUE_CHARS].strip()
    return text or None


def _usable_name(name: str) -> str | None:
    clean = sanitize_value(name)
    if clean is None or clean != name or not _NAME_PATTERN.match(clean):
        return None
    if any(token in _SKIPPED_NAME_TOKENS for token in _NAME_SPLIT.split(clean.lower())):
        return None
    return clean


def _hint(name: str, label: str | None, values: Iterable[object], max_values: int) -> FieldHint | None:
    """A field hint from candidate ``values`` (already in display order),
    or None when none survives sanitising."""

    clean: list[str] = []
    for value in values:
        text = sanitize_value(value)
        if text is not None and text not in clean:
            clean.append(text)
    if not clean:
        return None
    return FieldHint(name, sanitize_value(label) if label else None, tuple(clean[:max_values]), len(clean) > max_values)


def _looks_like_category(values: Iterable[str]) -> bool:
    return all(len(v) <= _MAX_RAW_VALUE_CHARS and not _NON_VALUE.search(v) for v in values)


_FLAG_SETS = ({"true", "false"}, {"ja", "nein"}, {"yes", "no"}, {"0", "1"})


def _is_binary(values: list[str]) -> bool:
    """A yes/no style flag (or any two-value field): rarely what a user
    means by "nur die ..."."""

    lowered = {v.strip().lower() for v in values}
    return len(lowered) <= 2 or any(lowered <= flags for flags in _FLAG_SETS)


def _ordered(candidates: list[tuple[int, int, str, list[str]]], max_fields: int, max_values: int) -> list[FieldHint]:
    """Real categories first: flags last, then 3-12 distinct values before
    fewer or more, then schema order."""

    def key(candidate: tuple[int, int, str, list[str]]) -> tuple[bool, int, int]:
        count, position, _, values = candidate
        return _is_binary(values), max(0, 3 - count, count - _MAX_DISTINCT), position

    hints = [_hint(name, None, values, max_values) for _, _, name, values in sorted(candidates, key=key)]
    return [h for h in hints if h is not None][:max_fields]


def select_category_fields(
    field_types: dict[str, str],
    features: list[dict],
    enums: dict[str, list] | None = None,
    max_fields: int = _MAX_FIELDS,
    max_values: int = _MAX_VALUES,
) -> list[FieldHint]:
    """The fields of a layer that hold a small set of category values
    (e.g. a school type), most useful first.

    :param field_types: field -> schema type ("string", "boolean", ...);
        the order is the schema order.
    :param features: a sample of GeoJSON features.
    :param enums: field -> allowed values, where the schema declares them;
        these are taken as they are instead of counting the sample."""

    enums = enums or {}
    candidates: list[tuple[int, int, str, list[str]]] = []
    for position, (name, field_type) in enumerate(field_types.items()):
        clean_name = _usable_name(name)
        if clean_name is None:
            continue
        if enums.get(name):
            values = [str(v) for v in enums[name]]
            if len(set(values)) >= _MIN_DISTINCT and _looks_like_category(values):
                candidates.append((len(set(values)), position, clean_name, values))
            continue
        if field_type.split(":")[-1] not in _CATEGORY_TYPES:
            continue
        counts = Counter(
            text
            for feature in features
            if (value := (feature.get("properties") or {}).get(name)) is not None
            and (text := str(value).strip())
        )
        if not _MIN_DISTINCT <= len(counts) <= _MAX_DISTINCT or not _looks_like_category(counts):
            continue
        candidates.append((len(counts), position, clean_name, sorted(counts, key=lambda v: (-counts[v], v))))

    return _ordered(candidates, max_fields, max_values)


def select_from_examples(
    fields: dict[str, str],
    examples: dict[str, list[str]],
    max_fields: int = _MAX_FIELDS,
    max_values: int = _MAX_VALUES,
) -> list[FieldHint]:
    """Same selection for a WFS schema's ``examples`` (distinct values of
    the small-set string fields, alphabetical - no counts known)."""

    candidates: list[tuple[int, int, str, list[str]]] = []
    for position, (name, field_type) in enumerate(fields.items()):
        values = examples.get(name)
        clean_name = _usable_name(name)
        if clean_name is None or not values or field_type.split(":")[-1] not in _CATEGORY_TYPES:
            continue
        if _MIN_DISTINCT <= len(values) <= _MAX_DISTINCT and _looks_like_category(values):
            candidates.append((len(values), position, clean_name, list(values)))

    return _ordered(candidates, max_fields, max_values)


def _label_de(attribute: AttributeConfig) -> str | None:
    return attribute.label.get("de") or next(iter(attribute.label.values()), None)


def _dataset_hint(layer: LayerMatch, dataset: LoadedDataset) -> LayerHint:
    """Fields from a declared dataset's own config - no request. Category
    values are only known for file datasets (loaded at startup); for a
    service-backed dataset the planner gets the field and its label."""

    attributes = dataset.config.attributes
    known = category_values(dataset.features, attributes) if dataset.features is not None else {}
    fields: list[FieldHint] = []
    for name, attribute in attributes.items():
        if attribute.type == "number" or sanitize_value(name) != name or not _NAME_PATTERN.match(name):
            continue
        label = _label_de(attribute)
        # An ordinal's full order is the point (e.g. the worst class H).
        values = attribute.order if attribute.type == "ordinal" else known.get(name, [])
        cap = _MAX_DISTINCT if attribute.type == "ordinal" else _MAX_VALUES
        fields.append(_hint(name, label, values or [], cap) or FieldHint(name, sanitize_value(label or ""), (), False))
    return LayerHint(layer.layer_id, layer.name, True, tuple(fields[:_MAX_FIELDS]))


def _is_oaf(layer: LayerMatch) -> bool:
    return layer.typ == "OAF" and bool(layer.url and layer.collection)


def _is_wfs(layer: LayerMatch) -> bool:
    return layer.typ == "WFS" and bool(layer.url and layer.feature_type)


@dataclass
class _Outcome:
    hint: LayerHint | None
    """None: the lookup failed."""
    seconds: float


class LayerFieldsService:
    """Field hints for active layers: cached (TTL), fetched in the
    background, bounded by a time budget per planning call."""

    def __init__(
        self,
        settings: GeodataSettings,
        filter_agent: FilterAgent,
        datasets: dict[str, LoadedDataset],
        lookup: Callable[[str], LayerMatch | None],
        http_client: httpx.Client | None = None,
    ):
        """:param lookup: layer id -> the central catalog's entry - the
        service details of an active layer when the portal catalog is
        missing (or lacks them)."""

        self.settings = settings
        self._filter_agent = filter_agent
        self._datasets = datasets
        self._lookup = lookup
        self._http_client = http_client
        self._cache: dict[str, tuple[float, LayerHint]] = {}
        self._inflight: dict[str, Future[_Outcome]] = {}
        self._lock = RLock()
        self._executor = ThreadPoolExecutor(max_workers=_MAX_WORKERS, thread_name_prefix="layer-fields")

    def describe(self, layer_ids: list[str], catalog: LayerCatalog | None) -> dict[str, LayerHint]:
        """Hints for the first ``layer_fields_max_layers`` of ``layer_ids``;
        the others and every layer not ready within the time budget get a
        name-only hint. Layers nothing is known about are left out."""

        hints: dict[str, LayerHint] = {}
        waiting: dict[str, tuple[LayerMatch, Future[_Outcome]]] = {}
        for index, layer_id in enumerate(layer_ids):
            layer = self._resolve(layer_id, catalog)
            if layer is None:
                continue
            if index >= self.settings.layer_fields_max_layers:
                hints[layer_id] = self._name_only(layer)
                continue
            cached = self._cached(layer_id)
            if cached is not None:
                logger.info("layer_fields: %s hit in 0.0s", layer_id)
                hints[layer_id] = cached
                continue
            waiting[layer_id] = (layer, self._submit(layer))

        if waiting:
            wait([future for _, future in waiting.values()], timeout=self.settings.layer_fields_timeout)
        for layer_id, (layer, future) in waiting.items():
            if not future.done():
                logger.info("layer_fields: %s timeout in %.1fs", layer_id, self.settings.layer_fields_timeout)
                hints[layer_id] = self._name_only(layer)
                continue
            outcome = future.result()
            if outcome.hint is None:
                logger.info("layer_fields: %s error in %.1fs", layer_id, outcome.seconds)
                hints[layer_id] = self._name_only(layer)
            else:
                logger.info("layer_fields: %s miss in %.1fs", layer_id, outcome.seconds)
                hints[layer_id] = outcome.hint
        return hints

    def prefetch(self, layer: LayerMatch, catalog: LayerCatalog | None) -> None:
        """Starts the lookup for a just-resolved layer and returns at once."""

        resolved = self._resolve(layer.layer_id, catalog, layer)
        if resolved is not None and self._cached(layer.layer_id) is None:
            self._submit(resolved)

    def _resolve(self, layer_id: str, catalog: LayerCatalog | None, layer: LayerMatch | None = None) -> LayerMatch | None:
        """The layer with the service details of the portal catalog and the
        central catalog filled in, or None if neither knows the id."""

        portal = catalog.get(layer_id) if catalog is not None else None
        central = self._lookup(layer_id)
        base = layer or portal or central
        if base is None:
            return None
        return with_details(with_portal_details(base, portal), central)

    def _cached(self, layer_id: str) -> LayerHint | None:
        entry = self._cache.get(layer_id)
        if entry is not None and time.monotonic() - entry[0] < self.settings.filter_queryables_cache_ttl:
            return entry[1]
        return None

    def _submit(self, layer: LayerMatch) -> Future[_Outcome]:
        with self._lock:
            future = self._inflight.get(layer.layer_id)
            if future is None:
                future = self._executor.submit(self._work, layer)
                self._inflight[layer.layer_id] = future
                future.add_done_callback(partial(self._finish, layer.layer_id))
            return future

    def _finish(self, layer_id: str, future: Future[_Outcome]) -> None:
        # Runs on the worker thread (or inline if already done); the cache
        # fill is what makes a timed-out lookup useful for the next turn.
        with self._lock:
            self._inflight.pop(layer_id, None)
            outcome = future.result()
            if outcome.hint is not None:
                self._cache[layer_id] = (time.monotonic(), outcome.hint)

    def _work(self, layer: LayerMatch) -> _Outcome:
        started = time.monotonic()
        try:
            hint = self._compute(layer)
        except Exception:
            logger.warning("layer_fields: lookup for %s failed", layer.layer_id, exc_info=True)
            hint = None
        return _Outcome(hint, time.monotonic() - started)

    def _name_only(self, layer: LayerMatch) -> LayerHint:
        filterable = _is_oaf(layer) or _is_wfs(layer) or self._dataset_for(layer.layer_id) is not None
        return LayerHint(layer.layer_id, layer.name, filterable)

    def _dataset_for(self, layer_id: str) -> LoadedDataset | None:
        return next((d for d in self._datasets.values() if layer_id in d.config.layer_ids), None)

    def _compute(self, layer: LayerMatch) -> LayerHint | None:
        """The layer's hint, or None if its service could not be read."""

        dataset = self._dataset_for(layer.layer_id)
        if dataset is not None:
            return _dataset_hint(layer, dataset)
        if _is_oaf(layer):
            return self._oaf_hint(layer)
        if _is_wfs(layer):
            return self._wfs_hint(layer)
        return LayerHint(layer.layer_id, layer.name, False)

    def _oaf_hint(self, layer: LayerMatch) -> LayerHint | None:
        assert layer.url and layer.collection
        api_url = layer.url.rstrip("/")
        queryables = self._filter_agent.queryables_cache.get(api_url, layer.collection)
        if queryables is None:
            return None
        try:
            response = (self._http_client or self._filter_agent._client).get(
                f"{api_url}/collections/{layer.collection}/items",
                params={"limit": self.settings.layer_fields_sample_size, "f": "json"},
            )
            response.raise_for_status()
            features = response.json().get("features") or []
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("layer_fields: sample of %s failed (%s)", layer.layer_id, exc)
            return None
        types = {name: str(schema.get("type", "")) for name, schema in queryables.items()}
        enums = {name: schema["enum"] for name, schema in queryables.items() if isinstance(schema.get("enum"), list)}
        return LayerHint(layer.layer_id, layer.name, True, tuple(select_category_fields(types, features, enums)))

    def _wfs_hint(self, layer: LayerMatch) -> LayerHint | None:
        assert layer.url and layer.feature_type
        schema = self._filter_agent.wfs.schema(layer.url.split("?")[0], layer.feature_type)
        if schema is None:
            return None
        return LayerHint(layer.layer_id, layer.name, True, tuple(select_from_examples(schema.fields, schema.examples)))
