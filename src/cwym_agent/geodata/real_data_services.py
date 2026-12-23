"""``RealDataServices``: the ``DataServices`` the pipeline runs with.

Combines ``LocationResolver`` (place -> coordinates and outline) and
``LayerSearchService`` (loose term -> official layer name), both fed by
the city's data source adapters, plus ``FilterAgent`` and the analysis
agent, behind the ``DataServices`` interface ``AgentExecutorComponent``
calls.

Layer resolution needs two LLM-assisted steps on top of
``LayerSearchService``'s retrieval, not just retrieval alone: text/
embedding similarity cannot bridge colloquial German terms to a city's
official layer names when they share no lexical overlap - e.g.
"Fahrradstationen" scores far closer to "Fahrradluftstationen" (bike
air-pump stations) than to the actually-correct "StadtRAD-Stationen"
(a bike-sharing brand name) under both embedding
cosine similarity and cross-encoder reranking, and "StadtRAD" doesn't
even make the top ~40 retrieved candidates for that query - verified
empirically against the real layer catalog. Qwen3 already has the
world knowledge to make this connection (it did so unprompted during
earlier pipeline testing), so:

1. Qwen3 first proposes likely official term(s) for the query (query
   expansion, e.g. "Fahrradstationen" -> "StadtRAD"); those terms are
   searched too, alongside the original query, and results merged by
   rank fusion with the user's query weighted double (cross-encoder
   scores are not comparable across queries) -
   searching "StadtRAD" directly resolves it with ~0.97 confidence.
2. Qwen3 then picks the actual best match from the merged candidate
   shortlist (disambiguation), since expansion alone can still surface
   multiple plausible candidates.
"""

import logging
import contextvars
import re
import unicodedata
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import httpx

from cwym_agent.city_profile import CityProfile, FileSourceConfig, WfsSourceConfig
from cwym_agent.geodata.actions import detect_action
from cwym_agent.geodata.adapters import build_boundary_source, build_geocoder, build_layer_catalog_source
from cwym_agent.geodata.dataset_terms import DatasetTermIndex, TermHit
from cwym_agent.geodata.filter_agent import FilterAgent
from cwym_agent.geodata.layer_fields import LayerFieldsService, LayerHint
from cwym_agent.geodata.layer_search import LayerSearchService
from cwym_agent.geodata.locations import LocationResolver
from cwym_agent.geodata.portal_catalog_resolver import LayerCatalog
from cwym_agent.geodata.settings import GeodataSettings
from cwym_agent.geodata.types import (
    ActionMatch,
    AnalysisResult,
    DatasetAnswer,
    FilterResult,
    LayerMatch,
    LocationMatch,
)
from cwym_agent.geodata.tier1 import LoadedDataset, Tier1Analyzer, category_values, load_datasets
from cwym_agent.geodata.udp_analysis import UdpAnalysisClient
from cwym_agent.geodata.wfs_capabilities import WfsFeatureTypeResolver
from cwym_agent.llm.qwen3_client import Qwen3Client

logger = logging.getLogger(__name__)

# Reciprocal rank fusion (CHAT-38): raw cross-encoder scores of different
# queries are not comparable, so terms are merged by rank, not score.
_RRF_K = 60
_RRF_USER_QUERY_WEIGHT = 2.0  # the user's own query; expansion terms weigh 1.0


_LAYER_SELECTION_PROMPT_TEMPLATE = (
    "Du hilfst dabei, aus einer Liste von Kandidaten-Kartenebenen die am "
    "besten passende für eine Nutzeranfrage auszuwählen. Der Kontext ist "
    "ausschließlich die {official_name} - bevorzuge Ebenen, "
    "die sich auf {city} beziehen, gegenüber gleichnamigen Ebenen zu "
    "anderen Bundesländern oder Regionen (z.B. {neighbouring_regions}). "
    "Wenn eine Ebene den gesuchten Begriff der Anfrage (oder eine Form "
    "davon) im Namen trägt und die gesuchten Objekte selbst zeigt (z.B. "
    "ihre Standorte), wähle diese Ebene, auch wenn sie nicht perfekt passt "
    "oder es mehrere ähnliche gibt. "
    "Antworte NUR mit der Nummer der am besten passenden Ebene. Antworte "
    "nur dann mit 0, wenn keine der Ebenen das Thema der Anfrage "
    "betrifft.\n\n"
    "Anfrage: {query}\n\n"
    "Kandidaten:\n{candidates}"
)

# Only added when a candidate was injected from a dataset term (CHAT-47).
_DATASET_HINT_SENTENCE = (
    "\n\nEin Kandidat mit „Enthält Werte“ führt den genannten Wert als "
    "Merkmal seiner Objekte – nenne ihn, wenn die Anfrage diesen Wert "
    "nennt, statt 0."
)

_QUERY_EXPANSION_PROMPT_TEMPLATE = (
    "Du hilfst dabei, für eine Nutzeranfrage passende Suchbegriffe für "
    "{city_genitive} offiziellen Geodaten-Katalog zu finden. Überlege, unter "
    "welchem Namen das gesuchte Angebot in {city} tatsächlich katalogisiert "
    "ist: die offizielle Bezeichnung, ein örtlicher Eigenname, der Marken- "
    "oder Systemname des Betreibers oder ein Fachbegriff - nicht bloß ein "
    "Synonym der Anfrage. Nenne bis zu 3 solche Begriffe, den "
    "wahrscheinlichsten zuerst (z.B. \"{official_term}\" für \"{term}\", "
    "weil {official_term_reason} offiziell so heißt). Antworte NUR mit "
    "den Begriffen, kommagetrennt, ohne weitere Erklärung.\n\n"
    "Anfrage: {query}"
)

_EXPANSION_SPLIT = re.compile(r"[,\n]")
_LIST_MARKER = re.compile(r"^\s*(\d+[.)]|[-*•])\s*")
_QUOTES = " \t\"'„“”`*"
_EXPANSION_FORBIDDEN = set(":?!—()")
_EXPANSION_MAX_CHARS = 50
_EXPANSION_MAX_WORDS = 5


def _sanitize_expansion(reply: str) -> list[str]:
    """Terms of one expansion reply. Replies that ramble (reasoning leaking
    into the answer, other scripts, sentences) yield nothing for that part
    instead of polluting the catalog search."""

    terms: list[str] = []
    for part in _EXPANSION_SPLIT.split(reply):
        term = _LIST_MARKER.sub("", part.strip()).strip(_QUOTES)
        term = term.removesuffix(".").strip(_QUOTES)
        if not term or len(term) > _EXPANSION_MAX_CHARS or len(term.split()) > _EXPANSION_MAX_WORDS:
            continue
        if any(c in _EXPANSION_FORBIDDEN for c in term):
            continue
        if any(c.isalpha() and not unicodedata.name(c, "").startswith("LATIN") for c in term):
            continue
        terms.append(term)
    return terms


def _format_candidates(candidates: list[LayerMatch]) -> str:
    lines = []
    for index, candidate in enumerate(candidates, start=1):
        line = f"{index}. {candidate.name}"
        if candidate.description:
            line += f" - {candidate.description}"
        lines.append(line)
    return "\n".join(lines)


def _with_reason(description: str, hit: TermHit) -> str:
    reason = f"Enthält Werte: {hit.label}: {hit.value}" if hit.value else f"Enthält das Merkmal: {hit.label}"
    return f"{description} ({reason})" if description else reason


def _parse_selection_index(reply: str, num_candidates: int) -> int | None:
    """Extract the candidate number from an LLM reply, if parseable.

    Returns ``None`` on anything unparseable/out of range, so the caller
    can fail safe rather than trust a malformed response.
    """

    match = re.search(r"-?\d+", reply)
    if match is None:
        return None

    value = int(match.group())
    if value < 0 or value > num_candidates:
        return None

    return value


class RealDataServices:
    """Real location/layer/action resolution for the profile's city."""

    def __init__(
        self,
        profile: CityProfile,
        settings: GeodataSettings | None = None,
        locations: LocationResolver | None = None,
        layer_search: LayerSearchService | None = None,
        filter_agent: FilterAgent | None = None,
        llm: Any | None = None,
        udp_analysis: UdpAnalysisClient | None = None,
    ):
        """The data sources are built from ``profile`` unless passed in
        (tests pass doubles)."""

        self.profile = profile
        self.settings = settings or GeodataSettings()
        http_client = httpx.Client(timeout=self.settings.timeout) if locations is None or layer_search is None else None
        self.locations = locations or LocationResolver(
            build_geocoder(profile.geocoder, self.settings, http_client),
            build_boundary_source(profile.boundaries, self.settings, http_client),
            profile.named_areas,
        )
        self.layer_search = layer_search or LayerSearchService(
            build_layer_catalog_source(profile.layer_catalog, self.settings, http_client),
            self.settings,
            feature_types=WfsFeatureTypeResolver(self.settings, http_client or httpx.Client(timeout=self.settings.timeout)),
        )
        self.llm = llm if llm is not None else Qwen3Client()
        self.filter_agent = filter_agent or FilterAgent(profile.prompt.area_terms, self.settings, llm=self.llm)
        # File datasets load here, so a broken file stops startup.
        self.tier1 = Tier1Analyzer(self.filter_agent, load_datasets(profile.datasets), profile.name)
        self.layer_fields = LayerFieldsService(
            self.settings, self.filter_agent, self.tier1.datasets, self._central_layer
        )
        self.dataset_terms = DatasetTermIndex(
            self.tier1.datasets, self._dataset_values, self.settings.filter_queryables_cache_ttl
        )
        self.udp_analysis = udp_analysis or UdpAnalysisClient(profile.extent, self.settings)

        # The city itself. A city's address search typically indexes only
        # places *within* the city (found live: searching the city's name
        # returns one of its boroughs, never a city-wide hit), so the
        # city's own names are answered here, and the city is also the
        # fallback when nothing more specific resolves.
        home = profile.default_location
        self.city_location = LocationMatch(home.name, home.lat, home.lon, 0.9, extent=profile.extent)
        self._city_names = {n.strip().lower() for n in (profile.name, profile.official_name, home.name)}

    def warm_up(self) -> None:
        """Eagerly build the layer search index.

        Call once at application startup so the (relatively expensive)
        catalog fetch + embedding happens before the app accepts
        traffic, rather than blocking a user's first query.
        """

        self.layer_search.warm_up()
        try:
            self.dataset_terms.refresh()
        except Exception:
            logger.warning("Fetching dataset values failed", exc_info=True)

    def _dataset_values(self, dataset: LoadedDataset) -> dict[str, list[str]] | None:
        """Known values per attribute, None when they cannot be fetched now.
        OAF datasets have none (labels only)."""

        config = dataset.config
        source = config.source
        try:
            if isinstance(source, FileSourceConfig):
                return category_values(dataset.features or [], config.attributes)
            if isinstance(source, WfsSourceConfig):
                schema = self.filter_agent.wfs.schema(source.url.split("?")[0], source.feature_type)
                return None if schema is None else schema.examples
            return {}
        except Exception:
            logger.warning("Values of dataset %s unavailable", dataset.key, exc_info=True)
            return None

    def _dataset_hint_layer(self, hits: list[TermHit], allowed_layer_ids: Collection[str] | None) -> LayerMatch | None:
        """The layer of the dataset the query names a value or attribute of:
        the attribute's display layer, else the dataset's first layer."""

        if not hits:
            return None
        config = self.tier1.datasets[hits[0].dataset_key].config
        first_layer = config.layers[0] if config.layers else None
        display_layer = config.attributes[hits[0].attribute].display_layer
        layer = None
        for layer_id in dict.fromkeys(i for i in (display_layer, first_layer) if i):
            layer = self._central_layer(layer_id)
            if layer is not None:
                break
        if layer is None or (allowed_layer_ids is not None and layer.layer_id not in allowed_layer_ids):
            return None
        return replace(layer, description=_with_reason(layer.description, hits[0]))

    def _central_layer(self, layer_id: str) -> LayerMatch | None:
        """The central catalog's entry for an id (a search double without
        ``get`` knows none)."""

        get = getattr(self.layer_search, "get", None)
        return get(layer_id) if callable(get) else None

    def complete_layer(self, layer: LayerMatch) -> LayerMatch:
        """The layer with the WFS feature type its service reveals (a
        search double without ``complete`` changes nothing)."""

        complete = getattr(self.layer_search, "complete", None)
        return complete(layer) if callable(complete) else layer

    def describe_layers(self, layer_ids: list[str], catalog: LayerCatalog | None = None) -> dict[str, LayerHint]:
        """Field hints of the active layers, for the planning prompt."""

        return self.layer_fields.describe(layer_ids, catalog)

    def prefetch_layer_fields(self, layer: LayerMatch, catalog: LayerCatalog | None = None) -> None:
        """Warms the field hints of a just-resolved layer."""

        self.layer_fields.prefetch(layer, catalog)

    def resolve_locations(self, query: str) -> list[LocationMatch]:
        if query.strip().lower() in self._city_names:
            return [self.city_location]

        match = self.locations.resolve(query)
        return [match] if match else [self.city_location]

    def resolve_layer(
        self, query: str, allowed_layer_ids: Collection[str] | None = None
    ) -> LayerMatch | None:
        """:param allowed_layer_ids: when given, restricts resolution to
        these layer ids (``PortalCatalogResolver``, Section 8)."""

        search_terms = [query, *self._expand_query_terms(query)]

        results_per_term = [self.layer_search.search(t, allowed_layer_ids=allowed_layer_ids) for t in search_terms]
        candidates = self._fuse_by_rank(results_per_term)

        self.dataset_terms.refresh()
        hint = self._dataset_hint_layer(self.dataset_terms.match(query), allowed_layer_ids)
        if hint is not None:
            hint_name = hint.name.strip().lower()
            candidates = [hint, *(c for c in candidates if c.name.strip().lower() != hint_name)]

        if not candidates:
            return None

        candidates = candidates[: self.settings.layer_result_top_k]

        return self._select_layer_with_llm(query, candidates, with_dataset_hint=hint is not None)

    @staticmethod
    def _fuse_by_rank(results_per_term: list[list[LayerMatch]]) -> list[LayerMatch]:
        """Merge per-term results by weighted reciprocal rank fusion.

        Index 0 is the user's own query and counts double. Layers are
        identified by name (like ``_dedupe_by_name``); the returned
        instance is the highest-confidence one seen, unchanged.
        """

        score: dict[str, float] = {}
        best: dict[str, LayerMatch] = {}
        for term_index, results in enumerate(results_per_term):
            weight = _RRF_USER_QUERY_WEIGHT if term_index == 0 else 1.0
            ranked = sorted(results, key=lambda c: c.confidence, reverse=True)
            for rank, candidate in enumerate(RealDataServices._dedupe_by_name(ranked), start=1):
                key = candidate.name.strip().lower()
                score[key] = score.get(key, 0.0) + weight / (_RRF_K + rank)
                if key not in best or candidate.confidence > best[key].confidence:
                    best[key] = candidate

        return [best[key] for key in sorted(score, key=lambda k: score[k], reverse=True)]

    @staticmethod
    def _dedupe_by_name(candidates) -> list[LayerMatch]:
        """Collapse candidates that share a name (e.g. the same dataset
        published as separate WMS/WFS/OAF/SensorThings documents) down
        to their highest-confidence instance, so the LLM disambiguation
        prompt doesn't waste slots on near-duplicate entries."""

        best_by_name: dict[str, LayerMatch] = {}
        for candidate in candidates:
            key = candidate.name.strip().lower()
            existing = best_by_name.get(key)
            if existing is None or candidate.confidence > existing.confidence:
                best_by_name[key] = candidate
        return list(best_by_name.values())

    def _expand_query_terms(self, query: str) -> list[str]:
        """Ask Qwen3 for likely official term(s) matching ``query``.

        Best-effort: any failure (LLM unreachable, unparseable reply)
        just results in no expansion terms, falling back to searching
        the original query alone.
        """

        example = self.profile.prompt.layer_example
        prompt = _QUERY_EXPANSION_PROMPT_TEMPLATE.format(
            query=query,
            city=self.profile.name,
            city_genitive=self.profile.prompt.city_genitive,
            official_term=example.official_term,
            term=example.term,
            official_term_reason=example.official_term_reason,
        )

        samples = self.settings.layer_expansion_samples
        if samples <= 1:
            replies = [self._expansion_reply(prompt)]
        else:
            # Worker threads do not inherit the run trace ContextVar, so each
            # task runs in its own copy of the caller's context.
            with ThreadPoolExecutor(max_workers=samples, thread_name_prefix="layer-expansion") as pool:
                futures = [
                    pool.submit(contextvars.copy_context().run, self._expansion_reply, prompt)
                    for _ in range(samples)
                ]
                replies = [future.result() for future in futures]
        return self._merge_expansions(replies, query)

    def _expansion_reply(self, prompt: str) -> str | None:
        try:
            return self.llm.generate(
                prompt, max_tokens=self.settings.layer_llm_max_tokens, label="layer_query_expansion"
            )
        except Exception:
            logger.warning("Layer query expansion LLM call failed", exc_info=True)
            return None

    def _merge_expansions(self, replies: list[str | None], query: str) -> list[str]:
        """Interleaves the samples' terms (every sample's best term first),
        without duplicates or the query itself, up to the configured cap."""

        per_sample = [_sanitize_expansion(reply) for reply in replies if reply]
        seen = {query.casefold()}
        merged: list[str] = []
        for rank in range(max((len(terms) for terms in per_sample), default=0)):
            for terms in per_sample:
                if rank < len(terms) and terms[rank].casefold() not in seen:
                    seen.add(terms[rank].casefold())
                    merged.append(terms[rank])
        return merged[: self.settings.layer_expansion_max_terms]

    def _select_layer_with_llm(
        self, query: str, candidates: list[LayerMatch], with_dataset_hint: bool = False
    ) -> LayerMatch | None:
        if len(candidates) == 1:
            return candidates[0]

        prompt = _LAYER_SELECTION_PROMPT_TEMPLATE.format(
            query=query,
            candidates=_format_candidates(candidates),
            official_name=self.profile.official_name,
            city=self.profile.name,
            neighbouring_regions=", ".join(self.profile.prompt.neighbouring_regions),
        )
        if with_dataset_hint:
            prompt += _DATASET_HINT_SENTENCE

        try:
            reply = self.llm.generate(
                prompt, max_tokens=self.settings.layer_llm_max_tokens, label="layer_disambiguation"
            )
        except Exception:
            logger.warning(
                "Layer disambiguation LLM call failed, falling back to top retrieved candidate",
                exc_info=True,
            )
            return candidates[0]

        index = _parse_selection_index(reply, len(candidates))
        if index is None:
            logger.warning(
                "Could not parse layer disambiguation reply %r, falling back to top candidate",
                reply,
            )
            return candidates[0]
        if index == 0:
            logger.info("LLM determined no candidate layer matches query %r", query)
            return None

        return candidates[index - 1]

    def analyze(self, query: str, history: list[tuple[str, str]] | None = None) -> AnalysisResult:
        """An analytical question for the UDP agent (Section 13)."""

        return self.udp_analysis.analyze(query, history)

    def apply_filter(
        self,
        query: str,
        layer: LayerMatch | None,
        location: LocationMatch | None = None,
        mode: str = "replace",
        prior_conditions: list | None = None,
    ) -> FilterResult | DatasetAnswer | None:
        """:param layer: the layer to filter - from this turn's
        layer_resolver call, or (a conversation-context follow-up
        naming an already-active layer) looked up in the portal's
        LayerCatalog instead.
        :param location: the already-resolved location (from this
        turn's location_extractor call, or re-resolved from the map
        state's lastLocation) - its boundary, when present, becomes a
        spatial predicate (see FilterAgent).
        :param mode: "refine" merges with prior_conditions (Section
        10.6); "replace" (default) starts from a clean slate.
        :param prior_conditions: the target layer's previously-applied
        conditions, from the map state's filters - only consulted when
        mode="refine".

        A layer of a declared dataset is filtered by tier 1 (CHAT-44) and
        answered with a DatasetAnswer flagged ``as_filter``."""

        if self.tier1.dataset_for_layer(layer) is not None:
            return self.tier1.filter_dataset(query, layer, location, mode, prior_conditions)
        return self.filter_agent.filter(query, layer, location, mode=mode, prior_conditions=prior_conditions)

    def point_lookup(
        self, lon: float, lat: float, dataset_key: str | None, tolerance_m: float
    ) -> tuple[str, list[dict]] | None:
        return self.tier1.at_point(lon, lat, dataset_key, tolerance_m)

    def analyze_dataset(
        self, query: str, operation: str, layer: LayerMatch | None, location: LocationMatch | None = None
    ) -> DatasetAnswer:
        return self.tier1.analyze(query, operation, layer, location)

    def detect_action(self, query: str) -> ActionMatch:
        return detect_action(query)
