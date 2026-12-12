"""Runtime configuration for the real geodata services.

Plain environment-variable-driven settings, mirroring
``cwym_agent.settings.Qwen3Settings``.
"""

import os
from dataclasses import dataclass, field


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _env_str_or_none(name: str) -> str | None:
    return os.environ.get(name, "").strip() or None


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class GeodataSettings:
    """Connection/search settings for the geodata services.

    The endpoint URLs default to None: the city profile provides them
    (``cwym_agent.geodata.adapters``). Setting the environment variable
    overrides the profile's URL.
    """

    layer_search_url: str | None = field(default_factory=lambda: _env_str_or_none("CWYM_LAYER_SEARCH_URL"))
    layer_embed_model: str = field(
        default_factory=lambda: os.environ.get(
            "CWYM_LAYER_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    layer_ranker_model: str = field(
        default_factory=lambda: os.environ.get(
            "CWYM_LAYER_RANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
        )
    )
    layer_retriever_top_k: int = field(
        default_factory=lambda: _env_int("CWYM_LAYER_RETRIEVER_TOP_K", 20)
    )
    layer_result_top_k: int = field(
        default_factory=lambda: _env_int("CWYM_LAYER_RESULT_TOP_K", 15)
    )
    layer_fetch_size: int = field(
        default_factory=lambda: _env_int("CWYM_LAYER_FETCH_SIZE", 10000)
    )
    # The layer catalog endpoint is intermittently flaky (observed
    # ~40% of requests timing out at 15s while others complete in
    # under a second) - retry a handful of times with backoff rather
    # than crashing app startup on a single transient timeout.
    layer_fetch_retries: int = field(
        default_factory=lambda: _env_int("CWYM_LAYER_FETCH_RETRIES", 5)
    )
    layer_fetch_retry_backoff: float = field(
        default_factory=lambda: _env_float("CWYM_LAYER_FETCH_RETRY_BACKOFF", 2.0)
    )
    # Budget for the LLM query-expansion/disambiguation calls in
    # RealDataServices - these need generous headroom since Qwen3's
    # reasoning trace precedes even a short final answer, and can be
    # substantial for a "pick the best of N candidates"-style prompt.
    layer_llm_max_tokens: int = field(
        default_factory=lambda: _env_int("CWYM_LAYER_LLM_MAX_TOKENS", 2048)
    )
    # Independent expansion samples per layer query (merged round-robin);
    # 1 disables sampling. Default 1: 3 samples did not improve resolution
    # in the CHAT-42 measurement but doubled the p90 latency.
    layer_expansion_samples: int = field(
        default_factory=lambda: max(1, _env_int("CWYM_LAYER_EXPANSION_SAMPLES", 1))
    )
    layer_expansion_max_terms: int = field(
        default_factory=lambda: max(1, _env_int("CWYM_LAYER_EXPANSION_MAX_TERMS", 6))
    )

    address_search_url: str | None = field(default_factory=lambda: _env_str_or_none("CWYM_ADDRESS_SEARCH_URL"))
    # Official area outlines (OGC API Features) - replace the address
    # search's bounding rectangles (see adapters/ogc_api_features.py).
    area_boundaries_url: str | None = field(default_factory=lambda: _env_str_or_none("CWYM_AREA_BOUNDARIES_URL"))
    address_result_size: int = field(
        default_factory=lambda: _env_int("CWYM_ADDRESS_RESULT_SIZE", 20)
    )

    timeout: float = field(default_factory=lambda: _env_float("CWYM_GEODATA_TIMEOUT", 15.0))

    # How long PortalCatalogResolver trusts a previously-fetched
    # config.json before re-fetching (cwym-agent-architecture.md Section
    # 8) - a plain TTL rather than the doc's ETag/conditional-GET refresh,
    # since portal configs change rarely and a single real deployment
    # doesn't need that extra complexity yet.
    portal_catalog_cache_ttl: float = field(
        default_factory=lambda: _env_float("CWYM_PORTAL_CATALOG_CACHE_TTL", 600.0)
    )

    # PortalCatalogResolver fetches a client-supplied URL server-side -
    # restrict it (SSRF hardening). Empty by default: only the baseline
    # scheme/private-IP checks apply; set this to require an explicit
    # hostname allowlist on top of them.
    portal_catalog_allowed_hosts: frozenset[str] = field(
        default_factory=lambda: frozenset(
            h.strip()
            for h in os.environ.get("CWYM_PORTAL_CATALOG_ALLOWED_HOSTS", "").split(",")
            if h.strip()
        )
    )
    portal_catalog_max_response_bytes: int = field(
        default_factory=lambda: _env_int("CWYM_PORTAL_CATALOG_MAX_RESPONSE_BYTES", 5_000_000)
    )
    # Defaults to True: this project's only real deployment today runs
    # frontend and backend on the same host, so the frontend's own
    # resolved config.json URL legitimately is loopback - same "tighten
    # before real deployment" posture as the wide-open CORS setting.
    portal_catalog_allow_loopback: bool = field(
        default_factory=lambda: _env_bool("CWYM_PORTAL_CATALOG_ALLOW_LOOPBACK", True)
    )
    # Upper bound on portal_context.layers (inline mode) - a real portal
    # exposes tens to a few hundred layers; this only guards against an
    # abusive/buggy client sending an unbounded list.
    portal_context_max_layers: int = field(
        default_factory=lambda: _env_int("CWYM_PORTAL_CONTEXT_MAX_LAYERS", 2000)
    )

    # FilterAgent (cwym-agent-architecture.md Section 9): CQL2 filtering
    # against a layer's own OGC API Features endpoint.
    filter_queryables_cache_ttl: float = field(
        default_factory=lambda: _env_float("CWYM_FILTER_QUERYABLES_CACHE_TTL", 3600.0)
    )
    filter_result_limit: int = field(
        default_factory=lambda: _env_int("CWYM_FILTER_RESULT_LIMIT", 500)
    )
    # Field hints of active layers for the planner (CHAT-43): how long the
    # planning waits for them (the fetch keeps running and fills the cache),
    # how many features an OAF layer is sampled with, and for how many active
    # layers hints are looked up at all.
    layer_fields_timeout: float = field(default_factory=lambda: _env_float("CWYM_LAYER_FIELDS_TIMEOUT", 3.0))
    layer_fields_sample_size: int = field(default_factory=lambda: _env_int("CWYM_LAYER_FIELDS_SAMPLE", 1000))
    layer_fields_max_layers: int = field(default_factory=lambda: _env_int("CWYM_LAYER_FIELDS_MAX_LAYERS", 5))

    # Tier 1 analysis (architecture 14.4): aggregates are computed over
    # all matching features, fetched in pages; above the cap the answer
    # says the data is too large instead of computing on part of it.
    analysis_page_size: int = field(default_factory=lambda: _env_int("CWYM_ANALYSIS_PAGE_SIZE", 1000))
    analysis_max_features: int = field(default_factory=lambda: _env_int("CWYM_ANALYSIS_MAX_FEATURES", 10000))
    # Same rationale as layer_llm_max_tokens - condition extraction is a
    # small-output task but Qwen3's reasoning trace precedes it.
    filter_llm_max_tokens: int = field(
        default_factory=lambda: _env_int("CWYM_FILTER_LLM_MAX_TOKENS", 4096)
    )

    # UDP agent (cmym-agent-architecture.md Section 13): the self-hosted
    # Hayhooks deployment of the Urban Data Platform analysis agent. One
    # analysis takes 1.5-3.5 minutes (its own evaluation runs), hence the
    # long timeout.
    udp_agent_url: str = field(
        default_factory=lambda: os.environ.get("CWYM_UDP_AGENT_URL", "http://localhost:1416")
    )
    udp_agent_pipeline: str = field(
        default_factory=lambda: os.environ.get("CWYM_UDP_AGENT_PIPELINE", "udp_agent")
    )
    udp_agent_timeout: float = field(
        default_factory=lambda: _env_float("CWYM_UDP_AGENT_TIMEOUT", 600.0)
    )
    # Prior messages forwarded so the UDP agent can resolve its own
    # clarifying questions ("Welche Fahrradstationen meinen Sie?").
    udp_agent_history_messages: int = field(
        default_factory=lambda: _env_int("CWYM_UDP_AGENT_HISTORY_MESSAGES", 6)
    )
