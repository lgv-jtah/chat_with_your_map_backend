"""FastAPI application exposing the CWYM-Agent pipeline over AG-UI/SSE.

The endpoint accepts a standard AG-UI ``RunAgentInput`` body
(cmym-agent-architecture.md Section 10): a per-chat-session
``threadId``, the last few chat turns, the live map state, and the
portal's layers in ``forwardedProps.portal_context`` (either inline as
``layers`` or as config/services URLs - see ``PortalContext``). Replaces an earlier custom
``QueryRequest`` body that carried only the current message text and a
fresh ``threadId`` per request - with no conversation memory at all, a
follow-up like "zeig mir nur die Gymnasien" after "wo finde ich alle
Schulen" was planned in total isolation (see ImplementationLog.md).
"""

import asyncio
import contextvars
import logging
import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache

from ag_ui.core import RunAgentInput
from ag_ui.encoder import EventEncoder
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from haystack import Pipeline
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from cwym_agent.bridge import AGUIEventBridge
from cwym_agent.city_profile import CityProfile, CityProfileError, load_profile
from cwym_agent.geodata import clarification
from cwym_agent.geodata.analysis_data import DatasetError
from cwym_agent.geodata.conversation_context import build_context, current_query
from cwym_agent.language import resolve_language
from cwym_agent.map_commands import LEGACY_COMMAND_TYPES, supported_command_types
from cwym_agent.geodata.portal_catalog_resolver import PortalCatalogResolver, build_inline_catalog
from cwym_agent.geodata.settings import GeodataSettings
from cwym_agent.observability import bind_ids, configure_logging, start_run
from cwym_agent.pipeline import build_pipeline, run_pipeline

# Configure the root handler so `cwym_agent.*` module loggers are
# actually visible (Python's root logger otherwise defaults to WARNING
# with no handler, silently dropping the startup warm-up progress), with
# every line tagged with its request's threadId/runId, plus the
# per-turn trace logger - see ``cwym_agent.observability``.
configure_logging()

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_pipeline() -> Pipeline:
    """Build the (real-backend) pipeline, once.

    A FastAPI dependency rather than a bare module-level singleton so
    tests can override it (via ``app.dependency_overrides``) with a
    stub-backed pipeline, without needing network access to the real
    Qwen3/vLLM server or the real geodata services.
    """

    return build_pipeline(profile=get_city_profile())


def get_data_services(pipeline: Pipeline = Depends(get_pipeline)):
    """The data services the pipeline runs with (tests override this)."""

    return pipeline.get_component("agent_executor").data_services


@lru_cache(maxsize=1)
def get_city_profile() -> CityProfile:
    """The deployment's city profile (``CWYM_CITY_PROFILE``), loaded once."""

    return load_profile()


@lru_cache(maxsize=1)
def get_portal_catalog_resolver() -> PortalCatalogResolver:
    """A FastAPI dependency (same rationale as ``get_pipeline``): tests
    override it with a fake resolver to assert on what URL it's called
    with, without needing network access."""

    return PortalCatalogResolver()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Eagerly build (and warm up) the pipeline at startup rather than
    # lazily on the first request: RealDataServices.warm_up() fetches
    # and embeds the city's map layers (thousands), which takes a few minutes
    # - better to pay that cost (and fail fast if the layer catalog or
    # embedding model is unreachable) before accepting traffic than to
    # block a user's first query.
    #
    # Validate the city profile first (cheap): a missing or invalid profile
    # stops startup right away with a message naming the file and field,
    # instead of after - or in the middle of - the multi-minute warm-up.
    # Starlette still logs its own traceback after this message.
    try:
        profile = get_city_profile()
    except CityProfileError as e:
        logger.error("Startup aborted - %s", e)
        raise SystemExit(1) from None

    logger.info(
        "Warming up pipeline (fetching + embedding the map layers of %s) - "
        "this takes a few minutes, especially on the first run which also "
        "downloads the embedding/reranker models. Not stuck, just slow; see "
        "progress below.",
        profile.name,
    )
    start = time.monotonic()
    get_pipeline()
    logger.info("Pipeline warm-up finished in %.1fs", time.monotonic() - start)
    yield


app = FastAPI(title="CWYM-Agent", lifespan=lifespan)

# The Masterportal dev server and deployed portal run on a different
# origin than this backend. Defaults to all origins (local/dev
# integration); on a shared server set CWYM_CORS_ALLOW_ORIGINS to a
# comma-separated list of the portal origins that may call it.
def _cors_allow_origins() -> list[str]:
    raw = os.environ.get("CWYM_CORS_ALLOW_ORIGINS", "*")
    return [origin.strip() for origin in raw.split(",") if origin.strip()] or ["*"]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_allow_origins(),
    allow_methods=["*"],
    allow_headers=["*"],
)


class PortalLayer(BaseModel):
    """One entry of ``portal_context.layers`` - a layer the frontend's
    portal exposes, taken from Masterportal's merged ``allLayerConfigs``
    (services.json entry + config.json overrides). Only the fields the
    backend uses are kept; any others are ignored."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=200)
    name: str | None = Field(default=None, max_length=500)
    typ: str | None = Field(default=None, max_length=50)
    url: str | None = Field(default=None, max_length=2000)
    collection: str | None = Field(default=None, max_length=500)
    featureType: str | None = Field(default=None, max_length=200)
    featureNS: str | None = Field(default=None, max_length=500)

    @field_validator("id", mode="before")
    @classmethod
    def _coerce_numeric_id(cls, value):
        # Masterportal layer ids are strings, but a hand-written
        # config may carry plain numbers - accept those too.
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        return value


class PortalContext(BaseModel):
    """Which layers the requesting portal exposes, in one of two modes
    (exactly one must be used):

    - **inline** (preferred): ``layers`` - the list the frontend already
      resolved itself. Needs no network access from the backend to the
      portal, so it also works for a portal running on a developer's
      ``localhost`` against a shared backend.
    - **URL** (fallback): ``config_json_url`` + ``services_json_url`` -
      fetched server-side by ``PortalCatalogResolver``
      (cmym-agent-architecture.md Section 8). Only works if the backend
      can reach the portal.
    """

    layers: list[PortalLayer] | None = Field(default=None, min_length=1)
    config_json_url: str | None = None
    services_json_url: str | None = None
    languages: list[str] = ["de"]
    """The languages the portal offers - not read. The answer language comes
    from the message, falling back to ``forwardedProps.ui_language``."""

    @model_validator(mode="after")
    def _exactly_one_mode(self):
        has_urls = bool(self.config_json_url or self.services_json_url)
        if self.layers is not None:
            if has_urls:
                raise ValueError(
                    "portal_context: send either 'layers' or the config/services URLs, not both"
                )
            return self
        if not (self.config_json_url and self.services_json_url):
            raise ValueError(
                "portal_context: needs either 'layers' or both 'config_json_url' and 'services_json_url'"
            )
        return self


@app.post("/api/query")
async def query_endpoint(
    inp: RunAgentInput,
    pipeline: Pipeline = Depends(get_pipeline),
    portal_catalog_resolver: PortalCatalogResolver = Depends(get_portal_catalog_resolver),
    profile: CityProfile = Depends(get_city_profile),
):
    # Every log line of this request - including the ones from the
    # pipeline's worker thread, which runs in a copy of this context -
    # carries the ids.
    bind_ids(inp.thread_id, inp.run_id)

    try:
        query = current_query(inp)
        raw_portal_context = (inp.forwarded_props or {}).get("portal_context")
        portal_context = PortalContext.model_validate(raw_portal_context) if raw_portal_context else None
    except (ValidationError, ValueError) as exc:
        logger.warning("Rejected request (400): %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    catalog = None
    if portal_context is not None and portal_context.layers is not None:
        max_layers = GeodataSettings().portal_context_max_layers
        if len(portal_context.layers) > max_layers:
            logger.warning("Rejected request (400): %d inline layers, max is %d", len(portal_context.layers), max_layers)
            raise HTTPException(
                status_code=400,
                detail=f"portal_context.layers has {len(portal_context.layers)} entries, max is {max_layers}",
            )
        catalog = build_inline_catalog(layer.model_dump() for layer in portal_context.layers)
    elif portal_context is not None:
        catalog = await portal_catalog_resolver.get_or_build(
            portal_context.config_json_url, portal_context.services_json_url
        )
    allowed_layer_ids = list(catalog.names()) if catalog is not None else None

    try:
        context = build_context(inp, catalog, profile.location_kinds, profile.datasets.keys())
    except ValidationError as exc:
        logger.warning("Rejected request (400): invalid state - %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # The answer language: the user's message as typed, earlier messages,
    # the portal's UI language, the profile's default (CHAT-7).
    forwarded = inp.forwarded_props if isinstance(inp.forwarded_props, dict) else {}
    # MapCommand types the client executes (CHAT-14); older clients
    # declare none and get only the legacy types.
    supported_commands = supported_command_types(forwarded.get("supported_commands"))
    ui_language = forwarded.get("ui_language")
    language = resolve_language(
        query, context.history, ui_language if isinstance(ui_language, str) else None, profile.languages
    )

    # "Hoheluft-West" as the answer to "meinst du Hoheluft-Ost oder
    # Hoheluft-West?" becomes the complete original question again.
    original_query = query
    resolved_query = clarification.resolve_reply(query, context.history)
    if resolved_query != query:
        logger.info("Clarification reply %r resolved to %r", query, resolved_query)
        query = resolved_query

    if portal_context is None:
        portal_context_mode = None
    else:
        portal_context_mode = "inline" if portal_context.layers is not None else "urls"

    bridge = AGUIEventBridge(thread_id=inp.thread_id, run_id=inp.run_id)
    encoder = EventEncoder()

    def run_pipeline_sync():
        trace = start_run(inp.thread_id, inp.run_id)
        bridge.trace = trace
        status, error = "ok", None
        bridge.run_started()
        try:
            trace.set_request(
                query=original_query,
                resolvedQuery=query if query != original_query else None,
                history=[{"role": role, "text": text} for role, text in context.history],
                mapState=context.map_state.model_dump(by_alias=True, mode="json"),
                stateIn=inp.state,
                portalContext=portal_context_mode,
                catalogLayers=len(allowed_layer_ids) if allowed_layer_ids is not None else None,
                language=language.code,
                languageSource=language.source,
                supportedCommands=sorted(supported_commands - LEGACY_COMMAND_TYPES),
            )
            if trace.content == "full":
                logger.info(
                    "Run started: %r (history: %d messages, language: %s from %s)",
                    query, len(context.history), language.code, language.source,
                )
            else:
                logger.info(
                    "Run started (history: %d messages, language: %s from %s)",
                    len(context.history), language.code, language.source,
                )

            run_pipeline(
                pipeline,
                query,
                bridge=bridge,
                allowed_layer_ids=allowed_layer_ids,
                context=context,
                layer_catalog=catalog,
                language=language.code,
                supported_commands=supported_commands,
            )
            bridge.run_finished()
        except Exception as exc:  # noqa: BLE001 - surfaced to the client as RUN_ERROR
            status, error = "error", exc
            logger.exception("Pipeline failed")
            bridge.run_error(str(exc))
        finally:
            trace.finish(status, error)
            bridge.done()

    async def event_stream():
        loop = asyncio.get_event_loop()
        # run_in_executor doesn't carry context variables into the worker
        # thread by itself - run it inside a copy of this request's
        # context, so the ids and the trace stay per request.
        run_context = contextvars.copy_context()
        task = loop.run_in_executor(None, run_context.run, run_pipeline_sync)

        while True:
            event = await loop.run_in_executor(None, bridge.drain)
            if event is None:
                break
            yield encoder.encode(event)

        await task

    return StreamingResponse(event_stream(), media_type=encoder.get_content_type())


class PointQueryIn(BaseModel):
    """A map click already converted to WGS84 by the addon."""

    model_config = ConfigDict(populate_by_name=True, alias_generator=lambda name: "datasetKey" if name == "dataset_key" else "toleranceM" if name == "tolerance_m" else name)

    lon: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-90, le=90)
    dataset_key: str | None = Field(default=None, min_length=1, max_length=64)
    tolerance_m: float = Field(default=3, ge=0, le=50)


@app.post("/api/point")
async def point_endpoint(
    body: dict,
    data_services=Depends(get_data_services),
):
    """Tier 1 point lookup (CHAT-16): the dataset features at a clicked
    point. No LLM call."""

    try:
        query = PointQueryIn.model_validate(body)
    except ValidationError as exc:
        logger.warning("Rejected point request (400): %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        found = await run_in_threadpool(
            data_services.point_lookup, query.lon, query.lat, query.dataset_key, query.tolerance_m
        )
    except DatasetError as exc:
        logger.warning("Point lookup failed: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if found is None:
        raise HTTPException(
            status_code=400,
            detail="unknown datasetKey, or datasetKey missing while several datasets are declared",
        )
    dataset_key, features = found
    return {"datasetKey": dataset_key, "features": [{"datasetKey": dataset_key, **f} for f in features]}


@app.get("/health")
async def health():
    return {"status": "ok"}
