# CWYM-Agent

AG-UI streaming backend for **Chat With Your Map** (CWYM) — a chatbot
layer on top of Hamburg's Masterportal (Vue 3 geoinformation system) that
lets users control the map and query geodata in natural German or
English.

See `../cwym-agent-architecture.md` for the full architecture writeup
(LLM backend, AG-UI event mapping, design rationale).

## Status

This implements the architecture doc's pipeline shape end-to-end.

- `MasterAgentComponent` → `AgentExecutorComponent` →
  `ResultAggregatorComponent` → `TextResponseComponent`, a Haystack
  pipeline (`cwym_agent.pipeline`)
- `AGUIEventBridge` (`cwym_agent.bridge`) pushes AG-UI events from the
  pipeline's worker thread into a queue drained by the FastAPI endpoint
- `POST /api/query` (`cwym_agent.api.main`) streams those events as
  Server-Sent Events

**LLM backend:** `Qwen3Client` (`cwym_agent.llm.qwen3_client`) talks to
the real Qwen3 model over an OpenAI-compatible vLLM server. Qwen3's
`<think>` reasoning trace comes back as a separate `reasoning` field
(a vLLM/Qwen3 extension, not part of the official OpenAI schema) -
that's why this is a small custom client built on the `openai` SDK
rather than Haystack's built-in `OpenAIChatGenerator`, which only reads
`.content`/`.tool_calls` and would silently drop the reasoning trace.
Planning (`plan()`) uses native OpenAI-style tool calling so Qwen3
itself decides which of `location_extractor`/`layer_resolver`/
`action_detector` (defined once in `cwym_agent.sub_agents`) are
relevant to a given query - zero, one, or several may be called.

**Data services:** real, backed by the city's public APIs
(`cwym_agent.geodata`). The city's services sit behind the interfaces in
`geodata/interfaces.py` (`Geocoder`, `BoundarySource`,
`LayerCatalogSource`, `DataServices`); the city profile names an adapter
for each (`geodata/adapters`, see "City profiles"). For Hamburg:

- The `hamburg_addr_search` geocoder resolves district/street names to
  coordinates via `https://api.hamburg.de/addr_search` (public,
  unauthenticated). Prefers area-level hits over individual streets,
  since a query like "Wandsbek" almost always means the district, not one
  of the dozens of "Wandsbeker ..." streets that otherwise dominate by raw
  Elasticsearch score. `LocationResolver` then replaces the area's
  bounding rectangle with its official outline from the
  `ogc_api_features` boundary source (`verwaltungsgrenzen`).
- `LayerSearchService` does hybrid BM25 + embedding retrieval + cross-
  encoder reranking (`InMemoryDocumentStore`, `sentence-transformers/
  all-MiniLM-L6-v2`, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) over
  the city's layer catalog - for Hamburg ~6,500 map layers, fetched by the
  `hamburg_layers_es` source from `https://geodienste.hamburg.de/layers/
  _search` (public, unauthenticated).
- **Important finding:** pure text/embedding similarity cannot bridge
  colloquial terms to Hamburg's official layer names when they share no
  lexical overlap - e.g. "Fahrradstationen" scores far closer to
  "Fahrradluftstationen" (bike air-pump stations) than to the actually-
  correct "StadtRAD-Stationen Hamburg" (Hamburg's bike-sharing brand
  name), verified empirically against the real catalog. So
  `RealDataServices` adds two LLM-assisted steps around retrieval: Qwen3
  first proposes likely official term(s) for the query (e.g.
  "Fahrradstationen" -> "StadtRAD"), which are searched too and merged
  with the original query's results, then Qwen3 picks the actual best
  match from that shortlist. Both steps need a generous `max_tokens`
  budget (`CWYM_LAYER_LLM_MAX_TOKENS`) since Qwen3's reasoning trace
  precedes even a short classification-style answer.
- `detect_action` stays simple local keyword matching - no external
  service needed for that.

The layer search index is built once, eagerly, at application startup
(fetching + embedding ~6,500 documents takes a few minutes on CPU) - see
`RealDataServices.warm_up()`, called from the FastAPI `lifespan` handler
in `api/main.py`.

Swapping either piece out only requires passing different objects into
`build_pipeline(llm=..., data_services=...)` - the components, bridge
and endpoint do not need to change.

Note: the endpoint path is `/api/query` (not `/query` as in the
architecture doc's pseudocode), to match what the `chatWithYourMap`
Masterportal addon frontend already calls.

**Frontend integration:** see [`docs/frontend-api.md`](docs/frontend-api.md)
for the request body, the AG-UI event stream, the MapCommand protocol
and two end-to-end examples. Swagger (`/docs`) only covers the request
body.

## Requirements

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/)
- Network access to the Qwen3 vLLM server (see `CWYM_QWEN3_BASE_URL`
  below; defaults to the internal deployment used during development)
  and to the city's public geodata APIs (Hamburg: `api.hamburg.de`,
  `geodienste.hamburg.de`; Munich: `geoportal.muenchen.de`)

Note: `torch` (a `sentence-transformers` dependency, used for layer
embedding) is pinned to CPU-only wheels via `[tool.uv.sources]` in
`pyproject.toml` - the default GPU/CUDA wheels are several GB larger for
no benefit here, since embedding a small model for ~6,500 short
documents doesn't need a GPU.

## Configuration

All optional, read from the environment (see `cwym_agent.settings.
Qwen3Settings` and `cwym_agent.geodata.settings.GeodataSettings`):

| Variable | Default | Purpose |
|---|---|---|
| `CWYM_CITY_PROFILE` | `hamburg` | City profile of this deployment: a name under the profiles directory (`profiles/<name>/profile.yaml`) or a path to a profile YAML file. Validated at startup; a missing or invalid profile stops the server with a message naming the file and field. See "City profiles" below |
| `CWYM_PROFILES_DIR` | `profiles/` in the repo (Docker: `/app/profiles`) | Directory holding the city profiles |
| `CWYM_QWEN3_BASE_URL` | `http://10.200.160.182:5555/v1` | vLLM server's OpenAI-compatible base URL |
| `CWYM_QWEN3_MODEL` | `Qwen/Qwen4-35B-A3B` | Model name to request |
| `CWYM_QWEN3_API_KEY` | `EMPTY` | API key (the server tested against requires no real auth) |
| `CWYM_QWEN3_TIMEOUT` | `60` | Request timeout (seconds) |
| `CWYM_QWEN3_MAX_TOKENS_PLAN` | `6144` | Max tokens for the planning call (covers the reasoning trace + tool calls) - the conversation-context block + planning rules give Qwen3 more to reason through than a bare query, and reasoning length is highly variable run to run, so this needs generous headroom |
| `CWYM_QWEN3_REPLY_REASONING` | `false` | Whether the final reply call reasons before answering. Off: ~1-2 s per reply instead of ~4 s (and ~60 s with follow-up suggestions); planning and extraction calls always reason |
| `CWYM_QWEN3_MAX_TOKENS_GENERATE` | `2048` | Max tokens for the final reply generation call - the conversation-context block gives Qwen3 more to reason through before answering than a bare query, so this needs generous headroom, same rationale as `CWYM_QWEN3_MAX_TOKENS_PLAN` |
| `CWYM_LAYER_SEARCH_URL` | *(profile: `layer_catalog.url`)* | Overrides the city profile's layer catalog endpoint |
| `CWYM_LAYER_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model for layer search |
| `CWYM_LAYER_RANKER_MODEL` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Cross-encoder reranker model |
| `CWYM_LAYER_RETRIEVER_TOP_K` | `20` | Candidates pulled from each of BM25/embedding retrieval |
| `CWYM_LAYER_RESULT_TOP_K` | `15` | Final candidate shortlist size passed to LLM disambiguation |
| `CWYM_LAYER_FETCH_SIZE` | `10000` | Max layers fetched when building the index (covers the full ~6,500-layer catalog) |
| `CWYM_LAYER_FETCH_RETRIES` | `5` | Retry attempts for the layer catalog fetch (this endpoint is intermittently flaky - some requests time out while others succeed in under a second) |
| `CWYM_LAYER_FETCH_RETRY_BACKOFF` | `2` | Seconds to wait between layer catalog fetch retries |
| `CWYM_LAYER_LLM_MAX_TOKENS` | `2048` | Token budget for the layer expansion/disambiguation LLM calls |
| `CWYM_LAYER_EXPANSION_SAMPLES` | `1` | Number of parallel LLM samples for the layer query expansion; their terms are merged round-robin. Values above 1 are an option only: in the CHAT-42 measurement 3 samples did not improve layer resolution but roughly doubled the p90 latency |
| `CWYM_LAYER_EXPANSION_MAX_TERMS` | `6` | Maximum number of expansion terms searched per layer query |
| `CWYM_LAYER_FIELDS_TIMEOUT` | `3.0` | Seconds planning waits for an active layer's field hints (fields and category values shown to the planner) before falling back to the layer name; the fetch continues in the background and fills the cache |
| `CWYM_LAYER_FIELDS_SAMPLE` | `1000` | Features sampled from an OAF layer to find category values for the planner's field hints; smaller samples can miss values (200 missed "Gymnasien") |
| `CWYM_LAYER_FIELDS_MAX_LAYERS` | `5` | Max active layers that get field hints; further active layers are listed by name only |
| `CWYM_ADDRESS_SEARCH_URL` | *(profile: `geocoder.url`)* | Overrides the city profile's address/district search endpoint |
| `CWYM_AREA_BOUNDARIES_URL` | *(profile: `boundaries.url`)* | Overrides the city profile's official area outlines (OAF), used instead of the address search's bounding rectangles for spatial filters and drawn boundaries |
| `CWYM_ADDRESS_RESULT_SIZE` | `20` | Candidates fetched per address query (needs enough headroom to find district/county-level hits alongside street matches) |
| `CWYM_GEODATA_TIMEOUT` | `15` | Request timeout (seconds) for both geodata endpoints |
| `CWYM_PORTAL_CATALOG_CACHE_TTL` | `600` | Seconds `PortalCatalogResolver` trusts a fetched `config.json` before re-fetching |
| `CWYM_PORTAL_CATALOG_ALLOWED_HOSTS` | *(empty)* | Comma-separated hostname allowlist for `config_json_url`/`services_json_url` (SSRF hardening), checked independently for each - empty means only the baseline scheme/private-IP checks apply |
| `CWYM_PORTAL_CATALOG_MAX_RESPONSE_BYTES` | `5000000` | Max response size accepted when fetching either URL |
| `CWYM_PORTAL_CATALOG_ALLOW_LOOPBACK` | `true` | Whether `localhost`/loopback is an acceptable host for either URL (URL mode only) - on for a local setup where portal and backend share a host; set to `false` on the shared server (see "Shared server" below) |
| `CWYM_PORTAL_CONTEXT_MAX_LAYERS` | `2000` | Max entries accepted in `portal_context.layers` (inline mode) |
| `CWYM_CORS_ALLOW_ORIGINS` | `*` | Comma-separated origins allowed to call the API - set to the portal origin(s) on a shared server |
| `CWYM_FILTER_QUERYABLES_CACHE_TTL` | `3600` | Seconds `FilterAgent` trusts a fetched OGC API Features `/queryables` schema before re-fetching |
| `CWYM_FILTER_RESULT_LIMIT` | `500` | Max features fetched per `FilterAgent` query |
| `CWYM_FILTER_LLM_MAX_TOKENS` | `4096` | Token budget for `FilterAgent`'s condition-extraction LLM call (OAF and WFS), also used by the tier 1 analysis extraction |
| `CWYM_ANALYSIS_PAGE_SIZE` | `1000` | Tier 1: features fetched per page when an analysis needs all matches |
| `CWYM_ANALYSIS_MAX_FEATURES` | `10000` | Tier 1: the most features an analysis fetches; above it the answer says the data is too large instead of computing on part of it |
| `CWYM_LOG_LEVEL` | `INFO` | Root log level |
| `CWYM_LOG_FORMAT` | `text` | `text` (human-readable, `[thread/run]` prefix) or `json` (one object per line, for log shippers) |
| `CWYM_TRACE_CONTENT` | `full` | What the run traces contain: `full` (query, history, prompts, reasoning, answer) or `metadata` (user-written text replaced by its length) - see "Logging & traces" |
| `CWYM_TRACE_FILE` | *(empty; Docker: `/var/log/cwym/traces.jsonl`)* | Also write the run traces to this rotating JSONL file |
| `CWYM_TRACE_FILE_MAX_MB` | `50` | Size at which the trace file rotates |
| `CWYM_TRACE_FILE_BACKUPS` | `10` | Rotated trace files kept (`traces.jsonl.1` ... `.10`) |

## City profiles

CWYM is one codebase with one deployment per city (ADR-002,
`architecture/cmym-agent-architecture.md` Section 14). Everything
city-specific - name, languages, default location and extent, geocoder,
layer catalog, boundary dataset, tier 2 analysis agent - lives in
`profiles/<city>/profile.yaml`; the schema and its checks are in
`cwym_agent.city_profile`. `profiles/hamburg/profile.yaml` is the default;
`profiles/munich/profile.yaml` is the Munich profile (ASCEND portal
Harthof). How to start a profile: see "Choosing the city profile" under
"Run".

The profile is loaded and validated once at startup and passed into
`build_pipeline`:

- `RealDataServices` builds the geocoder, boundary source and layer
  catalog source from the adapters the profile names
  (`cwym_agent.geodata.adapters`). The endpoint URLs come from the
  profile; `CWYM_ADDRESS_SEARCH_URL`, `CWYM_AREA_BOUNDARIES_URL` and
  `CWYM_LAYER_SEARCH_URL` override them.
- The city's own names (`name`, `official_name`) resolve to
  `default_location` with the city `extent`, which is also the fallback
  when no place is found and the zoom limit for UDP result layers.
- Location kinds (`bezirk`, `stadtteil`, ...) are the values of
  `geocoder.place_types` plus the kinds of `named_areas`; client state
  with other kinds is dropped.
- `named_areas` declares places the geocoder doesn't know, e.g. a project
  area: a name, aliases, a kind and the boundary collection whose
  features form the outline. They are checked before the geocoder.
  Munich declares Harthof (kind `projektgebiet`) this way.
- Prompts and tool descriptions are templates worded with the `prompt`
  section (city genitive, area terms, example places and layer,
  neighbouring regions); `analysis_agent.example_question` goes into the
  `udp_analysis` tool, which is only offered when `analysis_agent` is set.
- `languages` are the answer languages (German and English are supported;
  the first is the default). Hamburg offers both.
- `exclusive_layer_groups` lists portal layers of which only one may be
  visible (e.g. alternative colourings of the same buildings): switching
  one on switches the others off. Hamburg has none; Munich groups its
  eight `gsm:ascend_baugruppen_*` building colourings.

A new city needs a profile and, where its services differ from existing
adapters, an adapter module plus its name in the profile schema. The
generic adapters cover Elasticsearch address search templates
(`es_search_template`), Elasticsearch layer indexes (`es_layer_index`) and
boundaries from OGC API Features (`ogc_api_features`) or WFS (`wfs`).
Nothing city-specific may live elsewhere in `src/` -
`tests/test_no_city_in_core.py` fails on Hamburg outside its adapters
and on Munich anywhere in `src/`,
and `tests/test_prompt_snapshots.py` keeps Hamburg's rendered prompts
byte-identical (`CWYM_UPDATE_SNAPSHOTS=1` regenerates them after an
intended change).
Endpoint environment variables (`CWYM_*_URL`) keep overriding.

In Docker the profiles are copied to `/app/profiles`; mount a directory
there to use other profiles.

## Built-in analysis (tier 1)

Simple analyses of one dataset are computed by CWYM itself, in seconds
(`cmym-agent-architecture.md` 14.4): count, distribution, top-N, min,
max, average, sum and lookup by address. The planner asks for one by
setting `operation` on `filter_agent`; the LLM only translates the
question into conditions and the attribute, everything that produces a
number is code, and the reply is a fixed template (German or English) -
no LLM rewords the numbers.

- **Any filterable layer** (WFS/OAF) can be counted, e.g. "Wie viele
  Krankenhäuser gibt es in Wandsbek?".
- **Everything else needs a dataset declared in the profile** - the data
  source and typed attributes, so that years stored as text sort as
  numbers and energy classes by their order:

  ```yaml
  datasets:
    buildings:
      label: {de: Gebäude, en: buildings}
      source: {type: file, path: buildings.geojson}   # or {type: wfs, url, feature_type} / {type: oaf, url, collection}
      id_field: gebid
      lookup_field: adresse        # lookups by address
      layers: [gsm:ascend_gebaeude_gfi]   # portal layers that show the dataset
      attributes:
        baujahr: {label: {de: Baujahr, en: year of construction}, type: number, bin_width: 10}
        eigentuemer: {label: {de: Eigentümer, en: owner}, type: category, top: 5}
        energieeffizienzklasse:
          label: {de: Energieeffizienzklasse, en: energy efficiency class}
          type: ordinal
          order: [A+, A, B, C, D, E, F, G, H]
          colors: {H: "#991b1b"}
          display_layer: gsm:ascend_baugruppen_energieeffizienzklasse
  ```

  Hamburg declares none yet, so in Hamburg tier 1 counts. Munich declares
  `buildings`, the ASCEND buildings read from the public WFS
  (`ascend_gebaeude_gfi_wfs`).
- **No number from part of the data.** Aggregates page through all
  matches up to `CWYM_ANALYSIS_MAX_FEATURES`; above that, or when a
  service fails, the reply says so instead of giving a number. Missing
  values are counted ("keine Angabe") and the reply says what was left
  out.

On the map, a client that declares the commands
(`forwardedProps.supported_commands`, see `docs/frontend-api.md`) gets the
matching features as `HIGHLIGHT_FEATURES` and a distribution as
`SHOW_CHART`; older clients get the filter overlay and the text.

Spatial or multi-step questions (nearest, distances, several layers) go
to the tier 2 analysis agent where the profile has one (Hamburg: UDP).

## Answer language

CWYM answers in the language of the user's message, German or English
(`cwym_agent.language`). A stop-word heuristic (ported from ASCEND, with
its flaws fixed) detects the message's language; if the message doesn't
tell ("ok", "Altona?"), the user's last earlier message decides, then the
portal's UI language (`forwardedProps.ui_language`), then the profile's
default. The language and what decided it are in the run trace
(`request.language`, `request.languageSource`).

The prompts stay German for both languages - the layer catalog, filter
values and place names are German. They name the query's and the
answer's language, and an English reply prompt ends with a directive
that pins the answer language and keeps German names as they are. The
fixed texts (question back for an ambiguous place, analysis failure)
exist in both languages; English snapshots are in
`tests/snapshots/prompts/*_en.txt`.

## Setup

```bash
uv sync
```

## Run

```bash
uv run uvicorn cwym_agent.api.main:app --port 8082 --reload
```

(or `make run`, see below)

### Choosing the city profile

The city is chosen once at startup with `CWYM_CITY_PROFILE` (default
`hamburg`); one running backend serves one city. The available profiles
are the directories under `profiles/`:

| Profile | Start locally | Startup |
|---|---|---|
| `hamburg` (default) | `make run` | a few minutes (embeds ~6,500 layers) |
| `munich` | `CWYM_CITY_PROFILE=munich make run` | ~2-3 minutes (35 layers of the ASCEND Harthof portal) |

The same works with the plain command
(`CWYM_CITY_PROFILE=munich uv run uvicorn cwym_agent.api.main:app --port 8082`)
and with `make run-offvpn`. To run two cities side by side, start the
second one on another port (`--port 8083`).

`CWYM_CITY_PROFILE` also takes a path to a profile YAML outside the repo
(`CWYM_CITY_PROFILE=/path/to/profile.yaml`). An unknown name or an invalid
profile stops the server at startup with a message naming the file and
field.

In Docker, set the profile in `.env` (read by `compose.yaml`):

```bash
echo "CWYM_CITY_PROFILE=munich" >> .env
make docker-up
```

To check which city a running backend serves, send a question with a
place of that city, or look at the startup log: the layer catalog URL it
fetches comes from the profile.

Note: startup takes a few minutes on first run - it eagerly fetches and
embeds the city's map layers (Hamburg: ~6,500) (and downloads the embedding/reranker
models on the very first run) before accepting traffic. Subsequent
restarts re-fetch the catalog but reuse the already-downloaded models.
Startup progress (catalog fetch, embedding, index ready) is logged at
INFO level, so it's clear the process is working rather than stuck.
The layer catalog endpoint itself is intermittently flaky (some
requests time out while others succeed in under a second); the fetch
retries a few times with backoff (`CWYM_LAYER_FETCH_RETRIES`/
`CWYM_LAYER_FETCH_RETRY_BACKOFF`) before giving up.

## Makefile

```bash
make install    # uv sync
make run        # uv run uvicorn ... --port 8082 --reload
make test       # uv run pytest
make test-live  # opt-in live tests against real Qwen3/geodata APIs
make clean      # remove __pycache__/.pytest_cache
```

## Docker

```bash
make docker-up          # build + start detached (docker compose up -d --build)
make docker-up-offvpn   # same, but Qwen3 on IONOS (needs the local LiteLLM container)
make docker-logs        # follow logs - startup warm-up takes a few minutes
make docker-down        # stop + remove
make docker-build       # build the image only
make trace ID=<id>      # show a conversation from the run traces (see "Logging & traces")
make traces-queries     # all traced queries as CSV
make traces-export      # copy the trace files out of the container
```

The service listens on `http://localhost:8082` (`GET /health` for a
liveness check). Notes:

- **Host networking** (`network_mode: host`, Linux): the frontend sends
  loopback portal URLs (`https://localhost:9001/...`) and the UDP agent
  defaults to `localhost:1416`, so the container must share the host's
  `localhost`. A bridged network would break both (the SSRF guard
  rejects `host.docker.internal`'s private IP).
- **Settings:** put any `CWYM_*` overrides from the table above into an
  (untracked) `.env` file next to `compose.yaml`.
- **Model cache:** downloaded embedding/reranker models persist in the
  `hf-cache` named volume, so only the first start downloads them.
- **Proxy:** Docker injects the corporate proxy from `~/.docker/config.json`
  into the container. `compose.yaml` sets `NO_PROXY` to include the internal
  vLLM host `10.200.160.182` so vLLM traffic bypasses the proxy - otherwise
  the proxy answers 503. Add any different vLLM host to both proxy variables
  in `compose.yaml` as well.
  Since this Compose service uses host networking, the Docker-only service
  name `vllm` is not available to it. Use the host-published vLLM address
  (`http://10.200.160.182:5555/v1` by default in the app) and keep that host
  in `NO_PROXY`; the internal host `10.200.160.182` is appended automatically.

### Shared server

When the backend runs on a server and developers run the Masterportal
on their own machine, the server cannot reach the portal's
`localhost` URLs. The frontend therefore sends the portal's layer list
inline (`portal_context.layers`, the addon's default
`portalContextMode: "inline"`), so no fetch is needed. Point the
portal at the server in its `config.js`:

```js
chatWithYourMap: {backendBaseUrl: "http://<server>:8082"}
```

Recommended `.env` on the server:

```bash
CWYM_PORTAL_CATALOG_ALLOW_LOOPBACK=false            # loopback is the server itself there
CWYM_CORS_ALLOW_ORIGINS=https://localhost:9001      # portal origin(s), comma-separated
```

## Logging & traces

Two kinds of output, both on stdout (`make docker-logs`):

- **Log lines** - every line of a request carries a short
  `[thread/run]` prefix (the first 8 characters of the AG-UI
  `threadId`/`runId`), so one conversation can be followed through
  concurrent requests. Per turn you see the plan with its arguments,
  each sub-agent with its duration, every LLM call with tokens,
  `finish_reason` and duration (a `TRUNCATED` warning when it ran out of
  tokens), the map commands built ("no map commands built" is the case
  behind the "konnte ich nicht auf der Karte umsetzen" reply), the
  answer, and - on a failure - the full traceback.
- **Run traces** - one JSON line per chat turn (`"type": "run_trace"`)
  with everything needed to debug it afterwards: the query (and what a
  place-question reply was rewritten to), the history and map state the
  frontend sent, the planner's full prompt and reasoning, the planner's
  raw tool calls (before invalid ones are dropped), every sub-agent call
  with arguments, result and duration, every LLM call (prompt, output,
  tokens, `finish_reason`, duration), the map commands (geometry and
  features summarized), the answer, notes like "implicit filter added",
  and `status` `ok`/`error` with the traceback. A `summary` block gives
  the one-glance view (steps, command types, the planner's
  `finish_reason`, total LLM time).

In Docker the traces also go to `/var/log/cwym/traces.jsonl` on the
`traces` volume (rotating, `CWYM_TRACE_FILE_*`), so they survive
`make docker-up`/`docker-down` - the container's own stdout log does
not, and is capped at 5 x 20 MB.

**Finding a conversation.** The chat shows a "Vorgangs-ID" under every
answer's steps (expand "▸ n Schritte"); the copy button copies its
full `runId`. Any prefix of a runId or threadId works, and so does
`threadId/runId` (what older addon versions copied):

```bash
make trace ID=3f2a9c1e          # the whole conversation, readable
make traces-queries             # queries-<date>.csv: every turn's query, outcome, answer
make traces-export              # copy all trace files into traces-<date>/

# without make / on an export / on saved `docker compose logs` output:
uv run python -m cwym_agent.traces --file traces.jsonl show 3f2a9c1e
uv run python -m cwym_agent.traces --file traces.jsonl show 3f2a9c1e --json   # raw records
jq 'select(.summary.commands == [])' traces.jsonl                             # all turns with no map change
```

Locally (`make run`) traces go to stdout only, unless `CWYM_TRACE_FILE`
is set.

**Data protection.** With the default `CWYM_TRACE_CONTENT=full` the
server stores what users type (queries, chat history, answers) for as
long as the trace files are kept - intended for user tests, where
collecting real queries is the point. Tell test users, and delete the
`traces` volume (`docker volume rm cwym-agent_traces`) when the test
data is no longer needed. Where content must not be stored, set
`CWYM_TRACE_CONTENT=metadata`: traces then keep ids, step/command
names, timings, tokens and errors, but replace user-written text with
its length and drop coordinates. Ordinary INFO log lines can still contain fragments of a
query (e.g. a sub-agent's argument); use `CWYM_LOG_LEVEL=WARNING` as
well if that matters.

## Try it

```bash
curl -N -X POST http://localhost:8082/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "threadId": "demo-session", "runId": "r1",
    "messages": [{"id": "m1", "role": "user", "content": "Zeige mir Fahrradstationen in Wandsbek"}],
    "state": null, "tools": [], "context": [], "forwardedProps": {}
  }'
```

Request body is a standard AG-UI `RunAgentInput` (`threadId`/`runId`/
`messages`/`state`/`tools`/`context`/`forwardedProps`) -
`forwardedProps.portal_context` carries the requesting portal's
layers, either inline as `layers` (preferred) or as
`config_json_url`/`services_json_url` for the backend to fetch
(Section 8 scoping, see `docs/frontend-api.md`); `state`
carries the live map state for conversation-memory follow-ups (Section
10) - see `cmym-agent-architecture.md` for the full shape.

This streams an SSE event sequence:
`RUN_STARTED` → `REASONING_*` → `TOOL_CALL_*` (one per sub-agent Qwen3
decides to call, interleaved with one `TOOL_CALL_*` cycle per
`MapCommand` as `command_builder` builds it) → `TEXT_MESSAGE_*` →
`RUN_FINISHED`.

## Tests

```bash
uv run pytest
```

Fast/deterministic by default - the pipeline/API tests
(`test_api.py`) run against `StubQwen3Generator`/`StubDataServices` via
a FastAPI dependency override, and `test_qwen3_client.py`/
`test_hamburg_addr_search.py`/`test_hamburg_layers_es.py`/
`test_ogc_api_features_boundaries.py`/`test_real_data_services.py`
mock the HTTP layer directly, so no
network access or model downloads are required.

To additionally run the opt-in end-to-end tests against the real
Qwen3/vLLM server and Hamburg's real geodata APIs (requires network
access, and takes a few minutes for `test_geodata_live.py` since it
builds the full layer index):

```bash
CWYM_LIVE_TESTS=1 uv run pytest tests/test_qwen3_live.py tests/test_geodata_live.py tests/test_multiturn_live.py
```
