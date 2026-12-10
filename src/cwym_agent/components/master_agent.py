"""``MasterAgentComponent``: query planning.

Analyzes the user query (German or English) and produces an execution plan deciding
which sub-agents ``AgentExecutorComponent`` should call. Uses the Qwen3
reasoning trace during planning, streamed into the AG-UI bridge as a
``REASONING_*`` event sequence when a bridge is provided.

When conversation context (cmym-agent-architecture.md Section 10) is
available, the current map state / recent history is rendered into a
German context block and prepended to the query text handed to
``Qwen3Client.plan()`` - ``plan()`` places its ``query`` argument
verbatim as the user-role turn, next to the system prompt and tool
definitions built here from the city profile (``plan_request``), so
this only enriches what the planner sees of *this turn*, without
touching the profile-dependent part of that system prompt. A follow-up
like "Kannst du mir nur die Gymnasien zeigen?" only has a chance of
resolving correctly if the planner can see that a Schulen layer is
already active.
"""

import logging
import re
from typing import Any

from haystack import component

from cwym_agent import observability
from cwym_agent.bridge import AGUIEventBridge
from cwym_agent.city_profile import CityProfile
from cwym_agent.geodata.conversation_context import (
    ConversationContext,
    planning_rules_block,
    render_context_block,
)
from cwym_agent.geodata.layer_fields import LayerHint
from cwym_agent.geodata.portal_catalog_resolver import LayerCatalog
from cwym_agent.language import LANGUAGE_NAMES
from cwym_agent.llm.qwen3_client import Qwen3Client
from cwym_agent.sub_agents import as_openai_tools, sub_agent_specs

logger = logging.getLogger(__name__)

_PLAN_SYSTEM_PROMPT = (
    "Du bist der Planungs-Agent von CWYM (Chat with your Map), einem "
    "Chatbot für {city_genitive} Masterportal-Kartensystem. Analysiere die "
    "{query_language} Nutzeranfrage und rufe die passenden Werkzeuge auf, um "
    "Ort, Kartenebene und/oder gewünschte Aktion aufzulösen. Rufe nur "
    "die Werkzeuge auf, die für die Anfrage tatsächlich relevant sind. "
    "Wenn die Anfrage keinen Bezug zur Karte hat (z.B. Small Talk), rufe "
    "kein Werkzeug auf."
)

# Rules that hold for every request, first turn included; appended to the
# system prompt (constant per profile/language, so it stays cacheable). Has no
# format placeholders of its own.
_GENERAL_PLANNING_RULES = (
    "Regeln:\n"
    "- Eine Anfrage, die Objekte anzeigen, filtern, zählen oder auswerten "
    "will, braucht immer eine Kartenebene: plane dafür layer_resolver (oder, "
    "bei einer Folgefrage, filter_agent mit der layerId einer aktiven "
    "Ebene), nie nur location_extractor.\n"
    "- Soll gefiltert, gezählt oder ausgewertet werden, plane layer_resolver "
    "und filter_agent (mit operation) in derselben Antwort zusammen, nie "
    "nacheinander."
)

_ANALYSIS_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwie viele\b|\banzahl\b|\bhow many\b|\bnumber of\b"), "count"),
    (re.compile(r"\bverteil|\bdistribution\b|\bbreakdown\b"), "distribution"),
)


def _with_missing_analysis_step(steps: list[dict], query: str) -> list[dict]:
    """Append a filter_agent step when an analysis question was planned with
    layer_resolver only. There is a single planning round, so a filter_agent
    the model leaves out would never run and the question stays unanswered."""

    names = {step.get("agent_name") for step in steps}
    if "layer_resolver" not in names or names & {"filter_agent", "udp_analysis"}:
        return steps
    lowered = query.lower()
    for pattern, operation in _ANALYSIS_PATTERNS:
        if pattern.search(lowered):
            return [*steps, {"agent_name": "filter_agent", "args": {"query": query, "operation": operation}}]
    return steps


def plan_request(profile: CityProfile, language: str) -> dict:
    """The planner's system prompt and tools for ``profile``'s city and a
    query in ``language``, as keyword arguments for ``llm.plan()``. The
    prompts stay German for every language (the data is German); only the
    query's language is named."""

    return {
        "system_prompt": _PLAN_SYSTEM_PROMPT.format(
            city_genitive=profile.prompt.city_genitive,
            query_language=LANGUAGE_NAMES[language].adjective,
        )
        + "\n\n"
        + _GENERAL_PLANNING_RULES,
        "tools": as_openai_tools(sub_agent_specs(profile)),
    }


@component
class MasterAgentComponent:
    def __init__(self, profile: CityProfile, llm: Any | None = None, layer_fields: Any | None = None):
        """:param layer_fields: optional source of field hints for the active
        layers - anything with ``describe_layers(layer_ids, catalog)``
        (``RealDataServices``); without it the prompt names the layers only."""

        self.llm = llm if llm is not None else Qwen3Client()
        self._layer_fields = layer_fields
        self.default_language = profile.default_language
        # Same condition under which sub_agent_specs offers udp_analysis.
        self._with_analysis = profile.analysis_agent is not None
        self._plan_requests = {language: plan_request(profile, language) for language in profile.languages}

    @component.output_types(plan_json=dict)
    def run(
        self,
        query: str,
        context: ConversationContext | None = None,
        layer_catalog: LayerCatalog | None = None,
        bridge: AGUIEventBridge | None = None,
        language: str | None = None,
    ):
        """:param language: the answer language (ISO 639-1) resolved for
        this turn; None means the profile's default."""

        request = self._plan_requests[language or self.default_language]
        prompt = self._build_planning_prompt(query, context, layer_catalog)
        observability.set_planning_prompt(prompt)

        if bridge:
            reasoning_tokens: list[str] = []
            plan = self.llm.plan(
                prompt,
                **request,
                streaming_callback=lambda chunk: reasoning_tokens.append(chunk.content),
            )
            bridge.reasoning("".join(reasoning_tokens))
        else:
            plan = self.llm.plan(prompt, **request)

        steps = plan.get("steps", [])
        completed = _with_missing_analysis_step(steps, query)
        if completed is not steps:
            operation = completed[-1]["args"]["operation"]
            logger.info("master_agent: analysis question without filter_agent - added filter_agent(%s)", operation)
            observability.note("implicit filter_agent added: analysis question planned only layer_resolver")
            plan = {**plan, "steps": completed}
            steps = completed
        if not steps:
            logger.info("master_agent: empty plan - no sub-agent will run")
        elif observability.content_logged():
            logger.info("master_agent: plan %s", [(s["agent_name"], s.get("args", {})) for s in steps])
        else:
            logger.info("master_agent: plan %s", [s["agent_name"] for s in steps])

        return {"plan_json": plan}

    def _build_planning_prompt(
        self, query: str, context: ConversationContext | None, layer_catalog: LayerCatalog | None
    ) -> str:
        if context is None:
            return query

        context_block = render_context_block(context, layer_catalog, self._layer_hints(context, layer_catalog))
        if not context_block:
            # First turn, or a follow-up with genuinely nothing to carry
            # forward - the bare query on purpose: the follow-up rules refer
            # to state that does not exist, and the rules that apply to any
            # request live in the system prompt.
            return query

        return f'{context_block}\n\n{planning_rules_block(self._with_analysis)}\nNutzeranfrage: "{query}"'

    def _layer_hints(self, context: ConversationContext, layer_catalog: LayerCatalog | None) -> dict[str, LayerHint] | None:
        active = context.map_state.active_layer_ids
        describe = getattr(self._layer_fields, "describe_layers", None)
        if not active or not callable(describe):
            return None
        try:
            return describe(active, layer_catalog)
        except Exception:
            logger.warning("master_agent: layer field hints failed, planning without them", exc_info=True)
            return None
