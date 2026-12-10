"""Assembles the CWYM-Agent Haystack pipeline.

Wires ``MasterAgentComponent`` -> ``AgentExecutorComponent`` ->
``ResultAggregatorComponent`` -> ``CommandBuilderComponent`` ->
``TextResponseComponent`` together, and exposes a single ``run`` entry
point that also forwards the ``query`` and ``bridge`` inputs to every
component that needs them (matching how Haystack allows top-level
unconnected inputs to be supplied per component in
``pipeline.run(data=...)``).

``TextResponseComponent`` runs *after* ``CommandBuilderComponent``, not
in parallel from the same aggregated result - it also takes
``CommandBuilderComponent``'s ``commands`` output as an input, so the
reply it narrates is grounded in what was actually built, not just in
what sub-agents resolved (see ``TextResponseComponent``'s own
docstring for the live bug this fixes).
"""

import logging
from typing import Any

from haystack import Pipeline

from cwym_agent.bridge import AGUIEventBridge
from cwym_agent.city_profile import CityProfile, load_profile
from cwym_agent.components.agent_executor import AgentExecutorComponent
from cwym_agent.components.command_builder import CommandBuilderComponent
from cwym_agent.components.master_agent import MasterAgentComponent
from cwym_agent.components.result_aggregator import ResultAggregatorComponent
from cwym_agent.components.text_response import TextResponseComponent
from cwym_agent.geodata.conversation_context import ConversationContext
from cwym_agent.geodata.portal_catalog_resolver import LayerCatalog
from cwym_agent.llm.qwen3_client import Qwen3Client
from cwym_agent.settings import Qwen3Settings
from cwym_agent.geodata.real_data_services import RealDataServices

logger = logging.getLogger(__name__)


def build_pipeline(
    llm: Any | None = None,
    data_services: Any | None = None,
    profile: CityProfile | None = None,
) -> Pipeline:
    """Build the pipeline, wired to the real Qwen3 + geodata backends by default.

    ``llm``/``data_services`` can be overridden (e.g. with
    ``StubQwen3Generator``/``StubDataServices``) for fast, deterministic
    tests that don't depend on network access or the real vLLM server.

    ``profile`` is the deployment's city profile (Section 14.3); by
    default it's loaded from ``CWYM_CITY_PROFILE``. It is loaded first, so
    a missing or invalid profile fails before the slow warm-up. The
    default ``RealDataServices`` builds the city's data sources from it;
    its id is kept in ``pipeline.metadata["city_profile"]``.

    If ``data_services`` exposes a ``warm_up()`` method (the real
    ``RealDataServices`` does - it fetches and embeds the city's
    thousands of map layers), it is called here so the cost is paid once, when the
    pipeline is built, not on a user's first query.
    """

    profile = profile if profile is not None else load_profile()
    logger.info("City profile: %s (%s), languages %s", profile.id, profile.name, ", ".join(profile.languages))
    llm = llm if llm is not None else Qwen3Client()
    data_services = data_services if data_services is not None else RealDataServices(profile, llm=llm)

    warm_up = getattr(data_services, "warm_up", None)
    if callable(warm_up):
        warm_up()

    pipeline = Pipeline(metadata={"city_profile": profile.id})

    pipeline.add_component("master_agent", MasterAgentComponent(profile, llm=llm, layer_fields=data_services))
    pipeline.add_component("agent_executor", AgentExecutorComponent(data_services=data_services))
    pipeline.add_component("result_aggregator", ResultAggregatorComponent())
    pipeline.add_component("command_builder", CommandBuilderComponent(profile.exclusive_layer_groups))
    pipeline.add_component("text_response", TextResponseComponent(profile, llm=llm, reasoning=Qwen3Settings().reply_reasoning))

    pipeline.connect("master_agent.plan_json", "agent_executor.plan_json")
    pipeline.connect("agent_executor.execution_log", "result_aggregator.execution_log")
    pipeline.connect("result_aggregator.aggregated", "command_builder.aggregated")
    pipeline.connect("result_aggregator.aggregated", "text_response.aggregated")
    pipeline.connect("command_builder.commands", "text_response.commands")

    return pipeline


def run_pipeline(
    pipeline: Pipeline,
    query: str,
    bridge: AGUIEventBridge | None = None,
    allowed_layer_ids: list[str] | None = None,
    context: ConversationContext | None = None,
    layer_catalog: LayerCatalog | None = None,
    language: str | None = None,
    supported_commands: frozenset[str] | None = None,
) -> str:
    """Run the pipeline for one query, returning the final response text.

    :param allowed_layer_ids: the requesting portal's own layer ids
        (``PortalCatalogResolver``, Section 8), or ``None`` to search
        the city's full layer catalog unscoped.
    :param context: this request's validated conversation context
        (Section 10) - map state + recent history. ``None`` on a
        request with no usable ``portal_context``/state to validate
        against.
    :param layer_catalog: the same portal catalog ``allowed_layer_ids``
        was derived from, threaded separately because sub-agents/NLG
        need layer *metadata* (names, an active layer's typ/url for
        FilterAgent targeting), not just the bare id list.
    :param language: the turn's answer language (``cwym_agent.language``);
        None means the profile's default.
    :param supported_commands: the MapCommand types the client executes
        (``map_commands.supported_command_types``); None = the legacy set.
    """

    result = pipeline.run(
        data={
            "master_agent": {
                "query": query,
                "context": context,
                "layer_catalog": layer_catalog,
                "bridge": bridge,
                "language": language,
            },
            "agent_executor": {
                "bridge": bridge,
                "allowed_layer_ids": allowed_layer_ids,
                "context": context,
                "layer_catalog": layer_catalog,
            },
            "result_aggregator": {"query": query},
            "command_builder": {
                "context": context,
                "bridge": bridge,
                "supported_commands": supported_commands,
                "language": language,
            },
            "text_response": {
                "query": query,
                "context": context,
                "layer_catalog": layer_catalog,
                "bridge": bridge,
                "language": language,
                "supported_commands": supported_commands,
            },
        }
    )

    return result["text_response"]["response_text"]
