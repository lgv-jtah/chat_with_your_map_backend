"""``CommandBuilderComponent``: turns aggregated sub-agent results into an
ordered list of typed ``MapCommand``s (see ``cwym_agent.map_commands``),
and streams each one individually as its own AG-UI ``TOOL_CALL_*`` cycle
via the bridge, so the frontend can execute ``ACTIVATE_LAYER`` while
``NAVIGATE_TO_LOCATION`` is still being built, instead of waiting for a
single combined payload.

When a resolved location carries a district-level area boundary, the
build order for a "Zeigen"/"Navigieren" turn is ``[DEACTIVATE_LAYER...]
-> ACTIVATE_LAYER -> DRAW_BOUNDARY -> NAVIGATE_TO_LOCATION ->
ZOOM_TO_EXTENT``. The leading ``DEACTIVATE_LAYER``s only fire for
active layers the query explicitly named to stop showing (e.g. "zeige
U-Bahn, aber nicht mehr Fahrradstationen") - Section 10.5 rule 5; an
ordinary Zeigen turn never deactivates anything on its own, a new layer
only ever adds to what's active. ``DRAW_BOUNDARY`` draws the district
for visual context, but (unlike an earlier version of this
component) does not spatially restrict the activated layer's own
features; that's now ``FilterAgent``'s job for a "Filter" turn, via
real server-side OGC API Features CQL2 queries rather than client-side
masking (see ``cwym-agent-architecture.md`` Section 9).

Removing a filter ("zeig wieder alle") prepends ``CLEAR_FILTER ->
ACTIVATE_LAYER`` per layer the query named (Section 10.5 rule 6),
validated against the filters actually active in the map state - the
full layer comes back, since the filter turn had hidden it (or never
showed it). This runs whatever ``action_type`` the keyword detector
settled on: "Filter entfernen" contains "filter" and so detects as
"Filter", which would otherwise build nothing at all.

A "Filter" turn's own build order is ``[DEACTIVATE_LAYER] ->
APPLY_FILTER -> [ZOOM_TO_EXTENT]``. The trailing ``ZOOM_TO_EXTENT`` -
found live to be missing entirely: a spatially-scoped filter (e.g.
"Fahrradstationen in Wandsbek") pushed matched features onto the map
with no view change at all, so they could land anywhere relative to
whatever was already on screen - reuses the resolved location's
``extent`` when one exists, same field the Zeigen/Navigieren path
already uses.

A UDP analysis turn (Section 13) builds ``CLEAR_RESULT_LAYERS ->
ADD_RESULT_LAYER... -> ZOOM_TO_EXTENT``, context layers before result
layers so the result draws on top, and nothing else: the analysis is the
whole turn. An analysis with no layers (the UDP agent asked a clarifying
question, or failed) builds no commands and leaves the previous result on
the map.

``ZOOM_TO_EXTENT`` comes *after* ``NAVIGATE_TO_LOCATION`` deliberately:
the frontend executes each command as it arrives with no batching
(Section 3), and ``NAVIGATE_TO_LOCATION``'s own client-side zoom
default is tuned for a single point/address, not an area the size of a
district or a whole city - found live: navigating to the city itself
with no explicit zoom left the map zoomed in on the city center, needing a
manual zoom-out to see the city. ``ZOOM_TO_EXTENT`` fits the view to
``LocationMatch.extent`` right after, overriding that default with a
properly city/district-scaled view, while ``NAVIGATE_TO_LOCATION``
still does its own job (placing the marker).

``OPEN_TOOL`` fires for an "Öffne" turn naming a portal tool, and also
for a "Zeigen" turn that names one but resolved no layer and no
location ("Zeig mir die Legende", "Drucke die Karte") - the keyword
action detector only maps "öffne"/"open" to "Öffne", so these otherwise
built nothing. A resolved layer or location wins: "Zeige Teile von
Altona" is still a map request, not the Share panel.
"""

import logging
import re
import uuid
from collections.abc import Sequence
from typing import Any

from haystack import component
from shapely.geometry import shape

from cwym_agent.bridge import AGUIEventBridge
from cwym_agent.geodata import analysis_text
from cwym_agent.geodata.actions import detect_action
from cwym_agent.geodata.conversation_context import ConversationContext
from cwym_agent.geodata.types import ActionMatch, FilterResult
from cwym_agent.map_commands import (
    LEGACY_COMMAND_TYPES,
    ActivateLayerCommand,
    ActivateLayerPayload,
    AddResultLayerCommand,
    AddResultLayerPayload,
    ApplyFilterCommand,
    ApplyFilterPayload,
    ClearFilterCommand,
    ClearFilterPayload,
    ClearResultLayersCommand,
    Coordinates,
    DeactivateLayerCommand,
    DeactivateLayerPayload,
    DrawBoundaryCommand,
    DrawBoundaryPayload,
    FilterAreaPayload,
    FilterConditionPayload,
    FilterSpecPayload,
    HighlightFeaturesCommand,
    HighlightFeaturesPayload,
    NamedLocation,
    NavigateToLocationCommand,
    NavigateToLocationPayload,
    OpenToolCommand,
    OpenToolPayload,
    ShowChartCommand,
    ShowChartPayload,
    ZoomToExtentCommand,
    ZoomToExtentPayload,
)

logger = logging.getLogger(__name__)

# Action labels that map straight to ACTIVATE_LAYER/NAVIGATE_TO_LOCATION
# commands. "Öffne" and "Filter" get their own handling below (OPEN_TOOL,
# APPLY_FILTER respectively).
_ACTIONABLE_TYPES = {"Zeigen", "Navigieren"}

# Only guards the fallback; real hide/clear requests still need the
# planner's action_detector arguments.
_HIDE_OR_CLEAR = re.compile(
    r"\b(blende\b.*\baus\b|ausblend|versteck|entfern|nicht mehr|ohne\b|wieder alle"
    r"|hide|remove|turn off|switch off|clear|no longer"
    r"|schalte\b.*\baus\b|ausschalt|deaktivier|disable|deactivate|\boff\b)"
)


def _fallback_action(aggregated: dict[str, Any]) -> ActionMatch | None:
    """action_detector wasn't planned (CHAT-33): a resolved layer is on
    its own enough to act on - detect the action from the user's own
    query, as action_detector would have. Never for hide/clear wording:
    without the planner's deactivate/clear ids that would switch the
    layer *on*."""
    if not aggregated.get("layer"):
        return None
    query = (aggregated.get("query") or "").lower()
    if _HIDE_OR_CLEAR.search(query):
        return None
    return detect_action(query)


# Keyword -> OPEN_TOOL toolName, mirroring the keyword-matching style
# already used by action_detector (geodata/real_data_services.py). Not a
# new sub-agent - just enough to pick which Menu panel "öffne ..." means.
_TOOL_KEYWORDS: list[tuple[tuple[str, ...], str]] = [
    (("kontakt", "kontaktformular", "contact"), "CONTACT"),
    (("drucke", "drucken", "druck", "print"), "PRINT"),
    (("legende", "legend"), "LEGEND"),
    (("teile", "teilen", "share"), "SHARE"),
    # Not a bare "about": "tell me about yourself" is no request for the
    # About panel.
    (("über uns", "impressum", "about us", "imprint", "legal notice"), "ABOUT"),
]


# ~1 km at mid latitudes - a lone point result would otherwise have a
# zero-size extent and ZOOM_TO_EXTENT would zoom in as far as it can.
_MIN_EXTENT_SPAN_DEG = 0.01


def _min_span(bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    min_x, min_y, max_x, max_y = bbox
    pad_x = max(0.0, _MIN_EXTENT_SPAN_DEG - (max_x - min_x)) / 2
    pad_y = max(0.0, _MIN_EXTENT_SPAN_DEG - (max_y - min_y)) / 2
    return (min_x - pad_x, min_y - pad_y, max_x + pad_x, max_y + pad_y)


def _features_bbox(features: list[dict]) -> tuple[float, float, float, float] | None:
    """WGS84 bbox over the features' geometries, or None."""

    bounds = []
    for feature in features:
        try:
            if feature.get("geometry"):
                bounds.append(shape(feature["geometry"]).bounds)
        except (ValueError, TypeError, AttributeError):
            continue
    if not bounds:
        return None
    return (min(b[0] for b in bounds), min(b[1] for b in bounds), max(b[2] for b in bounds), max(b[3] for b in bounds))


def _detect_tool_name(query: str) -> str | None:
    # Whole words only: a plain substring check matched "teile" inside
    # "Stadtteile" (-> SHARE) and "druck" inside "Luftdruck" (-> PRINT).
    lowered = query.lower()
    for keywords, tool_name in _TOOL_KEYWORDS:
        if any(re.search(rf"\b{re.escape(keyword)}\b", lowered) for keyword in keywords):
            return tool_name
    return None


def apply_exclusive_groups(commands: list[dict], groups: Sequence[Sequence[str]]) -> list[dict]:
    """Before each ACTIVATE_LAYER of a layer in an exclusive group, a
    DEACTIVATE_LAYER for the group's other layers (except those switched
    on by the same command). Switching off a hidden layer changes
    nothing, so this doesn't depend on knowing what is visible."""

    group_of = {layer_id: group for group in groups for layer_id in group}
    result = []
    for command in commands:
        if command["type"] == "ACTIVATE_LAYER":
            activated = set(command["payload"]["layerIds"])
            siblings = sorted(
                {other for layer_id in activated for other in group_of.get(layer_id, ())} - activated
            )
            if siblings:
                result.append(
                    DeactivateLayerCommand(
                        command_id=str(uuid.uuid4()), payload=DeactivateLayerPayload(layer_ids=siblings)
                    ).model_dump(by_alias=True)
                )
        result.append(command)
    return result


@component
class CommandBuilderComponent:
    def __init__(self, exclusive_layer_groups: Sequence[Sequence[str]] = ()):
        """:param exclusive_layer_groups: the profile's groups of layers of
        which only one may be visible at a time."""

        self.exclusive_layer_groups = [list(group) for group in exclusive_layer_groups]
    @component.output_types(commands=list)
    def run(
        self,
        aggregated: dict,
        context: ConversationContext | None = None,
        bridge: AGUIEventBridge | None = None,
        supported_commands: frozenset[str] | None = None,
        language: str | None = None,
    ):
        """:param supported_commands: the command types the client executes
        (``map_commands.supported_command_types``); None = the legacy set.
        :param language: the answer language, for chart titles and labels."""

        commands = self._build_commands(
            aggregated, context, supported_commands or LEGACY_COMMAND_TYPES, language or "de"
        )
        commands = apply_exclusive_groups(commands, self.exclusive_layer_groups)
        if commands:
            logger.info("command_builder: %s", [cmd["type"] for cmd in commands])
        else:
            # The case behind "Leider konnte ich das gerade nicht auf der
            # Karte umsetzen" - worth seeing at a glance.
            logger.info("command_builder: no map commands built")
        if bridge:
            for cmd in commands:
                bridge.command(cmd)

        return {"commands": commands}

    def _build_commands(
        self,
        aggregated: dict,
        context: ConversationContext | None = None,
        supported: frozenset[str] = LEGACY_COMMAND_TYPES,
        language: str = "de",
    ) -> list[dict]:
        # Checked before the action_detector-gated branches below,
        # unconditionally: Qwen3's plan can legitimately call filter_agent
        # without also calling action_detector (the intent is already
        # implied by calling filter_agent at all - confirmed live, a plan
        # for "Filtere Krankenhäuser in Wandsbek" called only
        # location_extractor/layer_resolver/filter_agent). A resolved
        # filter_result is on its own strong enough evidence of filter
        # intent; it shouldn't depend on action_detector also having run.
        if aggregated.get("analysis_result") is not None:
            return self._build_analysis_commands(aggregated["analysis_result"])

        # "Grundschulen in Hoheluft" with Hoheluft-Ost and -West: showing
        # either would be a guess - change nothing, the answer asks back.
        if aggregated.get("ambiguous_location") is not None:
            return []

        if aggregated.get("dataset_answer") is not None:
            return self._build_dataset_commands(aggregated, context, supported, language)

        if aggregated.get("filter_result") is not None:
            return self._build_filter_commands(aggregated, context)

        action = aggregated.get("action")
        if action is None:
            action = _fallback_action(aggregated)
            if action is None:
                return []
            logger.info(
                "command_builder: no action_detector step - using %r for the resolved layer",
                action.action_type,
            )

        commands, restored_layer_ids = self._build_clear_filter_commands(action, context)

        nothing_resolved = not aggregated.get("layer") and not aggregated.get("locations")
        if action.action_type == "Öffne" or (action.action_type == "Zeigen" and nothing_resolved):
            tool_name = _detect_tool_name(aggregated.get("query", ""))
            if tool_name is not None:
                return commands + [
                    OpenToolCommand(
                        command_id=str(uuid.uuid4()),
                        payload=OpenToolPayload(tool_name=tool_name),
                    ).model_dump(by_alias=True)
                ]
            if action.action_type == "Öffne":
                return commands

        if action.action_type not in _ACTIONABLE_TYPES:
            return commands

        # Section 10.5 rule 5: only deactivates ids the query explicitly
        # named ("aber nicht mehr X") - validated against what's
        # actually active rather than trusted blindly, same defensive
        # posture as build_context's own id validation. An ordinary
        # Zeigen turn (deactivate_layer_ids empty) never deactivates
        # anything - a new layer only ever adds to what's active.
        active_layer_ids = context.map_state.active_layer_ids if context else []
        to_deactivate = [i for i in (action.deactivate_layer_ids or []) if i in active_layer_ids]
        for layer_id in to_deactivate:
            commands.append(
                DeactivateLayerCommand(
                    command_id=str(uuid.uuid4()),
                    payload=DeactivateLayerPayload(layer_ids=[layer_id]),
                ).model_dump(by_alias=True)
            )

        layer = aggregated.get("layer")
        if layer and layer.layer_id not in restored_layer_ids:
            commands.append(
                ActivateLayerCommand(
                    command_id=str(uuid.uuid4()),
                    payload=ActivateLayerPayload(layer_ids=[layer.layer_id]),
                ).model_dump(by_alias=True)
            )

        locations = aggregated.get("locations") or []
        boundary_location = next((loc for loc in locations if loc.boundary), None)

        if boundary_location:
            commands.append(
                DrawBoundaryCommand(
                    command_id=str(uuid.uuid4()),
                    payload=DrawBoundaryPayload(
                        geometry=boundary_location.boundary,
                        label=boundary_location.name,
                        kind=boundary_location.kind,
                    ),
                ).model_dump(by_alias=True)
            )

        if locations:
            commands.append(
                NavigateToLocationCommand(
                    command_id=str(uuid.uuid4()),
                    payload=NavigateToLocationPayload(
                        locations=[
                            NamedLocation(
                                name=loc.name,
                                coordinates=Coordinates(lon=loc.longitude, lat=loc.latitude),
                                kind=loc.kind,
                            )
                            for loc in locations
                        ]
                    ),
                ).model_dump(by_alias=True)
            )

        extent_location = next((loc for loc in locations if loc.extent), None)
        if extent_location:
            commands.append(
                ZoomToExtentCommand(
                    command_id=str(uuid.uuid4()),
                    payload=ZoomToExtentPayload(bbox=extent_location.extent),
                ).model_dump(by_alias=True)
            )

        return commands

    def _build_analysis_commands(self, analysis) -> list[dict]:
        if not analysis.layers:
            return []

        commands: list[dict] = [
            ClearResultLayersCommand(command_id=str(uuid.uuid4())).model_dump(by_alias=True)
        ]
        ordered = sorted(analysis.layers, key=lambda layer: layer.role != "context")
        for layer in ordered:
            commands.append(
                AddResultLayerCommand(
                    command_id=str(uuid.uuid4()),
                    payload=AddResultLayerPayload(
                        layer_key=layer.key,
                        label=layer.label,
                        role=layer.role,
                        features=layer.features,
                        feature_count=layer.feature_count,
                        total_features=layer.total_features,
                        truncated=layer.truncated,
                        geometry_type=layer.geometry_type,
                    ),
                ).model_dump(by_alias=True)
            )

        bboxes = [layer.bbox for layer in analysis.layers if layer.bbox]
        if bboxes:
            extent = _min_span(
                (
                    min(b[0] for b in bboxes),
                    min(b[1] for b in bboxes),
                    max(b[2] for b in bboxes),
                    max(b[3] for b in bboxes),
                )
            )
            commands.append(
                ZoomToExtentCommand(
                    command_id=str(uuid.uuid4()),
                    payload=ZoomToExtentPayload(bbox=extent),
                ).model_dump(by_alias=True)
            )
        return commands

    def _build_clear_filter_commands(
        self, action, context: ConversationContext | None
    ) -> tuple[list[dict], list[str]]:
        """``CLEAR_FILTER`` + ``ACTIVATE_LAYER`` for each layer whose
        filter the query asked to drop - only ids with a filter actually
        in the map state, the planner's output isn't trusted blindly.
        Also returns the restored ids so the caller doesn't activate the
        same layer twice if layer_resolver resolved it too."""

        filtered_layer_ids = [f.layer_id for f in context.map_state.filters] if context else []
        to_clear = list(dict.fromkeys(
            i for i in (action.clear_filter_layer_ids or []) if i in filtered_layer_ids
        ))

        commands: list[dict] = []
        for layer_id in to_clear:
            commands.append(
                ClearFilterCommand(
                    command_id=str(uuid.uuid4()),
                    payload=ClearFilterPayload(layer_id=layer_id),
                ).model_dump(by_alias=True)
            )
            commands.append(
                ActivateLayerCommand(
                    command_id=str(uuid.uuid4()),
                    payload=ActivateLayerPayload(layer_ids=[layer_id]),
                ).model_dump(by_alias=True)
            )
        return commands, to_clear

    def _build_dataset_commands(
        self, aggregated: dict, context: ConversationContext | None, supported: frozenset[str], language: str
    ) -> list[dict]:
        """A tier 1 analysis (architecture 14.4) on the map:

        - distribution: the attribute's display layer is switched on, plus
          SHOW_CHART if the client executes it;
        - count, top, min/max, lookup: the features it is about -
          HIGHLIGHT_FEATURES if the client executes it, else the filter
          overlay - and the view on them;
        - average, sum, or no number: the map stays as it is (apart from
          the area, if one was named).
        """

        answer = aggregated["dataset_answer"]
        if answer.status != "ok":
            return []

        if answer.as_filter:
            # The layer stays visible (it may be a WMS that colours the
            # dataset); the matches are drawn on top, also when empty so
            # an outdated overlay is replaced.
            overlay = FilterResult(
                layer_id=answer.layer_id,
                features={"type": "FeatureCollection", "features": answer.features},
                number_matched=answer.computed.total,
                label=answer.area_name,
                area_kind=answer.area_kind,
                conditions=answer.conditions,
                truncated=answer.features_truncated,
            )
            commands = self._build_filter_commands({**aggregated, "filter_result": overlay}, context, deactivate_target=False)
            bbox = None if any(cmd["type"] == "ZOOM_TO_EXTENT" for cmd in commands) else _features_bbox(answer.features)
            if bbox is not None:
                commands.append(
                    ZoomToExtentCommand(
                        command_id=str(uuid.uuid4()), payload=ZoomToExtentPayload(bbox=_min_span(bbox))
                    ).model_dump(by_alias=True)
                )
            return commands

        if answer.operation == "distribution":
            active = set(context.map_state.active_layer_ids) if context else set()
            commands = []
            if answer.display_layer and answer.display_layer not in active:
                commands.append(
                    ActivateLayerCommand(
                        command_id=str(uuid.uuid4()),
                        payload=ActivateLayerPayload(layer_ids=[answer.display_layer]),
                    ).model_dump(by_alias=True)
                )
            chart = analysis_text.chart(answer, language) if "SHOW_CHART" in supported else None
            if chart is not None:
                commands.append(
                    ShowChartCommand(command_id=str(uuid.uuid4()), payload=ShowChartPayload.model_validate(chart))
                    .model_dump(by_alias=True)
                )
            return commands + self._zoom_to_area(aggregated)

        if not answer.features or (not answer.layer_id and "HIGHLIGHT_FEATURES" not in supported):
            return self._zoom_to_area(aggregated)

        computed = answer.computed
        total = computed.total if answer.operation == "count" else len(answer.features)
        if "HIGHLIGHT_FEATURES" in supported:
            commands = [
                HighlightFeaturesCommand(
                    command_id=str(uuid.uuid4()),
                    payload=HighlightFeaturesPayload(
                        features={"type": "FeatureCollection", "features": answer.features},
                        label=answer.area_name or getattr(computed, "lookup_key", None) or answer.layer_name,
                        total_matched=total if total > len(answer.features) else None,
                    ),
                ).model_dump(by_alias=True)
            ]
            zoom = self._zoom_to_area(aggregated)
            bbox = None if zoom else _features_bbox(answer.features)
            if bbox is not None:
                zoom = [
                    ZoomToExtentCommand(
                        command_id=str(uuid.uuid4()), payload=ZoomToExtentPayload(bbox=_min_span(bbox))
                    ).model_dump(by_alias=True)
                ]
            return commands + zoom

        overlay = FilterResult(
            layer_id=answer.layer_id,
            features={"type": "FeatureCollection", "features": answer.features},
            number_matched=total,
            label=answer.area_name or getattr(computed, "lookup_key", None),
            area_kind=answer.area_kind,
            conditions=answer.conditions,
            truncated=answer.features_truncated,
        )
        commands = self._build_filter_commands({**aggregated, "filter_result": overlay}, context)
        if not any(cmd["type"] == "ZOOM_TO_EXTENT" for cmd in commands):
            bbox = _features_bbox(answer.features)
            if bbox is not None:
                commands.append(
                    ZoomToExtentCommand(
                        command_id=str(uuid.uuid4()),
                        payload=ZoomToExtentPayload(bbox=_min_span(bbox)),
                    ).model_dump(by_alias=True)
                )
        return commands

    @staticmethod
    def _zoom_to_area(aggregated: dict) -> list[dict]:
        locations = aggregated.get("locations") or []
        location = next((loc for loc in locations if loc.extent and loc.boundary), None)
        if location is None:
            return []
        return [
            ZoomToExtentCommand(
                command_id=str(uuid.uuid4()),
                payload=ZoomToExtentPayload(bbox=location.extent),
            ).model_dump(by_alias=True)
        ]

    def _build_filter_commands(
        self, aggregated: dict, context: ConversationContext | None = None, deactivate_target: bool = True
    ) -> list[dict]:
        """A "Filter" turn stands alone: shows only FilterAgent's matched
        features as an overlay, not the full unfiltered layer (unlike a
        "Zeigen"/"Navigieren" turn's ACTIVATE_LAYER) - activating the
        whole layer alongside a filtered subset would just show every
        feature twice, once highlighted and once not.

        On a follow-up, the target layer is usually already active from
        the previous turn (cmym-agent-architecture.md Section 10.7) - in
        that case DEACTIVATE_LAYER for it is emitted first, from this
        same call, so the frontend never briefly shows both the full
        layer and the filtered overlay together."""

        filter_result = aggregated.get("filter_result")
        if filter_result is None:
            return []

        total_matched = filter_result.number_matched
        shown = len(filter_result.features.get("features", []))
        truncated = filter_result.truncated or (total_matched is not None and total_matched > shown)

        commands: list[dict] = []

        active_layer_ids = context.map_state.active_layer_ids if context else []
        if deactivate_target and filter_result.layer_id in active_layer_ids:
            commands.append(
                DeactivateLayerCommand(
                    command_id=str(uuid.uuid4()),
                    payload=DeactivateLayerPayload(layer_ids=[filter_result.layer_id]),
                ).model_dump(by_alias=True)
            )

        filter_spec = None
        if filter_result.conditions or filter_result.area_kind:
            area = (
                FilterAreaPayload(name=filter_result.label, kind=filter_result.area_kind)
                if filter_result.label and filter_result.area_kind
                else None
            )
            filter_spec = FilterSpecPayload(
                conditions=[
                    FilterConditionPayload(field=c.field, operator=c.operator, value=c.value)
                    for c in filter_result.conditions
                ],
                area=area,
            )

        commands.append(
            ApplyFilterCommand(
                command_id=str(uuid.uuid4()),
                payload=ApplyFilterPayload(
                    layer_id=filter_result.layer_id,
                    features=filter_result.features,
                    label=filter_result.label,
                    total_matched=total_matched,
                    truncated=truncated,
                    filter_spec=filter_spec,
                ),
            ).model_dump(by_alias=True)
        )

        # Found live: a spatially-scoped filter (e.g. "Fahrradstationen
        # in Wandsbek") pushed the matched features as an overlay with
        # no ZOOM_TO_EXTENT at all - the results could land anywhere
        # relative to whatever the map already happened to be showing,
        # with nothing moving the view to them. Reuses the same
        # location + extent that (when present) drove FilterAgent's own
        # S_INTERSECTS predicate.
        locations = aggregated.get("locations") or []
        extent_location = next((loc for loc in locations if loc.extent), None)
        if extent_location:
            commands.append(
                ZoomToExtentCommand(
                    command_id=str(uuid.uuid4()),
                    payload=ZoomToExtentPayload(bbox=extent_location.extent),
                ).model_dump(by_alias=True)
            )

        return commands
