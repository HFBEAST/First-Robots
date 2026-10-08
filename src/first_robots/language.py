"""Offline bounded Chinese imperative grounding; not an LLM or generic NLU system."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class PickPlaceIntent:
    schema_version: str
    action: str
    object_id: str
    destination_id: str
    scene_version: str


@dataclass(frozen=True)
class InstructionResolution:
    source_text: str | None
    normalized_text: str
    status: str
    reason: str
    intent: PickPlaceIntent | None
    parser_kind: str = "offline_bounded_grammar_v1"


def validate_pick_place_intent(payload: dict, context: dict) -> PickPlaceIntent:
    """Validate a symbolic candidate independently; numeric/control fields are forbidden."""
    if not isinstance(payload, dict) or set(payload) != {field.name for field in fields(PickPlaceIntent)} or any(type(value) is not str for value in payload.values()):
        raise ValueError("Intent must contain exactly five declared string fields")
    if payload["schema_version"] != "first-robots/pick-place-intent/v1" or payload["action"] != "pick_place":
        raise ValueError("Unsupported intent schema or action")
    if payload["scene_version"] != context["scene_version"]:
        raise ValueError("Intent scene version is stale or incorrect")
    if payload["object_id"] not in {entry["object_id"] for entry in context["objects"]} or payload["destination_id"] not in {entry["destination_id"] for entry in context["destinations"]}:
        raise ValueError("Intent IDs are not registered in the scene")
    return PickPlaceIntent(**payload)


def resolve_instruction(text: str, context: dict) -> InstructionResolution:
    """Full-match only; unrecognized/ambiguous requests produce no actionable intent."""
    if not isinstance(text, str):
        return InstructionResolution(None, "", "rejected", "instruction_must_be_text", None)
    if len(text) > 256:
        return InstructionResolution(text, "", "rejected", "instruction_budget_exceeded", None)
    normalized = "".join(unicodedata.normalize("NFKC", text).split())
    if normalized.endswith(("。", ".", "!")):
        normalized = normalized[:-1]
    def unresolved(status: str, reason: str) -> InstructionResolution:
        return InstructionResolution(text, normalized, status, reason, None)
    if not normalized:
        return unresolved("needs_clarification", "empty_instruction")
    match = re.fullmatch(r"(?:请)?(?:把|将)(?P<object>.*?)(?:放到|搬到|移动到)(?P<destination>.*)", normalized)
    if match is None:
        match = re.fullmatch(r"(?:请)?抓取(?P<object>.*?)并放到(?P<destination>.*)", normalized)
    if match is None:
        return unresolved("rejected", "outside_bounded_grammar")
    selected = {}
    for slot, collection, id_field in (("object", "objects", "object_id"), ("destination", "destinations", "destination_id")):
        value = match[slot]
        if not value:
            return unresolved("needs_clarification", "missing_" + slot)
        candidates = {entry[id_field] for entry in context[collection] if value in entry["aliases"]}
        if not candidates:
            return unresolved("needs_clarification", "unknown_" + slot)
        if len(candidates) != 1:
            return unresolved("needs_clarification", "ambiguous_" + slot)
        selected[id_field] = candidates.pop()
    intent = validate_pick_place_intent({"schema_version": "first-robots/pick-place-intent/v1", "action": "pick_place", **selected, "scene_version": context["scene_version"]}, context)
    return InstructionResolution(text, normalized, "ready", "resolved", intent)
