"""Detail Level skill: classifies and persists the requested detail level.

The model-facing behaviour lives in SKILL.md; this module provides the
local tool ``save_detail_level`` that validates the value and writes it
into the session's ``AgentMemory``.
"""

import logging

from melisa.agent.memory import DETAIL_LEVELS, AgentMemory
from melisa.skills.base import Skill

logger = logging.getLogger(__name__)


class DetailLevelSkill(Skill):
    """Identifies the detail level the user asks for and stores it.

    Memory contract:
        writes: detail_level ("detail" | "aggregation" | "summary").
    """

    name = "detail_level"
    package = "melisa.skills.detail_level"
    reads = ()
    writes = ("detail_level",)

    def local_tools(self) -> list:
        """Declare ``save_detail_level`` in OpenAI tool format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "save_detail_level",
                    "description": (
                        "Persist the detail level the user is asking for "
                        "into the session memory. Call it right after "
                        "classifying the request, before querying data. "
                        "It only updates the detail level; the location "
                        "is never affected."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "detail_level": {
                                "type": "string",
                                "enum": list(DETAIL_LEVELS),
                                "description": (
                                    "detail = per-period data as-is; "
                                    "aggregation = a computation over detailed "
                                    "data (total, average, max...); "
                                    "summary = overview/summary format."
                                ),
                            },
                        },
                        "required": ["detail_level"],
                    },
                },
            }
        ]

    def handle_tool(
        self,
        tool_name: str,
        arguments: dict,
        memory: AgentMemory,
        session=None,
    ) -> dict:
        """Validate the level and write it into memory.

        Args:
            tool_name: Must be ``save_detail_level``.
            arguments: The model's arguments for the call.
            memory: Session memory to update.

        Returns:
            ``{"saved": True, "detail_level": ...}`` on success, or an
            ``is_error`` result describing what was invalid so the model
            can correct the call.
        """
        # Wiring guard: this skill only owns one tool.
        if tool_name != "save_detail_level":
            return {
                "error": (
                    f"Unknown local tool '{tool_name}' for skill detail_level."
                ),
                "is_error": True,
            }

        detail_level = arguments.get("detail_level")

        # The level must be one of the three allowed values; anything
        # else is rejected so the memory never holds an unusable value.
        if detail_level not in DETAIL_LEVELS:
            return {
                "error": (
                    f"invalid detail_level '{detail_level}'; must be one "
                    f"of {list(DETAIL_LEVELS)}."
                ),
                "is_error": True,
            }

        # Validation passed: update ONLY the detail level (the location
        # fields are owned by the Location skill and must survive).
        memory.detail_level = detail_level

        logger.info("Detail level saved: %s", detail_level)

        return {
            "saved": True,
            "detail_level": detail_level,
        }
