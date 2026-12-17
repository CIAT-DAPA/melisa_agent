"""Climatology skill: typical historical climate without a time period.

The model-facing behaviour lives in SKILL.md and runs through the
server's MCP tools (get_climatology for stations,
get_point_data_from_coordinates for coordinates). The skill adds no
local tools, but it enforces the point-data invariants in code through
the shared guard (``melisa.skills.point_data_guard``): exact saved
coordinates, configuration-backed workspace/store, matching temporality
and the correct date format per temporality.
"""

from melisa.agent.memory import AgentMemory
from melisa.skills.base import Skill
from melisa.skills.point_data_guard import validate_point_data_call


class ClimatologySkill(Skill):
    """Serves general climate (long-term normals) requests.

    Memory contract:
        reads: location_type, locations, coords, country, country_config,
            detail_level — all written by the previous skills.
        writes: nothing (data flows straight from the MCP tools to the
            model's answer).
    """

    name = "climatology"
    package = "melisa.skills.climatology"
    reads = (
        "location_type",
        "locations",
        "coords",
        "country",
        "country_config",
        "detail_level",
    )
    writes = ()

    def validate_mcp_call(
        self,
        tool_name: str,
        arguments: dict,
        memory: AgentMemory,
    ):
        """Delegate point-data calls to the shared guard.

        Args:
            tool_name: MCP tool about to be called.
            arguments: Parsed arguments from the model.
            memory: Session memory (read-only).

        Returns:
            ``None`` to allow, or the shared guard's veto dict.
        """
        # This skill only guards the point-data tool.
        if tool_name != "get_point_data_from_coordinates":
            return None

        return validate_point_data_call(arguments, memory)

    def annotate_mcp_result(
        self,
        tool_name: str,
        result: dict,
        memory: AgentMemory,
    ):
        """Append a stay-on-task note to the climatology ranges result.

        Same protection the Historical Data skill applies to its range
        tools: the ranges payload must never be narrated as an answer.

        Args:
            tool_name: Server tool that produced the result.
            result: The normalized result dict.
            memory: Session memory (unused).

        Returns:
            The result with the directive note, or ``None`` for tools
            this skill does not annotate.
        """
        # Only the climatology range tool belongs to this skill.
        if tool_name != "get_available_climate_climatology_date_ranges":
            return None

        result["note"] = (
            "These are ONLY the available month ranges per variable, "
            "NOT climate data. Do NOT answer the user from this "
            "result. NOW call get_climatology with the location_id, "
            "start_month/end_month within these ranges and the detail "
            "the question needs, and answer from THAT."
        )

        return result
