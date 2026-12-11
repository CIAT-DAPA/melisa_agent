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
