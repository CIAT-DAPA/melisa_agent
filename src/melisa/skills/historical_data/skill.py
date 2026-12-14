"""Historical Data skill: observed climate for a concrete past period.

The model-facing behaviour lives in SKILL.md and runs through the
server's MCP tools (get_daily_climate / get_monthly_climate for
stations, get_point_data_from_coordinates for coordinates). The skill
adds no local tools; it enforces the point-data invariants through the
shared guard (``melisa.skills.point_data_guard``) — same protection the
Climatology skill uses, including the YYYY-MM-DD date rule for the
daily/monthly temporalities this skill works with.
"""

from datetime import date

from melisa.agent.memory import AgentMemory
from melisa.skills.base import Skill
from melisa.skills.point_data_guard import validate_point_data_call

# Longest period (in days) a daily RAW request may cover. Beyond this the
# raw series exceeds the tool-result size cap and gets truncated, so the
# call is vetoed BEFORE hitting the server (~3 months, per SKILL.md).
MAX_DAILY_RAW_DAYS = 93


def _parse_iso_date(value) -> "date | None":
    """Parse a YYYY-MM-DD string into a date, tolerantly.

    Args:
        value: The raw start_date/end_date argument from the model.

    Returns:
        The parsed ``date``, or ``None`` when the value is missing or not
        a valid ISO date (the server will report its own field error).
    """
    # Only strings can be ISO dates; anything else is left to the server.
    if not isinstance(value, str):
        return None

    try:
        return date.fromisoformat(value.strip())

    except ValueError:
        return None


class HistoricalDataSkill(Skill):
    """Serves observed-climate requests for a concrete period.

    Memory contract:
        reads: location_type, locations, coords, country, country_config,
            detail_level — all written by the previous skills.
        writes: nothing (data flows straight from the MCP tools to the
            model's answer).
    """

    name = "historical_data"
    package = "melisa.skills.historical_data"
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

        Kept here as well as in Climatology so the protection holds even
        if one of the two data skills is deactivated; the loop takes the
        first veto, so the duplication never produces double errors.

        Args:
            tool_name: MCP tool about to be called.
            arguments: Parsed arguments from the model.
            memory: Session memory (read-only).

        Returns:
            ``None`` to allow, or the shared guard's veto dict.
        """
        # Daily station data: block raw series over long periods (they
        # blow past the result size cap and arrive truncated).
        if tool_name == "get_daily_climate":
            return self._validate_daily_raw_span(arguments)

        # This skill only guards the point-data tool beyond that.
        if tool_name != "get_point_data_from_coordinates":
            return None

        return validate_point_data_call(arguments, memory)

    def _validate_daily_raw_span(self, arguments: dict):
        """Veto get_daily_climate raw calls covering too long a period.

        Models have been observed requesting detail='raw' for a FULL YEAR
        to answer a simple total ("cuanto llovio en 2023?"): the ~1460
        daily points exceed the tool-result cap and come back truncated.
        This guard converts the SKILL.md payload matrix into code: raw
        daily series are only allowed for short periods; everything else
        has a smaller correct payload.

        Args:
            arguments: Parsed arguments of the get_daily_climate call.

        Returns:
            ``None`` to allow, or an error-result dict telling the model
            which smaller call answers the question instead.
        """
        # Only raw requests can overflow; 'summary' is always compact.
        # A missing detail is treated as raw defensively (server default).
        detail = arguments.get("detail", "raw")

        if detail != "raw":
            return None

        start = _parse_iso_date(arguments.get("start_date"))
        end = _parse_iso_date(arguments.get("end_date"))

        # Unparseable or missing dates: let the server report its own
        # validation error (this guard only measures the span).
        if start is None or end is None:
            return None

        # Within the allowed window the raw series stays small enough.
        if (end - start).days <= MAX_DAILY_RAW_DAYS:
            return None

        return {
            "error": (
                f"Rejected: get_daily_climate with detail='raw' from "
                f"{start} to {end} returns too many points and would be "
                f"truncated. Choose the smallest payload that answers "
                f"the question: for a TOTAL or AVERAGE of the period "
                f"call get_monthly_climate with the SAME location_id "
                f"and dates; for an EXTREME DAY (max/min) retry this "
                f"call with detail='summary' (it reports max/min values "
                f"WITH their dates); raw daily listings only for periods "
                f"of 3 months or less (answer longer ones in parts)."
            ),
            "is_error": True,
        }
