"""Historical Data skill: observed climate for a concrete past period.

The model-facing behaviour lives in SKILL.md and runs through the
server's MCP tools (get_daily_climate / get_monthly_climate for
stations, get_point_data_from_coordinates for coordinates). The skill
adds no local tools; it enforces the point-data invariants through the
shared guard (``melisa.skills.point_data_guard``) — same protection the
Climatology skill uses, including the YYYY-MM-DD date rule for the
daily/monthly temporalities this skill works with.
"""

import logging
from datetime import date

from melisa.agent.memory import AgentMemory
from melisa.mcp_client.aclimate import execute_tool
from melisa.skills.base import Skill
from melisa.skills.location.skill import resolve_station_in_memory
from melisa.skills.point_data_guard import validate_point_data_call
from melisa.skills.raster_query import (
    describe_available_pairs,
    ensure_country_config,
    normalize_variable,
    select_raster_pair,
    validate_query_dates,
)

logger = logging.getLogger(__name__)

# Range tool per station temporality, called IN CODE by the wrapper to
# clip the requested period to the really available data.
RANGE_TOOLS = {
    "daily": "get_available_climate_daily_date_ranges",
    "monthly": "get_available_climate_monthly_date_ranges",
}

# Data tool per station temporality.
STATION_DATA_TOOLS = {
    "daily": "get_daily_climate",
    "monthly": "get_monthly_climate",
}

# Longest period (in days) a daily RAW request may cover. Beyond this the
# raw series exceeds the tool-result size cap and gets truncated, so the
# call is vetoed BEFORE hitting the server (~3 months, per SKILL.md).
MAX_DAILY_RAW_DAYS = 93


def _parse_month(value, default: int):
    """Parse a month argument ('01'..'12' or 1..12) tolerantly.

    Args:
        value: The raw month argument from the model.
        default: Month used when the argument was omitted.

    Returns:
        The month as an int in 1..12, or ``None`` when invalid.
    """
    # Omitted months take the climatology default (full year).
    if value is None or str(value).strip() == "":
        return default

    text = str(value).strip()

    if text.isdigit() and 1 <= int(text) <= 12:
        return int(text)

    return None


def _span_days(start: str, end: str) -> int:
    """Days between two ISO dates (0 when either cannot be parsed)."""
    start_date = _parse_iso_date(start)
    end_date = _parse_iso_date(end)

    # Unparseable bounds disable the span check (the server validates).
    if start_date is None or end_date is None:
        return 0

    return (end_date - start_date).days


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

    def local_tools(self) -> list:
        """Declare the code-side query wrappers for stations and points."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "query_station_climate",
                    "description": (
                        "Query climate data of the station saved in the "
                        "session memory (resolve_station first). It "
                        "checks the available ranges and clips the "
                        "period by itself."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": (
                                    "Place name as the user wrote it "
                                    "(e.g. 'Salama'); the station is "
                                    "resolved and saved automatically. "
                                    "Omit it to reuse the saved one."
                                ),
                            },
                            "country": {
                                "type": "string",
                                "description": (
                                    "Country, when the user stated it."
                                ),
                            },
                            "temporality": {
                                "type": "string",
                                "enum": [
                                    "daily",
                                    "monthly",
                                    "climatology",
                                ],
                                "description": (
                                    "monthly by default; daily only for "
                                    "day-level questions; climatology "
                                    "for typical/no-period questions."
                                ),
                            },
                            "start_date": {
                                "type": "string",
                                "description": (
                                    "YYYY-MM-DD; for climatology a "
                                    "month in MM format ('01'..'12')."
                                ),
                            },
                            "end_date": {
                                "type": "string",
                                "description": (
                                    "Same format as start_date."
                                ),
                            },
                            "detail": {
                                "type": "string",
                                "enum": ["summary", "raw"],
                                "description": (
                                    "summary (default) reports totals "
                                    "and extremes WITH their dates; raw "
                                    "lists every value."
                                ),
                            },
                        },
                        "required": ["temporality", "start_date"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "query_point_climate",
                    "description": (
                        "Query raster climate data for the coordinates "
                        "saved in the session memory. It picks the "
                        "right raster layer by itself."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "variable": {
                                "type": "string",
                                "description": (
                                    "Climate variable: prec, tmax, "
                                    "tmin, rad or et0."
                                ),
                            },
                            "temporality": {
                                "type": "string",
                                "enum": [
                                    "daily",
                                    "monthly",
                                    "annual",
                                    "climatology",
                                ],
                                "description": (
                                    "monthly by default; climatology "
                                    "for typical/no-period questions."
                                ),
                            },
                            "start_date": {
                                "type": "string",
                                "description": (
                                    "YYYY-MM-DD; for climatology a "
                                    "month in MM format ('01'..'12')."
                                ),
                            },
                            "end_date": {
                                "type": "string",
                                "description": (
                                    "Same format as start_date."
                                ),
                            },
                        },
                        "required": [
                            "variable",
                            "temporality",
                            "start_date",
                        ],
                    },
                },
            },
        ]

    def handle_tool(
        self,
        tool_name: str,
        arguments: dict,
        memory: AgentMemory,
        session=None,
    ):
        """Route the query wrappers (both asynchronous).

        Args:
            tool_name: One of the wrappers declared above.
            arguments: Parsed arguments from the model.
            memory: Session memory (location/coords/config).
            session: Open MCP session for the server calls.

        Returns:
            The coroutine the agent loop awaits.
        """
        if tool_name == "query_station_climate":
            return self._query_station_climate(arguments, memory, session)

        if tool_name == "query_point_climate":
            return self._query_point_climate(arguments, memory, session)

        return {
            "error": (
                f"Unknown local tool '{tool_name}' for skill "
                f"historical_data."
            ),
            "is_error": True,
        }

    async def _query_station_climate(
        self,
        arguments: dict,
        memory: AgentMemory,
        session,
    ) -> dict:
        """Assemble and run one station climate query in code.

        Args:
            arguments: temporality, start_date, optional end_date and
                detail.
            memory: Session memory (saved station matches).
            session: Open MCP session.

        Returns:
            The data tool's result, or an ``is_error`` correction.
        """
        # A station must be resolved; with 'name' in the call it is
        # resolved INLINE (search + save in code), so the whole station
        # flow is ONE model call. Observed without this: the model,
        # told to call resolve_station, asked the USER which station
        # Salama was instead.
        stations = [
            entry
            for entry in (memory.locations or [])
            if isinstance(entry, dict) and entry.get("id") is not None
        ]

        name = str(arguments.get("name") or "").strip()

        if not stations and name:
            resolved = await resolve_station_in_memory(
                name=name,
                country=arguments.get("country"),
                memory=memory,
                session=session,
            )

            # Ambiguity or failure is returned as is (ask the user /
            # redirect to areas); a save falls through to the query.
            if not resolved.get("saved"):
                return resolved

            stations = [
                entry
                for entry in memory.locations
                if isinstance(entry, dict) and entry.get("id") is not None
            ]

        if not stations:
            return {
                "error": (
                    "Rejected: no station is saved in the session "
                    "memory. Repeat this call adding name='<the place "
                    "the user named>' — the station is resolved "
                    "automatically. Never ask the user which station "
                    "it is."
                ),
                "is_error": True,
            }

        # Several saved matches: the user must pick, never the model.
        if len(stations) > 1:
            options = ", ".join(
                f"{s.get('name', '?')} (id={s.get('id')})" for s in stations
            )

            return {
                "error": (
                    f"Several stations are saved: {options}. Ask the "
                    f"user which one they mean and STOP."
                ),
                "is_error": True,
            }

        location_id = stations[0]["id"]

        # Without an MCP session nothing can be queried; wiring bug.
        if session is None:
            return {
                "error": "No MCP session available to query the station.",
                "is_error": True,
            }

        temporality = str(
            arguments.get("temporality") or "monthly"
        ).strip()
        detail = arguments.get("detail")
        detail = detail if detail in ("summary", "raw") else "summary"

        # Climatology runs through get_climatology with month numbers.
        if temporality == "climatology":
            start_month = _parse_month(arguments.get("start_date"), 1)
            end_month = _parse_month(arguments.get("end_date"), 12)

            # Unparseable months get the corrective example.
            if start_month is None or end_month is None:
                return {
                    "error": (
                        "With temporality='climatology' the dates are "
                        "months, e.g. start_date='01', end_date='12' "
                        "for the full year."
                    ),
                    "is_error": True,
                }

            return await execute_tool(
                session=session,
                tool_name="get_climatology",
                tool_arguments={
                    "location_id": location_id,
                    "start_month": start_month,
                    "end_month": end_month,
                    "detail": detail,
                },
            )

        # Only the station temporalities are served here.
        if temporality not in STATION_DATA_TOOLS:
            return {
                "error": (
                    f"temporality='{temporality}' is not valid for "
                    f"station data: use 'daily', 'monthly' or "
                    f"'climatology'."
                ),
                "is_error": True,
            }

        date_error = validate_query_dates(
            temporality,
            arguments.get("start_date"),
            arguments.get("end_date"),
        )

        if date_error is not None:
            return date_error

        start = str(arguments.get("start_date")).strip()
        end_raw = arguments.get("end_date")
        end = str(end_raw).strip() if end_raw else None

        # The available range is consulted IN CODE and the period is
        # clipped to it (the model used to narrate the ranges payload
        # to the user as if it were the data).
        overall_min, overall_max = await self._station_range(
            session, temporality, location_id
        )

        clipped = False

        if overall_min and overall_max:
            # Fully outside the range: report it, never query.
            if start > overall_max or (end and end < overall_min):
                return {
                    "error": (
                        f"The station has {temporality} data only "
                        f"from {overall_min} to {overall_max}. Tell "
                        f"the user the available range and ask."
                    ),
                    "is_error": True,
                }

            if start < overall_min:
                start, clipped = overall_min, True

            if end is None or end > overall_max:
                end, clipped = overall_max, True

        elif end is None:
            # Without a known range an open period cannot be defaulted.
            return {
                "error": (
                    "Provide end_date as well (YYYY-MM-DD), e.g. "
                    "end_date='2023-12-31'."
                ),
                "is_error": True,
            }

        # The payload matrix, enforced in code: a raw daily series
        # longer than ~3 months would be truncated anyway.
        if (
            temporality == "daily"
            and detail == "raw"
            and _span_days(start, end) > MAX_DAILY_RAW_DAYS
        ):
            return {
                "error": (
                    f"detail='raw' with daily data is limited to "
                    f"periods of 3 months or less ({start} to {end} is "
                    f"longer). For totals or averages use "
                    f"temporality='monthly'; for extreme days use "
                    f"detail='summary'; for a long daily listing, "
                    f"query one quarter at a time."
                ),
                "is_error": True,
            }

        result = await execute_tool(
            session=session,
            tool_name=STATION_DATA_TOOLS[temporality],
            tool_arguments={
                "location_id": location_id,
                "start_date": start,
                "end_date": end,
                "detail": detail,
            },
        )

        # Make the clipping visible to the model so the answer names
        # the REAL period served.
        if clipped and isinstance(result, dict):
            result["note"] = (
                f"The requested period was clipped to the available "
                f"data: {start} to {end}. Mention the served period."
            )

        return result

    async def _query_point_climate(
        self,
        arguments: dict,
        memory: AgentMemory,
        session,
    ) -> dict:
        """Assemble and run one raster point query in code.

        Args:
            arguments: variable, temporality, start_date, optional
                end_date (and country as a hint).
            memory: Session memory (coords + country configuration).
            session: Open MCP session.

        Returns:
            The point tool's result, or an ``is_error`` correction.
        """
        # The exact coordinates must be saved first (Location skill).
        if memory.coords is None:
            return {
                "error": (
                    "Rejected: no coordinates are saved in the session "
                    "memory. FIRST call save_location_context with "
                    "location_type='coord', location_format='spatial' "
                    "and coords=[lat, lon] EXACTLY as the user wrote "
                    "them, then repeat this call."
                ),
                "is_error": True,
            }

        # Without an MCP session nothing can be queried; wiring bug.
        if session is None:
            return {
                "error": "No MCP session available to query the point.",
                "is_error": True,
            }

        # The configuration is loaded IN CODE when missing: the model
        # never needs a separate load_country_config call here.
        config_error = await ensure_country_config(
            memory,
            session,
            arguments.get("country") or memory.country,
        )

        if config_error is not None:
            return config_error

        temporality = str(
            arguments.get("temporality") or "monthly"
        ).strip()
        variable = normalize_variable(arguments.get("variable"))

        pair = select_raster_pair(
            memory.country_config, variable, temporality
        )

        # No layer for that combination: list what really exists.
        if pair is None:
            return {
                "error": (
                    f"No raster layer exists for variable="
                    f"'{arguments.get('variable')}' with temporality="
                    f"'{temporality}' in this country. Available "
                    f"variable (temporality) combinations: "
                    f"{describe_available_pairs(memory.country_config)}. "
                    f"Pick one of those."
                ),
                "is_error": True,
            }

        # Climatology defaults to the full year of normals.
        start = str(arguments.get("start_date") or "").strip()
        end_raw = arguments.get("end_date")
        end = str(end_raw).strip() if end_raw else None

        if temporality == "climatology":
            start = start or "01"
            end = end or "12"

        # The point tool's schema requires both bounds.
        if not end:
            return {
                "error": (
                    "Provide end_date as well, e.g. "
                    "end_date='2023-12-31' (or '12' for climatology)."
                ),
                "is_error": True,
            }

        date_error = validate_query_dates(temporality, start, end)

        if date_error is not None:
            return date_error

        lat, lon = memory.coords

        return await execute_tool(
            session=session,
            tool_name="get_point_data_from_coordinates",
            tool_arguments={
                "lat": float(lat),
                "lon": float(lon),
                "workspace": pair[0],
                "store": pair[1],
                "start_date": start,
                "end_date": end,
                "temporality": temporality,
            },
        )

    @staticmethod
    async def _station_range(session, temporality: str, location_id):
        """Read the station's overall available range for one temporality.

        Args:
            session: Open MCP session.
            temporality: "daily" or "monthly".
            location_id: Station id.

        Returns:
            ``(min_date, max_date)`` as ISO strings, or ``(None, None)``
            when the range cannot be read (the query proceeds unclipped).
        """
        result = await execute_tool(
            session=session,
            tool_name=RANGE_TOOLS[temporality],
            tool_arguments={"location_id": location_id},
        )

        # Errors or unexpected shapes simply disable the clipping.
        if not isinstance(result, dict) or result.get("is_error"):
            return (None, None)

        structured = result.get("structured_content")
        rows = (
            structured.get("result")
            if isinstance(structured, dict)
            else structured
        )

        if not isinstance(rows, list):
            return (None, None)

        mins = []
        maxs = []

        # Loop: every variable contributes its own range; the overall
        # window is the union (ISO strings compare chronologically).
        for row in rows:
            if isinstance(row, dict):
                if row.get("min_date"):
                    mins.append(str(row["min_date"]))
                if row.get("max_date"):
                    maxs.append(str(row["max_date"]))

        if not mins or not maxs:
            return (None, None)

        return (min(mins), max(maxs))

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

    def annotate_mcp_result(
        self,
        tool_name: str,
        result: dict,
        memory: AgentMemory,
    ):
        """Append a stay-on-task note to the date-ranges results.

        Observed: llama3.3 narrated the *_date_ranges payload to the
        user as if it were the climate data, misreading the single-day
        samples (value_at_min/max_date) as extremes, and never called
        the data tool.

        Args:
            tool_name: Server tool that produced the result.
            result: The normalized result dict.
            memory: Session memory (unused).

        Returns:
            The result with the directive note, or ``None`` for tools
            this skill does not annotate.
        """
        # Only the daily/monthly range tools belong to this skill.
        if tool_name not in (
            "get_available_climate_daily_date_ranges",
            "get_available_climate_monthly_date_ranges",
        ):
            return None

        result["note"] = (
            "These are ONLY the available date ranges per variable, "
            "NOT climate data (value_at_min_date/value_at_max_date are "
            "single-day samples, never totals or extremes). Do NOT "
            "answer the user from this result. NOW call "
            "get_daily_climate or get_monthly_climate with the "
            "location_id, start_date/end_date clipped to these ranges "
            "and the detail the question needs, and answer from THAT."
        )

        return result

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
