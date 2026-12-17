"""Country Configuration skill: loads per-country settings from the MCP.

The model-facing behaviour lives in SKILL.md; this module provides the
local tool ``load_country_config``, whose handler reads the server's
countries resource ("list_countries"), picks the requested country and
persists its configuration into the session's ``AgentMemory``.

The handler is ``async`` (it talks to the MCP server through the open
session); the agent loop awaits awaitable handler results.
"""

import logging

from melisa.agent.memory import AgentMemory
from melisa.mcp_client.aclimate import read_countries_resource
from melisa.skills.base import Skill

logger = logging.getLogger(__name__)

# Candidate keys under which a country entry may carry its name, tried in
# order (defensive: the resource shape is owned by the server team).
NAME_KEYS = ("name", "country", "country_name", "iso_name")


def _entry_name(entry: dict) -> str:
    """Extract the display name of one country entry.

    Args:
        entry: One country record from the resource.

    Returns:
        The first non-empty name field found, or "" when none exists.
    """
    # Loop: try each known name key until one holds a usable string.
    for key in NAME_KEYS:
        value = entry.get(key)

        if isinstance(value, str) and value.strip():
            return value

    return ""


class CountryConfigSkill(Skill):
    """Loads and persists the configuration of the requested country.

    Memory contract:
        reads: country (written by the Location skill).
        writes: country_config.
    """

    name = "country_config"
    package = "melisa.skills.country_config"
    reads = ("country",)
    writes = ("country_config",)

    def local_tools(self) -> list:
        """Declare ``load_country_config`` in OpenAI tool format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "load_country_config",
                    "description": (
                        "Load the configuration of one country from the "
                        "AClimate catalogue (available climate variables, "
                        "data formats and spatial layer parameters) and "
                        "persist it in the session memory. Call it after "
                        "the location is saved and before querying data; "
                        "do not call it again for the same country."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "country": {
                                "type": "string",
                                "description": (
                                    "Country NAME exactly as saved in the "
                                    "session memory. Example call: "
                                    "load_country_config(country='GUATEMALA')."
                                ),
                            },
                        },
                        "required": ["country"],
                    },
                },
            }
        ]

    async def handle_tool(
        self,
        tool_name: str,
        arguments: dict,
        memory: AgentMemory,
        session=None,
    ) -> dict:
        """Read the catalogue, pick the country and write the memory.

        Args:
            tool_name: Must be ``load_country_config``.
            arguments: The model's arguments (expects ``country``).
            memory: Session memory to update.
            session: Open MCP session used to read the resource.

        Returns:
            ``{"saved": True, ...}`` with a compact summary of the
            configuration, or an ``is_error`` result (unknown tool,
            missing/unknown country, or resource failure) so the model
            can correct itself or inform the user.
        """
        # Wiring guard: this skill only owns one tool.
        if tool_name != "load_country_config":
            return {
                "error": (
                    f"Unknown local tool '{tool_name}' for skill country_config."
                ),
                "is_error": True,
            }

        # The canonical argument is 'country', but models alternate the
        # spelling between runs ('country_id', 'country_name'): accept
        # the aliases instead of failing an unambiguous request.
        country = None

        # Loop: first alias carrying a usable value wins.
        for alias in ("country", "country_name", "country_id"):
            value = arguments.get(alias)

            # Keep non-empty strings and numeric ids as provided.
            if isinstance(value, str) and value.strip():
                country = value
                break

            if isinstance(value, int):
                country = value
                break

        # Without any usable value the call cannot be resolved.
        if country is None:
            return {
                "error": (
                    "load_country_config requires the country, e.g. "
                    "load_country_config(country='GUATEMALA')."
                ),
                "is_error": True,
            }

        # Without an MCP session the resource cannot be read; this only
        # happens on a wiring bug, but it must not crash the turn.
        if session is None:
            return {
                "error": "No MCP session available to read the catalogue.",
                "is_error": True,
            }

        try:
            countries = await read_countries_resource(session)

        except Exception as exc:
            # Resource missing or unparseable: report it to the model.
            logger.exception("Could not read the countries resource")

            return {
                "error": f"Could not read the countries catalogue: {exc}",
                "is_error": True,
            }

        # Normalize the request: a numeric value (or digit string) is a
        # catalogue id; anything else is a case-insensitive name.
        requested_id = None
        requested_name = None

        if isinstance(country, int):
            requested_id = country
        elif country.strip().isdigit():
            requested_id = int(country.strip())
        else:
            requested_name = country.strip().lower()

        available: list = []

        # Loop: scan the catalogue for a match by name OR id, collecting
        # every name for the not-found error message.
        for entry in countries:
            # Skip malformed entries defensively.
            if not isinstance(entry, dict):
                continue

            entry_name = _entry_name(entry)
            available.append(entry_name)

            # A match happens by case-insensitive name or by catalogue id.
            matched = (
                requested_name is not None
                and entry_name.lower() == requested_name
            ) or (
                requested_id is not None
                and entry.get("id") == requested_id
            )

            if matched:
                # The FULL entry goes to memory (data skills take the
                # workspace/store layer parameters from it later)...
                memory.country_config = entry

                logger.info(
                    "Country configuration loaded for %s", entry_name
                )

                # ...but the model receives a COMPACT summary: the full
                # entry (15KB+ for some countries) would waste context
                # and hit the tool-result truncation cap.
                result = {
                    "saved": True,
                    "country": entry_name,
                    "stations": entry.get("stations"),
                    "climate_measures": self._summarize_measures(entry),
                    "indicators": self._summarize_indicators(entry),
                }

                # With a location already resolved, this load is plumbing
                # for a data flow, never the answer. Observed: llama3.3
                # narrated this summary as the country's data offer and
                # forgot the user's question (twice: after a station
                # save and in the coordinates flow).
                if memory.location_type is not None:
                    hint = ""

                    # The coord flow continues with the query wrapper,
                    # never with the raw point tool (observed: the old
                    # note sent the model to the raw tool, which it
                    # called with workspace=None and then gave up).
                    if memory.location_type == "coord":
                        hint = (
                            " For the saved coordinates call "
                            "query_point_climate(variable=..., "
                            "temporality=..., start_date=..., "
                            "end_date=...): it picks workspace and "
                            "store by itself. Never call "
                            "get_point_data_from_coordinates directly."
                        )

                    result["note"] = (
                        "Configuration loaded (internal plumbing). The "
                        "user did NOT ask about the country's "
                        "catalogue: do NOT describe it. Continue NOW "
                        "with the user's ORIGINAL question using the "
                        "location already in SESSION MEMORY." + hint
                    )

                return result

        # No entry matched: tell the model what IS covered.
        return {
            "error": (
                f"Country '{country}' is not in the catalogue. "
                f"Available countries: {', '.join(n for n in available if n)}."
            ),
            "is_error": True,
        }

    @staticmethod
    def _summarize_measures(entry: dict) -> list:
        """Build a compact view of the country's climate measures.

        Args:
            entry: The full country entry from the resource.

        Returns:
            One small dict per measure: name, short_name, unit, where it
            exists (location/spatial) and the station temporalities. The
            workspace/store details stay out on purpose: they live in the
            memory copy and only the spatial data skills need them.
        """
        summary: list = []

        # Loop: compress each measure to the fields the model needs to
        # answer availability questions.
        for measure in entry.get("climate_measures", []) or []:
            # Skip malformed rows defensively.
            if not isinstance(measure, dict):
                continue

            summary.append(
                {
                    "name": measure.get("name"),
                    "short_name": measure.get("short_name"),
                    "unit": measure.get("unit"),
                    "location_climate": bool(measure.get("location_climate")),
                    "spatial_climate": bool(measure.get("spatial_climate")),
                    "location_temporalities": measure.get("location_climate_conf"),
                }
            )

        return summary

    @staticmethod
    def _summarize_indicators(entry: dict) -> list:
        """Build a compact view of the country's indicators.

        Args:
            entry: The full country entry from the resource.

        Returns:
            One small dict per indicator (name, short_name, unit, type,
            temporality, spatial availability). The long descriptions are
            dropped: they alone are several KB per country.
        """
        summary: list = []

        # Loop: keep only the identity fields of each indicator.
        for indicator in entry.get("indicators", []) or []:
            # Skip malformed rows defensively.
            if not isinstance(indicator, dict):
                continue

            summary.append(
                {
                    "name": indicator.get("name"),
                    "short_name": indicator.get("short_name"),
                    "unit": indicator.get("unit"),
                    "type": indicator.get("type"),
                    "temporality": indicator.get("temporality"),
                    "spatial_climate": bool(indicator.get("spatial_climate")),
                }
            )

        return summary
