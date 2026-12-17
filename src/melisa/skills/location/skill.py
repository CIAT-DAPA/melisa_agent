"""Location skill: classifies and persists the requested location.

The model-facing behaviour lives in SKILL.md; this module provides the
local tool ``save_location_context`` that validates the classification
and writes it into the session's ``AgentMemory``.
"""

import json
import logging

from melisa.mcp_client.aclimate import execute_tool

from melisa.agent.memory import (
    LOCATION_FORMATS,
    LOCATION_TYPES,
    AgentMemory,
)
from melisa.skills.base import Skill

logger = logging.getLogger(__name__)

# Expected location_format for each location_type, used to validate the
# pair the model sends (spec: coord/area are spatial, sitio is location).
def _parse_coords(value):
    """Normalize a coordinates payload into a (lat, lon) float pair.

    Models serialize the same pair in several equivalent shapes between
    runs; all of these are accepted and coerced:

    - ``[15.86812, -90.34647]``: list/tuple of two numbers;
    - ``["15.86812", "-90.34647"]``: list/tuple of numeric strings;
    - ``"[15.86812, -90.34647]"``: the list JSON-encoded as ONE string;
    - ``"15.86812, -90.34647"``: a plain comma/space separated string.

    Args:
        value: The raw ``coords`` argument from the model.

    Returns:
        ``(lat, lon)`` as floats, or ``None`` when the value cannot be
        interpreted as exactly two numbers (the caller builds the error).
    """
    # String forms: strip brackets, then split on comma (or whitespace).
    if isinstance(value, str):
        text = value.strip().strip("[]()")

        # Choose the separator actually present in the text.
        parts = text.split(",") if "," in text else text.split()
        value = [part.strip() for part in parts if part.strip()]

    # Non-sequences (None, dicts, numbers) cannot be a pair.
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None

    numbers: list = []

    # Loop: coerce each component to float, rejecting booleans (which
    # Python would silently accept as ints) and non-numeric strings.
    for component in value:
        if isinstance(component, bool):
            return None

        try:
            numbers.append(float(component))

        except (TypeError, ValueError):
            return None

    return (numbers[0], numbers[1])


def _parse_locations(value):
    """Normalize a station-matches payload into a list of dicts.

    Models serialize the matches in two equivalent shapes between runs:

    - ``[{"id": 188, "name": "Salama", ...}]``: a real JSON array;
    - ``'[{"id": 188, ...}]'``: the SAME array encoded as ONE string.

    The string form is dangerous without this parsing: ``list()`` over a
    string yields its CHARACTERS, which poisons the memory with entries
    the station guard cannot verify (observed: invented location_ids
    passed unvetoed afterwards).

    Args:
        value: The raw ``locations`` argument from the model.

    Returns:
        A non-empty list of dicts that each carry an ``id``, or ``None``
        when the value cannot be interpreted as station matches (the
        caller builds the corrective error).
    """
    # String form: decode the JSON array it should contain.
    if isinstance(value, str):
        try:
            value = json.loads(value)

        except json.JSONDecodeError:
            return None

    # A single match sent as a bare object is accepted and wrapped.
    if isinstance(value, dict):
        value = [value]

    # Anything but a non-empty list cannot be a set of matches.
    if not isinstance(value, list) or not value:
        return None

    # Loop: every entry must be a dict with a usable id, otherwise the
    # station guard could not verify location_ids against it.
    for entry in value:
        if not isinstance(entry, dict) or entry.get("id") is None:
            return None

    return value


# MCP tools keyed by location_id: every one of them requires the station
# to have been resolved and saved by this skill first.
STATION_TOOLS = (
    "get_daily_climate",
    "get_monthly_climate",
    "get_climatology",
    "get_indicator_history",
    "get_available_climate_daily_date_ranges",
    "get_available_climate_monthly_date_ranges",
    "get_available_climate_climatology_date_ranges",
    "get_available_indicator_date_ranges",
)

def _country_from_matches(locations: list):
    """Derive the country from saved station matches, when unanimous.

    Args:
        locations: Normalized matches (dicts from search results).

    Returns:
        The single country name the matches agree on, or ``None`` when
        they carry none or disagree (the model must then ask the user).
    """
    countries: set = set()

    # Loop: collect each match's country under its known spellings.
    for entry in locations:
        if not isinstance(entry, dict):
            continue

        for key in ("country_name", "country"):
            value = entry.get(key)

            if isinstance(value, str) and value.strip():
                countries.add(value.strip())
                break

    # Only a unanimous answer is trustworthy.
    if len(countries) == 1:
        return countries.pop()

    return None


async def resolve_station_in_memory(
    name: str,
    country,
    memory: AgentMemory,
    session,
) -> dict:
    """Search a place name and persist the station match, in code.

    Shared by the ``resolve_station`` local tool and by
    ``query_station_climate`` (which resolves inline when the model
    sends ``name`` with the query), so the whole station flow can be
    ONE model call.

    Args:
        name: Place name to search.
        country: Country hint (optional; derived from the match).
        memory: Session memory to update on a single match.
        session: Open MCP session for the search call.

    Returns:
        ``{"saved": True, ...}`` on a single match; the compact matches
        (NOT saved) when the name is ambiguous; an ``is_error`` result
        when nothing matches or the search fails.
    """
    # Without an MCP session the search cannot run; wiring bug.
    if session is None:
        return {
            "error": "No MCP session available to search stations.",
            "is_error": True,
        }

    search_result = await execute_tool(
        session=session,
        tool_name="search_locations_by_name",
        tool_arguments={"name": name},
    )

    payload = None

    # Unwrap the server envelope ({"result": [...]}) defensively.
    if isinstance(search_result, dict) and not search_result.get("is_error"):
        structured = search_result.get("structured_content")

        if isinstance(structured, dict):
            payload = structured.get("result", structured)
        else:
            payload = structured

    # A failed search is reported as such, never as "no station".
    if not isinstance(payload, list):
        return {
            "error": (
                f"The station search failed for '{name}'. Try once "
                f"more; if it fails again, tell the user plainly."
            ),
            "is_error": True,
        }

    matches = [row for row in payload if isinstance(row, dict)]

    # No station: the name is probably an administrative area.
    if not matches:
        return {
            "error": (
                f"No station matches '{name}'. If it is a region, "
                f"municipality or department, resolve it with "
                f"resolve_area(area_name='{name}', "
                f"country='<COUNTRY>') instead. Do not invent "
                f"stations or ids."
            ),
            "is_error": True,
        }

    # Ambiguous name: report compact options WITHOUT saving, so the
    # model asks the user instead of picking silently.
    if len(matches) > 1:
        options = [
            {
                "name": row.get("name"),
                "id": row.get("id"),
                "region": row.get("admin1_name"),
                "country": row.get("country_name"),
            }
            for row in matches[:10]
        ]

        return {
            "saved": False,
            "matches": options,
            "note": (
                f"{len(matches)} stations match '{name}'. Ask the "
                f"user which one they mean and STOP; then repeat with "
                f"that exact name."
            ),
        }

    match = matches[0]
    country = country or _country_from_matches(matches)

    # Single match: persist it (same replacement semantics as
    # save_location_context).
    memory.reset_location()
    memory.location_type = "sitio"
    memory.location_format = "location"
    memory.country = country
    memory.locations = matches

    logger.info(
        "Station resolved: name=%s id=%s country=%s",
        match.get("name"),
        match.get("id"),
        country,
    )

    return {
        "saved": True,
        "location_type": "sitio",
        "station": match.get("name"),
        "location_id": match.get("id"),
        "country": country,
        "note": (
            f"Station saved: {match.get('name')} "
            f"(id={match.get('id')}). Continue NOW with the user's "
            f"ORIGINAL question: call query_station_climate with "
            f"the temporality, dates and detail the question "
            f"needs. Never describe this save to the user."
        ),
    }


EXPECTED_FORMAT = {
    "coord": "spatial",
    "sitio": "location",
    "area": "spatial",
}


class LocationSkill(Skill):
    """Identifies the location the user asks about and stores it.

    Memory contract:
        writes: location_type, location_format, country, coords,
            locations, area_name.
    """

    name = "location"
    package = "melisa.skills.location"
    reads = ()
    writes = (
        "location_type",
        "location_format",
        "country",
        "coords",
        "locations",
        "area_name",
    )

    def local_tools(self) -> list:
        """Declare ``resolve_station`` and ``save_location_context``."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "resolve_station",
                    "description": (
                        "Resolve a PLACE NAME to a climate station and "
                        "save it into the session memory. It searches "
                        "and saves by itself. Call it once per place "
                        "change, BEFORE any station data tool."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": (
                                    "Place name as the user wrote it, "
                                    "e.g. 'Salama'."
                                ),
                            },
                            "country": {
                                "type": "string",
                                "description": (
                                    "Country, when the user stated it."
                                ),
                            },
                        },
                        "required": ["name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "save_location_context",
                    "description": (
                        "Persist the identified location into the session "
                        "memory. Call it exactly once per location change, "
                        "right after classifying the location. It fully "
                        "replaces the previously saved location."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location_type": {
                                "type": "string",
                                "enum": list(LOCATION_TYPES),
                                "description": (
                                    "coord = coordinates given; sitio = station "
                                    "match found; area = administrative area."
                                ),
                            },
                            "location_format": {
                                "type": "string",
                                "enum": list(LOCATION_FORMATS),
                                "description": (
                                    "spatial for coord/area, location for sitio."
                                ),
                            },
                            "country": {
                                "type": "string",
                                "description": "Country the request refers to.",
                            },
                            "coords": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 2,
                                "maxItems": 2,
                                "description": "[lat, lon] when location_type=coord.",
                            },
                            "locations": {
                                "type": "array",
                                "items": {"type": "object"},
                                "description": (
                                    "Station matches from search_locations_by_name "
                                    "(name, id, country) when location_type=sitio."
                                ),
                            },
                            "area_name": {
                                "type": "string",
                                "description": (
                                    "Administrative area name when location_type=area."
                                ),
                            },
                        },
                        "required": ["location_type", "location_format"],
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
        """Validate the classification and write it into memory.

        Args:
            tool_name: Must be ``save_location_context``.
            arguments: The model's arguments for the call.
            memory: Session memory to update.

        Returns:
            ``{"saved": True, ...}`` echoing the stored context, or an
            ``is_error`` result describing what was invalid so the model
            can correct the call.
        """
        # resolve_station is asynchronous (it calls the MCP search
        # itself): the agent loop awaits the returned coroutine.
        if tool_name == "resolve_station":
            return self._resolve_station(arguments, memory, session)

        # Wiring guard: the only other local tool is the manual save.
        if tool_name != "save_location_context":
            return {
                "error": f"Unknown local tool '{tool_name}' for skill location.",
                "is_error": True,
            }

        location_type = arguments.get("location_type")
        location_format = arguments.get("location_format")

        # The type must be one of the three allowed values.
        if location_type not in LOCATION_TYPES:
            return {
                "error": (
                    f"invalid location_type '{location_type}'; "
                    f"must be one of {list(LOCATION_TYPES)}."
                ),
                "is_error": True,
            }

        # The format must match the type (spec mapping), so an
        # inconsistent pair is rejected with the expected value.
        if location_format != EXPECTED_FORMAT[location_type]:
            return {
                "error": (
                    f"location_format '{location_format}' does not match "
                    f"location_type '{location_type}'; expected "
                    f"'{EXPECTED_FORMAT[location_type]}'."
                ),
                "is_error": True,
            }

        # Normalize coords: models serialize the pair in several
        # equivalent shapes (list of numbers, list of numeric strings,
        # '"[lat, lon]"' as one string); all of them are accepted.
        coords = _parse_coords(arguments.get("coords"))
        # Normalize locations too: a JSON-string payload must become a
        # real list of dicts BEFORE it reaches the memory, or the
        # station guard is left with unverifiable entries.
        locations = _parse_locations(arguments.get("locations"))
        area_name = arguments.get("area_name")

        # Each type requires its payload field; reject saves that would
        # leave the memory unusable for the data skills.
        if location_type == "coord":
            # After normalization, coords must be a (lat, lon) pair.
            if coords is None:
                raw = arguments.get("coords")

                return {
                    "error": (
                        f"location_type=coord requires two numeric "
                        f"coordinates; could not parse coords={raw!r}. "
                        f"Example call: save_location_context("
                        f"location_type='coord', location_format='spatial', "
                        f"coords=[15.86812, -90.34647], country='GUATEMALA')."
                    ),
                    "is_error": True,
                }

        if location_type == "sitio" and not locations:
            return {
                "error": (
                    "location_type=sitio requires 'locations': the matches "
                    "EXACTLY as returned by search_locations_by_name (a "
                    "list of objects, each with its 'id'). Copy them from "
                    "that tool's result; do not reformat or invent them."
                ),
                "is_error": True,
            }

        if location_type == "area" and not area_name:
            return {
                "error": "location_type=area requires 'area_name'.",
                "is_error": True,
            }

        country = arguments.get("country")

        # Country omitted by the model: derive it from the matches
        # themselves (search results carry country_name). Observed:
        # the old "ask the user" note derailed the model into loading
        # the country catalogue and answering about the country,
        # forgetting the user's original question.
        if not country and locations:
            country = _country_from_matches(locations)

        # Validation passed: replace the previous location entirely
        # (spec: saving a new location overwrites the old one).
        memory.reset_location()
        memory.location_type = location_type
        memory.location_format = location_format
        memory.country = country
        memory.coords = tuple(coords) if coords else None
        memory.locations = list(locations) if locations else []
        memory.area_name = area_name

        logger.info(
            "Location saved: type=%s format=%s country=%s",
            location_type,
            location_format,
            memory.country,
        )

        result = {
            "saved": True,
            "location_type": location_type,
            "location_format": location_format,
            "country": memory.country,
        }

        # Keep the model ON TASK: the save is plumbing, never the goal.
        if location_type == "sitio" and memory.locations:
            ids = ", ".join(
                f"{loc.get('name', '?')} (id={loc.get('id')})"
                for loc in memory.locations
                if isinstance(loc, dict)
            )
            result["note"] = (
                f"Station saved: {ids}. Continue NOW with the user's "
                f"ORIGINAL question using one of these ids - station "
                f"data tools need only location_id. Do NOT load the "
                f"country catalogue for station data, and do not "
                f"describe the country to the user."
            )

        # Only when even the matches carry no country is the user asked.
        if not memory.country:
            result["note"] = (
                "country was not provided; ask the user which country "
                "this location belongs to."
            )

        return result

    async def _resolve_station(
        self,
        arguments: dict,
        memory: AgentMemory,
        session,
    ) -> dict:
        """Search a place name and persist the station match, in code.

        Replaces the model-driven search + save pair with ONE local
        tool (the proven resolve_area pattern): the match is saved
        without the model reserializing it, and the catalogue of
        matches never derails the turn.

        Args:
            arguments: ``name`` (required) and optional ``country``.
            memory: Session memory to update on a single match.
            session: Open MCP session for the search call.

        Returns:
            ``{"saved": True, ...}`` on a single match; the compact
            matches (NOT saved) when the name is ambiguous; an
            ``is_error`` result when nothing matches.
        """
        name = str(arguments.get("name") or "").strip()

        # Without a name there is nothing to resolve.
        if not name:
            return {
                "error": (
                    "resolve_station requires 'name', e.g. "
                    "resolve_station(name='Salama')."
                ),
                "is_error": True,
            }

        return await resolve_station_in_memory(
            name=name,
            country=arguments.get("country"),
            memory=memory,
            session=session,
        )

    def validate_mcp_call(
        self,
        tool_name: str,
        arguments: dict,
        memory: AgentMemory,
    ):
        """Veto station-data calls whose location_id was not resolved.

        Models have been observed INVENTING a location_id (e.g. '12345')
        instead of searching and saving the station first; the server
        answers such ids with an empty payload instead of an error, so
        the agent would wrongly report "no data". This guard enforces
        that every station tool is called with an id present in the
        session memory's saved matches.

        Args:
            tool_name: MCP tool about to be called.
            arguments: Parsed arguments from the model.
            memory: Session memory (read-only).

        Returns:
            ``None`` to allow, or an error-result dict with a corrective
            message (the valid saved stations, or the resolution steps).
        """
        # Only the station tools (those keyed by location_id) are guarded.
        if tool_name not in STATION_TOOLS:
            return None

        # Invariant 1: a station context must exist before station data
        # can be requested (STEP 0 of this skill, enforced in code).
        if not memory.locations:
            return {
                "error": (
                    "Rejected: no station is saved in the session memory "
                    "yet, so the location_id cannot be verified. Resolve "
                    "it YOURSELF now, in this same turn: call "
                    "query_station_climate with name='<place name>' and "
                    "the temporality, dates and detail the question "
                    "needs (the station is resolved and saved "
                    "automatically; resolve_station alone also works). "
                    "Never give up or apologize to the user without "
                    "resolving first: this error does not mean the "
                    "place is unknown."
                ),
                "is_error": True,
            }

        # Collect the ids of the saved matches, normalized to strings so
        # '188' and 188 compare equal.
        valid: dict = {}

        # Loop: each saved match contributes its id and name.
        for entry in memory.locations:
            # Skip malformed entries defensively.
            if isinstance(entry, dict) and entry.get("id") is not None:
                valid[str(entry["id"])] = entry.get("name", "?")

        # Defense in depth: saved entries that carry NO verifiable id
        # (e.g. a poisoned save that slipped through) must behave like
        # an empty memory, never like a free pass.
        if not valid:
            return {
                "error": (
                    "Rejected: the stations saved in the session memory "
                    "carry no usable ids, so the location_id cannot be "
                    "verified. Resolve it YOURSELF now, in this same "
                    "turn: 1) call resolve_station(name='<place "
                    "name>'); 2) call query_station_climate with the "
                    "temporality, dates and detail the question needs."
                ),
                "is_error": True,
            }

        requested = str(arguments.get("location_id"))

        # Invariant 2: the id must belong to one of the saved matches.
        if requested not in valid:
            options = ", ".join(
                f"{name} (id={id_})" for id_, name in valid.items()
            )
            # Concrete example built from the FIRST saved station, so
            # the model can copy it instead of giving up.
            first_id, first_name = next(iter(valid.items()))

            return {
                "error": (
                    f"Rejected: location_id={arguments.get('location_id')} "
                    f"is not one of the stations saved in the session "
                    f"memory — do not invent ids. Saved stations: "
                    f"{options}. Repeat the SAME call NOW, in this same "
                    f"turn, replacing only the location_id (e.g. "
                    f"location_id={first_id} for {first_name}). Never "
                    f"give up or apologize to the user: the data exists "
                    f"under that id."
                ),
                "is_error": True,
            }

        return None
