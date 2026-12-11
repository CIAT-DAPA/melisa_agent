"""Location skill: classifies and persists the requested location.

The model-facing behaviour lives in SKILL.md; this module provides the
local tool ``save_location_context`` that validates the classification
and writes it into the session's ``AgentMemory``.
"""

import json
import logging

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
        """Declare ``save_location_context`` in OpenAI tool format."""
        return [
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
        # Wiring guard: this skill only owns one tool.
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

        # Validation passed: replace the previous location entirely
        # (spec: saving a new location overwrites the old one).
        memory.reset_location()
        memory.location_type = location_type
        memory.location_format = location_format
        memory.country = arguments.get("country")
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

        # Remind the model to resolve the country when it was omitted.
        if not memory.country:
            result["note"] = (
                "country was not provided; ask the user which country "
                "this location belongs to."
            )

        return result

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
                    "it YOURSELF now, in this same turn: 1) call "
                    "search_locations_by_name(name='<place name>'); "
                    "2) call save_location_context with the matches; "
                    "3) query the data again with a real id from those "
                    "matches, choosing the temporality and detail the "
                    "question needs (see the data skills). Never give up "
                    "or apologize to the user without SEARCHING first: "
                    "this error does not mean the place is unknown."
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
                    "turn: 1) call search_locations_by_name(name='<place "
                    "name>'); 2) call save_location_context passing the "
                    "matches EXACTLY as that tool returned them; 3) query "
                    "the data again with a real id from those matches."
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
