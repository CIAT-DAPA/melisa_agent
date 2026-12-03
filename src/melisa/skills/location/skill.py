"""Location skill: classifies and persists the requested location.

The model-facing behaviour lives in SKILL.md; this module provides the
local tool ``save_location_context`` that validates the classification
and writes it into the session's ``AgentMemory``.
"""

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
        locations = arguments.get("locations")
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
                    "location_type=sitio requires the 'locations' matches "
                    "from search_locations_by_name."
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
