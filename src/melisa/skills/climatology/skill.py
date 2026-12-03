"""Climatology skill: typical historical climate without a time period.

The model-facing behaviour lives in SKILL.md and runs through the
server's MCP tools (get_climatology for stations,
get_point_data_from_coordinates for coordinates). The skill adds no
local tools, but it DOES enforce one invariant in code through the
``validate_mcp_call`` hook: point-data calls must take their
workspace/store from the country configuration in memory — the model
inventing those values is the observed failure mode this guards against.
"""

import logging
import re

from melisa.agent.memory import AgentMemory
from melisa.skills.base import Skill

logger = logging.getLogger(__name__)

# Months in MM format, the only accepted dates when temporality=climatology.
MONTH_PATTERN = re.compile(r"^(0[1-9]|1[0-2])$")


def collect_layer_pairs(country_config: dict) -> dict:
    """Collect every (workspace, store) pair published for a country.

    Args:
        country_config: The full country entry stored in memory by the
            Country Configuration skill.

    Returns:
        A dict mapping ``(workspace, store)`` to its temporality, built
        from every ``spatial_climate_conf`` entry of every climate
        measure (and any indicator that carries workspace/store).
    """
    pairs: dict = {}

    # Loop: every measure may publish one layer per temporality.
    for measure in country_config.get("climate_measures", []) or []:
        # Skip malformed rows defensively.
        if not isinstance(measure, dict):
            continue

        # Loop: each spatial configuration entry is one raster layer.
        for conf in measure.get("spatial_climate_conf") or []:
            # Only well-formed entries with both values are usable.
            if (
                isinstance(conf, dict)
                and conf.get("workspace")
                and conf.get("store")
            ):
                pairs[(conf["workspace"], conf["store"])] = conf.get(
                    "temporality"
                )

    # Loop: indicators occasionally publish their own layer too.
    for indicator in country_config.get("indicators", []) or []:
        if (
            isinstance(indicator, dict)
            and indicator.get("workspace")
            and indicator.get("store")
        ):
            pairs[(indicator["workspace"], indicator["store"])] = (
                indicator.get("temporality")
            )

    return pairs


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
        """Veto point-data calls whose layer values are not from config.

        Enforced invariants for ``get_point_data_from_coordinates``:

        0. The exact coordinates must be saved in memory (Location skill)
           and the call's lat/lon must MATCH them — models have been
           observed rounding "15.86812, -90.34647" down to "15, -90",
           which queries a raster pixel ~90 km away from the user's point.
        1. The country configuration must be loaded in memory (it is the
           only legitimate source of workspace/store).
        2. The (workspace, store) pair must exist in that configuration.
        3. With ``temporality="climatology"``, start_date/end_date must
           be months in MM format ("01".."12").

        Args:
            tool_name: MCP tool about to be called.
            arguments: Parsed arguments from the model.
            memory: Session memory (read-only).

        Returns:
            ``None`` to allow, or an error-result dict with a corrective
            message the model can act on.
        """
        # This skill only guards the point-data tool.
        if tool_name != "get_point_data_from_coordinates":
            return None

        # Invariant 0a: the exact coordinates must have been saved by the
        # Location skill — they are the source of truth the call is
        # checked against (this also enforces STEP 0 for coord flows).
        if memory.coords is None:
            return {
                "error": (
                    "Rejected: no coordinates are saved in the session "
                    "memory. FIRST call save_location_context with "
                    "location_type='coord', location_format='spatial' and "
                    "coords=[lat, lon] EXACTLY as the user wrote them "
                    "(all decimals, never rounded), then retry this call."
                ),
                "is_error": True,
            }

        # Invariant 0b: the call's lat/lon must match the saved exact
        # coordinates (strings are accepted, rounding is not).
        saved_lat, saved_lon = memory.coords

        try:
            call_lat = float(arguments.get("lat"))
            call_lon = float(arguments.get("lon"))

        except (TypeError, ValueError):
            call_lat = None
            call_lon = None

        # Non-numeric or mismatched coordinates are rejected with the
        # exact values to copy; 1e-6 degrees (~0.1 m) is the tolerance.
        if (
            call_lat is None
            or abs(call_lat - float(saved_lat)) > 1e-6
            or abs(call_lon - float(saved_lon)) > 1e-6
        ):
            return {
                "error": (
                    f"Rejected: lat={arguments.get('lat')} "
                    f"lon={arguments.get('lon')} do not match the exact "
                    f"coordinates saved in the session memory. Use exactly "
                    f"lat={saved_lat}, lon={saved_lon}. Never round or "
                    f"truncate coordinates."
                ),
                "is_error": True,
            }

        # Invariant 1: without the configuration there is nowhere the
        # workspace/store could legitimately have come from. The message
        # includes the exact call to make — with the country from memory
        # when available — because models copy examples far more reliably
        # than they infer signatures.
        if not isinstance(memory.country_config, dict):
            country_hint = memory.country or "<COUNTRY NAME>"

            return {
                "error": (
                    "Rejected: the country configuration is not loaded, so "
                    "workspace/store cannot be verified. FIRST call "
                    f"load_country_config(country='{country_hint}'), then "
                    "retry this call copying workspace and store EXACTLY "
                    "from its spatial_climate_conf for the requested "
                    "temporality."
                ),
                "is_error": True,
            }

        pairs = collect_layer_pairs(memory.country_config)
        workspace = arguments.get("workspace")
        store = arguments.get("store")

        # Invariant 2: the pair must be published by the configuration.
        if (workspace, store) not in pairs:
            valid = ", ".join(
                f"{ws}/{st} ({temp})" for (ws, st), temp in sorted(pairs.items())
            )

            return {
                "error": (
                    f"Rejected: workspace='{workspace}' store='{store}' are "
                    f"not published for this country — do not invent them. "
                    f"Valid workspace/store pairs (temporality): {valid}."
                ),
                "is_error": True,
            }

        # Invariant 3: climatology dates are months in MM format.
        if arguments.get("temporality") == "climatology":
            start = str(arguments.get("start_date", ""))
            end = str(arguments.get("end_date", ""))

            # Both bounds must be MM months; anything else (e.g. a
            # YYYY-MM-DD date) is the documented 422 failure.
            if not MONTH_PATTERN.match(start) or not MONTH_PATTERN.match(end):
                return {
                    "error": (
                        "Rejected: with temporality='climatology' the "
                        "start_date and end_date must be months in MM "
                        "format ('01' to '12'), e.g. start_date='01', "
                        "end_date='12' for the full year."
                    ),
                    "is_error": True,
                }

        return None
