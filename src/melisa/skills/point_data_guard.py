"""Shared pre-flight guard for raster-layer MCP calls.

The data skills (Climatology, Historical Data) query raster layers
through ``get_point_data_from_coordinates``, and the Spatial Analysis
skill through ``get_polygon_climate_stats``/``get_polygon_climate_map``;
all of them need the same invariants enforced in code — every one of
them traced back to an observed real failure:

0a. The exact coordinates must be saved in memory (Location skill) —
    enforces STEP 0 for coordinate flows.
0b. The call's lat/lon must MATCH the saved coordinates: models have been
    observed rounding "15.86812, -90.34647" down to "15, -90", querying a
    raster pixel ~90 km away from the user's point.
1.  The country configuration must be loaded in memory (it is the only
    legitimate source of workspace/store).
2.  The (workspace, store) pair must exist in that configuration: models
    have been observed inventing plausible-looking names.
3.  The pair's temporality must match the call's ``temporality`` (e.g. a
    climatology store cannot be queried as monthly).
4.  Date format per temporality: "climatology" takes months in MM format
    ("01".."12"); "daily"/"monthly" take YYYY-MM-DD dates.

A violated invariant returns an error-result dict with a corrective
message (including the exact values or call to copy); ``None`` allows
the call.
"""

import re

from melisa.agent.memory import AgentMemory

# Months in MM format, the only accepted dates when temporality=climatology.
MONTH_PATTERN = re.compile(r"^(0[1-9]|1[0-2])$")

# Calendar dates in YYYY-MM-DD, required for daily/monthly temporalities.
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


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


def validate_layer_call(
    arguments: dict,
    memory: AgentMemory,
    require_end_date: bool = True,
):
    """Validate the layer-related arguments of a raster MCP call.

    Enforces invariants 1-4 (configuration loaded, workspace/store pair
    published, pair temporality matching the call, date formats per
    temporality) shared by the point and polygon raster tools.

    Args:
        arguments: Parsed arguments from the model.
        memory: Session memory (read-only).
        require_end_date: ``True`` for tools whose schema requires
            ``end_date`` (point data); ``False`` for tools where it is
            optional (polygon tools) — a missing end_date then skips its
            format check instead of vetoing.

    Returns:
        ``None`` to allow the call, or an error-result dict (with
        ``is_error: True`` and a corrective message) to veto it.
    """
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
                "temporality. For coordinates, prefer "
                "query_point_climate: it assembles the call for you."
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
                f"Valid workspace/store pairs (temporality): {valid}. "
                f"Do not retry this tool: call query_point_climate "
                f"instead — it picks workspace and store for you."
            ),
            "is_error": True,
        }

    temporality = arguments.get("temporality")
    pair_temporality = pairs[(workspace, store)]

    # Invariant 3: the layer queried must be the one built for the call's
    # temporality (e.g. a climatology store holds 12 normals, not a
    # monthly series; mixing them returns misleading data).
    if pair_temporality is not None and temporality != pair_temporality:
        return {
            "error": (
                f"Rejected: the layer {workspace}/{store} is published "
                f"for temporality='{pair_temporality}' but the call uses "
                f"temporality='{temporality}'. Use the matching pair from "
                f"spatial_climate_conf for the requested temporality."
            ),
            "is_error": True,
        }

    start = str(arguments.get("start_date", ""))
    end_raw = arguments.get("end_date")
    end = "" if end_raw is None else str(end_raw)

    # An optional end_date that was not sent is only checked when the
    # tool's schema requires it (the server applies its own default).
    check_end = require_end_date or end_raw is not None

    # Invariant 4a: climatology dates are months in MM format.
    if temporality == "climatology":
        # Both sent bounds must be MM months; anything else (e.g. a
        # YYYY-MM-DD date) is the documented 422 failure.
        if not MONTH_PATTERN.match(start) or (
            check_end and not MONTH_PATTERN.match(end)
        ):
            return {
                "error": (
                    "Rejected: with temporality='climatology' the "
                    "start_date and end_date must be months in MM "
                    "format ('01' to '12'), e.g. start_date='01', "
                    "end_date='12' for the full year."
                ),
                "is_error": True,
            }

    # Invariant 4b: daily/monthly series take calendar dates.
    if temporality in ("daily", "monthly"):
        # Both sent bounds must be YYYY-MM-DD dates.
        if not DATE_PATTERN.match(start) or (
            check_end and not DATE_PATTERN.match(end)
        ):
            return {
                "error": (
                    f"Rejected: with temporality='{temporality}' the "
                    f"start_date and end_date must be YYYY-MM-DD dates, "
                    f"e.g. start_date='2023-01-01', end_date='2023-12-31'."
                ),
                "is_error": True,
            }

    return None


def validate_point_data_call(arguments: dict, memory: AgentMemory):
    """Validate one ``get_point_data_from_coordinates`` call.

    Args:
        arguments: Parsed arguments from the model.
        memory: Session memory (read-only).

    Returns:
        ``None`` to allow the call, or an error-result dict (with
        ``is_error: True`` and a corrective message) to veto it.
    """
    # Invariant 0a: the exact coordinates must have been saved by the
    # Location skill — they are the source of truth the call is checked
    # against (this also enforces STEP 0 for coordinate flows).
    if memory.coords is None:
        return {
            "error": (
                "Rejected: no coordinates are saved in the session "
                "memory. FIRST call save_location_context with "
                "location_type='coord', location_format='spatial' and "
                "coords=[lat, lon] EXACTLY as the user wrote them "
                "(all decimals, never rounded). Then call "
                "query_point_climate, which assembles this call for you."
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

    # Non-numeric or mismatched coordinates are rejected with the exact
    # values to copy; 1e-6 degrees (~0.1 m) is the tolerance.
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

    # Invariants 1-4 are shared with the polygon tools: delegate to the
    # common layer validator (end_date is required by this tool's schema).
    return validate_layer_call(arguments, memory, require_end_date=True)
