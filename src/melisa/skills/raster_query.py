"""Shared helpers for the code-side climate query wrappers.

The query wrappers (``query_area_climate``, ``query_point_climate``,
``query_station_climate``) assemble the real MCP calls IN CODE, because
the model cannot reliably put 7 copied arguments together (observed
repeatedly with llama3.3). This module holds the pieces they share:
variable normalization, raster-pair selection from the country
configuration, date validation per temporality, and loading the country
configuration from the catalogue resource.
"""

import logging

from melisa.agent.memory import AgentMemory
from melisa.mcp_client.aclimate import read_countries_resource
from melisa.skills.point_data_guard import (
    DATE_PATTERN,
    MONTH_PATTERN,
    collect_layer_pairs,
)

logger = logging.getLogger(__name__)

# Common spellings of each climate variable, mapped to the short name
# the raster stores end with (climate_historical_monthly_co_prec).
VARIABLE_ALIASES = {
    "prec": "prec",
    "precipitation": "prec",
    "precipitacion": "prec",
    "lluvia": "prec",
    "rain": "prec",
    "rainfall": "prec",
    "tmax": "tmax",
    "maximum temperature": "tmax",
    "temperatura maxima": "tmax",
    "tmin": "tmin",
    "minimum temperature": "tmin",
    "temperatura minima": "tmin",
    "rad": "rad",
    "solar radiation": "rad",
    "radiacion solar": "rad",
    "radiacion": "rad",
    "et0": "et0",
    "evapotranspiration": "et0",
    "evapotranspiracion": "et0",
}


def normalize_variable(value) -> str:
    """Map a model-provided variable spelling to its short name.

    Args:
        value: The raw ``variable`` argument from the model.

    Returns:
        The short name ("prec", "tmax", ...) or the cleaned input when
        no alias matches (pair selection then decides).
    """
    cleaned = str(value or "").strip().casefold()

    return VARIABLE_ALIASES.get(cleaned, cleaned)


def select_raster_pair(config: dict, variable: str, temporality: str):
    """Pick the (workspace, store) pair for one variable + temporality.

    The server's naming convention puts the variable's short name at
    the end of the store (``climate_historical_monthly_co_prec``).

    Args:
        config: The country entry stored in memory.
        variable: Normalized variable short name.
        temporality: Requested temporality.

    Returns:
        The ``(workspace, store)`` tuple, or ``None`` when no published
        pair matches.
    """
    pairs = collect_layer_pairs(config or {})

    # Loop: first pair matching both conditions wins (sorted for
    # deterministic behaviour across runs).
    for (workspace, store), pair_temporality in sorted(pairs.items()):
        if pair_temporality != temporality:
            continue

        if store.casefold().endswith("_" + variable.casefold()):
            return (workspace, store)

    return None


def describe_available_pairs(config: dict) -> str:
    """List the published variable/temporality combinations.

    Args:
        config: The country entry stored in memory.

    Returns:
        A compact "var (temporality)" listing for corrective errors.
    """
    pairs = collect_layer_pairs(config or {})

    return ", ".join(
        sorted(
            {
                f"{store.casefold().rsplit('_', 1)[-1]} ({temp})"
                for (_, store), temp in pairs.items()
                if temp
            }
        )
    )


def validate_query_dates(
    temporality: str,
    start_date: str,
    end_date,
):
    """Validate the period arguments for one raster query.

    Args:
        temporality: Requested temporality.
        start_date: Start bound as the model sent it.
        end_date: End bound, or ``None`` when omitted.

    Returns:
        ``None`` when the formats are right, or an error-result dict
        with the corrective example.
    """
    start = str(start_date or "").strip()
    end = str(end_date).strip() if end_date else None

    # Climatology takes months in MM format.
    if temporality == "climatology":
        if not MONTH_PATTERN.match(start) or (
            end and not MONTH_PATTERN.match(end)
        ):
            return {
                "error": (
                    "With temporality='climatology' the dates are "
                    "months in MM format, e.g. start_date='01', "
                    "end_date='12' for the full year."
                ),
                "is_error": True,
            }

        return None

    # Every other temporality takes calendar dates.
    if not DATE_PATTERN.match(start) or (end and not DATE_PATTERN.match(end)):
        return {
            "error": (
                f"With temporality='{temporality}' the dates must be "
                f"YYYY-MM-DD, e.g. start_date='2023-01-01', "
                f"end_date='2023-12-31'."
            ),
            "is_error": True,
        }

    return None


def config_matches_country(config, country) -> bool:
    """Check whether a loaded configuration belongs to this country.

    Args:
        config: The country entry currently in memory (any value).
        country: Country name requested now.

    Returns:
        ``True`` when the entry's name matches, case-insensitively.
    """
    # Only dict configs can be compared.
    if not isinstance(config, dict) or not country:
        return False

    # Loop: the catalogue has spelled the name under several keys.
    for key in ("name", "country", "country_name"):
        value = config.get(key)

        if isinstance(value, str) and value.strip():
            return (
                value.strip().casefold() == str(country).strip().casefold()
            )

    return False


async def ensure_country_config(
    memory: AgentMemory,
    session,
    country,
):
    """Make sure the country configuration is loaded in memory.

    Loads the catalogue entry IN CODE (same source as
    ``load_country_config``) when memory has no configuration for the
    requested country, so the model never needs that extra call.

    Args:
        memory: Session memory (``country_config`` is written here).
        session: Open MCP session.
        country: Country the request refers to.

    Returns:
        ``None`` on success, or an error-result dict to feed back.
    """
    # A matching configuration is already in memory: nothing to do.
    if config_matches_country(memory.country_config, country):
        return None

    # Without a country name the catalogue cannot be filtered.
    if not country or not str(country).strip():
        return {
            "error": (
                "The country is unknown, so the raster layers cannot "
                "be verified. Ask the user which country the location "
                "belongs to and STOP."
            ),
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

    requested = str(country).strip().casefold()
    available: list = []

    # Loop: first case-insensitive name match wins.
    for entry in countries:
        # Skip malformed entries defensively.
        if not isinstance(entry, dict):
            continue

        name = str(
            entry.get("name")
            or entry.get("country")
            or entry.get("country_name")
            or ""
        ).strip()
        available.append(name)

        if name and name.casefold() == requested:
            memory.country_config = entry

            logger.info("Country configuration loaded for %s", name)

            return None

    return {
        "error": (
            f"Country '{country}' is not in the catalogue. Available "
            f"countries: {', '.join(n for n in available if n)}."
        ),
        "is_error": True,
    }
