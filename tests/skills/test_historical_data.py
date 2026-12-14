"""Offline tests for the Historical Data skill and the shared guard.

Covers:
1. the SKILL.md fragment loads, is injected, and names only real tools;
2. the base prompt completed its last migration: no station climate
   flow remains outside the skills, indicators keep their own section;
3. shared guard, rules specific to this skill's temporalities:
   - daily/monthly calls with non YYYY-MM-DD dates are vetoed;
   - a layer pair used with the WRONG temporality is vetoed;
   - a correct daily/monthly call passes.

Run with: uv run tests/skills/test_historical_data.py
"""

import re

from melisa.agent.memory import AgentMemory
from melisa.agent.prompt_builder import BASE_PROMPT_TEMPLATE, build_system_prompt
from melisa.skills import get_active_skills
from melisa.skills.historical_data.skill import HistoricalDataSkill

# The server's tool list as deployed plus the skills' local tools.
SERVER_TOOLS = {
    "search_locations_by_name",
    "get_daily_climate",
    "get_monthly_climate",
    "get_climatology",
    "get_available_climate_daily_date_ranges",
    "get_available_climate_monthly_date_ranges",
    "get_available_climate_climatology_date_ranges",
    "get_indicator_history",
    "get_available_indicator_date_ranges",
    "get_features_indicator",
    "list_raster_layers",
    "list_admin_area_layers",
    "find_admin_area",
    "get_point_data_from_coordinates",
    "get_polygon_climate_stats",
    "get_polygon_climate_map",
}
LOCAL_TOOLS = {
    "save_location_context",
    "save_detail_level",
    "load_country_config",
    "save_area_context",
}

# Country configuration shaped like the real resource, with one layer
# per temporality for precipitation.
GT_CONFIG = {
    "id": 6,
    "name": "GUATEMALA",
    "stations": 51,
    "climate_measures": [
        {
            "name": "Precipitation",
            "short_name": "prec",
            "location_climate": True,
            "spatial_climate": True,
            "spatial_climate_conf": [
                {
                    "temporality": "monthly",
                    "store": "climate_historical_monthly_gt_prec",
                    "workspace": "climate_historical_monthly",
                },
                {
                    "temporality": "climatology",
                    "store": "climate_historical_climatology_gt_prec",
                    "workspace": "climate_historical_climatology",
                },
            ],
        }
    ],
    "indicators": [],
}


def make_memory() -> AgentMemory:
    """Memory with the coord context the guard requires."""
    memory = AgentMemory()
    memory.coords = (15.86812, -90.34647)
    memory.country = "GUATEMALA"
    memory.country_config = GT_CONFIG
    return memory


def monthly_args() -> dict:
    """A correct monthly point call for the configured layer."""
    return {
        "lat": 15.86812,
        "lon": -90.34647,
        "workspace": "climate_historical_monthly",
        "store": "climate_historical_monthly_gt_prec",
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "temporality": "monthly",
    }


def test_fragment_loads_and_names_only_real_tools() -> None:
    """The SKILL.md loads, is injected and has no phantom tools."""
    skill = HistoricalDataSkill()
    fragment = skill.prompt_fragment()

    assert "SKILL: Historical Data" in fragment
    assert "get_monthly_climate" in fragment

    mentioned = set(re.findall(r"\b(?:get|list|find|search|save|load)_\w+", fragment))
    phantoms = mentioned - SERVER_TOOLS - LOCAL_TOOLS
    assert not phantoms, f"phantom tools in SKILL.md: {phantoms}"

    tools = [{"function": {"name": "demo", "description": "d"}}]
    prompt = build_system_prompt(tools, get_active_skills(), AgentMemory())
    assert "SKILL: Historical Data" in prompt["content"]
    print("PASS fragment loads, injected, no phantom tools")


def test_base_prompt_final_migration() -> None:
    """Station climate flows left the base prompt; indicators stayed."""
    base = BASE_PROMPT_TEMPLATE

    # The station climate tools must no longer be instructed in the base
    # prompt (the Historical Data skill owns them now)...
    assert "get_daily_climate" not in base
    assert "get_monthly_climate" not in base
    assert "transitorio" not in base

    # ...while indicators keep their own base section.
    assert "get_indicator_history" in base
    assert "get_available_indicator_date_ranges" in base

    # And the data routing points to both data skills.
    assert "Historical Data" in base
    assert "Climatology" in base
    print("PASS base prompt final migration")


def test_guard_vetoes_bad_dates_for_monthly() -> None:
    """Monthly calls need YYYY-MM-DD dates (MM months are rejected)."""
    skill = HistoricalDataSkill()
    arguments = monthly_args()
    arguments["start_date"] = "01"
    arguments["end_date"] = "12"

    veto = skill.validate_mcp_call(
        "get_point_data_from_coordinates", arguments, make_memory()
    )

    assert veto is not None and veto["is_error"] is True
    assert "YYYY-MM-DD" in veto["error"]
    print("PASS veto bad dates for monthly")


def test_guard_vetoes_wrong_temporality_pair() -> None:
    """Using the climatology layer with temporality=monthly is vetoed."""
    skill = HistoricalDataSkill()
    arguments = monthly_args()
    # The pair exists, but it is published for climatology, not monthly.
    arguments["workspace"] = "climate_historical_climatology"
    arguments["store"] = "climate_historical_climatology_gt_prec"

    veto = skill.validate_mcp_call(
        "get_point_data_from_coordinates", arguments, make_memory()
    )

    assert veto is not None and veto["is_error"] is True
    assert "temporality='climatology'" in veto["error"]
    print("PASS veto wrong temporality for the pair")


def test_correct_monthly_call_passes() -> None:
    """A config-backed monthly call with proper dates is allowed."""
    skill = HistoricalDataSkill()

    assert skill.validate_mcp_call(
        "get_point_data_from_coordinates", monthly_args(), make_memory()
    ) is None

    # Unrelated tools are never vetoed by this skill.
    assert skill.validate_mcp_call(
        "get_monthly_climate", {"location_id": 4}, make_memory()
    ) is None
    print("PASS correct monthly call passes")


def test_guard_vetoes_daily_raw_over_long_period() -> None:
    """get_daily_climate raw over a full year is vetoed with guidance.

    Reproduces the observed failure: the model requested detail='raw'
    for all of 2023 (1460 points) to answer a simple yearly total, and
    the result arrived truncated.
    """
    skill = HistoricalDataSkill()
    veto = skill.validate_mcp_call(
        "get_daily_climate",
        {
            "location_id": "188",
            "start_date": "2023-01-01",
            "end_date": "2023-12-31",
            "detail": "raw",
        },
        make_memory(),
    )

    assert veto is not None and veto["is_error"] is True
    # The veto must name the two smaller alternatives.
    assert "get_monthly_climate" in veto["error"]
    assert "detail='summary'" in veto["error"]

    # A missing detail defaults to raw on the server: same veto.
    veto = skill.validate_mcp_call(
        "get_daily_climate",
        {
            "location_id": "188",
            "start_date": "2023-01-01",
            "end_date": "2023-12-31",
        },
        make_memory(),
    )
    assert veto is not None and veto["is_error"] is True
    print("PASS veto daily raw over a long period")


def test_guard_allows_small_daily_calls() -> None:
    """Short raw periods, summaries and odd dates are all allowed."""
    skill = HistoricalDataSkill()
    memory = make_memory()

    # Raw over <= 3 months is fine (the observed valid use case).
    assert skill.validate_mcp_call(
        "get_daily_climate",
        {
            "location_id": "188",
            "start_date": "2023-03-01",
            "end_date": "2023-03-31",
            "detail": "raw",
        },
        memory,
    ) is None

    # Summary over a full year is compact and always allowed.
    assert skill.validate_mcp_call(
        "get_daily_climate",
        {
            "location_id": "188",
            "start_date": "2023-01-01",
            "end_date": "2023-12-31",
            "detail": "summary",
        },
        memory,
    ) is None

    # Unparseable dates: the server reports its own field error.
    assert skill.validate_mcp_call(
        "get_daily_climate",
        {"location_id": "188", "start_date": "01", "end_date": "12"},
        memory,
    ) is None
    print("PASS small daily calls pass")


def test_fragment_has_payload_matrix() -> None:
    """SKILL.md carries the question->temporality/detail choice matrix."""
    fragment = HistoricalDataSkill().prompt_fragment()

    # The matrix must map question types to the smallest payload...
    assert "smallest payload" in fragment
    assert "el dia mas lluvioso" in fragment
    # ...and forbid the observed failure (daily raw for a whole year).
    assert "NEVER request daily raw for a full year" in fragment
    print("PASS fragment has payload matrix")


def test_base_prompt_truncation_and_internals_rules() -> None:
    """Base prompt: self-retry on [TRUNCATED], no internals to the user."""
    base = BASE_PROMPT_TEMPLATE

    # Truncation is resolved by the agent, never delegated to the user.
    assert "NUNCA le pidas al usuario que refine" in base
    # Internal parameters and tool names never reach the user.
    assert "detalles internos" in base
    print("PASS base prompt truncation + internals rules")


if __name__ == "__main__":
    # Each test is independent; run them all and fail loudly on error.
    test_fragment_loads_and_names_only_real_tools()
    test_base_prompt_final_migration()
    test_guard_vetoes_bad_dates_for_monthly()
    test_guard_vetoes_wrong_temporality_pair()
    test_correct_monthly_call_passes()
    test_guard_vetoes_daily_raw_over_long_period()
    test_guard_allows_small_daily_calls()
    test_fragment_has_payload_matrix()
    test_base_prompt_truncation_and_internals_rules()
    print("\nAll historical-data tests passed.")
