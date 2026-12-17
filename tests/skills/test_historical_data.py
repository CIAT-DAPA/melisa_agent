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


def test_range_results_are_annotated() -> None:
    """The ranges results get the stay-on-task note; data results not.

    Reproduces the observed failure: the model narrated the ranges
    payload as the answer (misreading single-day samples as extremes)
    and never called get_daily_climate.
    """
    skill = HistoricalDataSkill()
    memory = AgentMemory()

    # Loop: both range tools of this skill get the same note.
    for tool in (
        "get_available_climate_daily_date_ranges",
        "get_available_climate_monthly_date_ranges",
    ):
        result = {"is_error": False, "structured_content": {"result": []}}
        annotated = skill.annotate_mcp_result(tool, result, memory)

        assert annotated is not None
        assert "NOT climate data" in annotated["note"]
        assert "single-day samples" in annotated["note"]

    # Data tools are never annotated by this skill.
    assert skill.annotate_mcp_result(
        "get_daily_climate", {"is_error": False}, memory
    ) is None
    print("PASS range results are annotated")


def run_station_query(arguments, memory, responses, calls=None):
    """Run query_station_climate against scripted tool responses.

    Args:
        responses: Maps tool name -> unwrapped payload it returns.
        calls: Output list of (tool_name, arguments).
    """
    import asyncio

    import melisa.skills.historical_data.skill as hist_module

    calls = calls if calls is not None else []
    original = hist_module.execute_tool

    async def fake_execute_tool(session, tool_name, tool_arguments):
        calls.append((tool_name, tool_arguments))
        return {
            "is_error": False,
            "structured_content": {"result": responses.get(tool_name, [])},
        }

    hist_module.execute_tool = fake_execute_tool

    try:
        skill = HistoricalDataSkill()
        return asyncio.run(
            skill.handle_tool(
                "query_station_climate", arguments, memory, session=object()
            )
        )

    finally:
        hist_module.execute_tool = original


def station_memory() -> AgentMemory:
    """Memory with one saved station, as resolve_station leaves it."""
    memory = AgentMemory()
    memory.location_type = "sitio"
    memory.location_format = "location"
    memory.country = "GUATEMALA"
    memory.locations = [{"id": 188, "name": "Salama"}]
    return memory


RANGES = [
    {"name": "Precipitation", "min_date": "1982-01-01", "max_date": "2026-06-30"}
]


def test_query_station_climate_monthly() -> None:
    """The wrapper checks the range in code and runs the data tool."""
    calls: list = []
    result = run_station_query(
        {
            "temporality": "monthly",
            "start_date": "2023-01-01",
            "end_date": "2023-12-31",
        },
        station_memory(),
        {"get_available_climate_monthly_date_ranges": RANGES},
        calls,
    )

    assert result["is_error"] is False
    # Range first (in code), then the data tool with the right args.
    assert calls[0][0] == "get_available_climate_monthly_date_ranges"
    assert calls[1] == (
        "get_monthly_climate",
        {
            "location_id": 188,
            "start_date": "2023-01-01",
            "end_date": "2023-12-31",
            "detail": "summary",
        },
    )
    print("PASS query_station_climate monthly")


def test_query_station_climate_clips_and_guards() -> None:
    """Out-of-range periods clip (noted) or error; daily raw capped."""
    # Clipping: the request starts before the available range.
    calls: list = []
    result = run_station_query(
        {
            "temporality": "monthly",
            "start_date": "1970-01-01",
            "end_date": "2023-12-31",
        },
        station_memory(),
        {"get_available_climate_monthly_date_ranges": RANGES},
        calls,
    )
    assert calls[1][1]["start_date"] == "1982-01-01"
    assert "clipped" in result["note"]

    # Fully outside: clear error, no data call.
    calls = []
    result = run_station_query(
        {
            "temporality": "monthly",
            "start_date": "1970-01-01",
            "end_date": "1975-12-31",
        },
        station_memory(),
        {"get_available_climate_monthly_date_ranges": RANGES},
        calls,
    )
    assert result["is_error"] is True
    assert "1982-01-01" in result["error"]
    assert len(calls) == 1

    # Daily raw over a year: the payload matrix, enforced in code.
    result = run_station_query(
        {
            "temporality": "daily",
            "start_date": "2023-01-01",
            "end_date": "2023-12-31",
            "detail": "raw",
        },
        station_memory(),
        {"get_available_climate_daily_date_ranges": RANGES},
    )
    assert result["is_error"] is True
    assert "monthly" in result["error"]

    # No station saved and no name: the correction asks for the name.
    result = run_station_query(
        {"temporality": "monthly", "start_date": "2023-01-01"},
        AgentMemory(),
        {},
    )
    assert result["is_error"] is True
    assert "adding name=" in result["error"]
    print("PASS query_station_climate clips + guards")


def test_query_station_climate_resolves_inline() -> None:
    """With 'name' in the call, the WHOLE station flow is one call.

    Reproduces the observed failure: told to call resolve_station
    first, the model asked the USER which station 'Salama' was.
    """
    import asyncio

    import melisa.skills.historical_data.skill as hist_module
    import melisa.skills.location.skill as location_module

    memory = AgentMemory()
    calls: list = []

    async def fake_execute_tool(session, tool_name, tool_arguments):
        calls.append((tool_name, tool_arguments))

        if tool_name == "search_locations_by_name":
            payload = [
                {"id": 188, "name": "Salama", "country_name": "GUATEMALA"}
            ]
        elif tool_name == "get_available_climate_daily_date_ranges":
            payload = RANGES
        else:
            payload = {"ok": True}

        return {
            "is_error": False,
            "structured_content": {"result": payload},
        }

    original_hist = hist_module.execute_tool
    original_loc = location_module.execute_tool
    hist_module.execute_tool = fake_execute_tool
    location_module.execute_tool = fake_execute_tool

    try:
        skill = HistoricalDataSkill()
        result = asyncio.run(
            skill.handle_tool(
                "query_station_climate",
                {
                    "name": "Salama",
                    "temporality": "daily",
                    "start_date": "2023-01-01",
                    "end_date": "2023-12-31",
                    "detail": "summary",
                },
                memory,
                session=object(),
            )
        )

    finally:
        hist_module.execute_tool = original_hist
        location_module.execute_tool = original_loc

    # One model call drove: search -> (save) -> ranges -> data.
    assert [name for name, _ in calls] == [
        "search_locations_by_name",
        "get_available_climate_daily_date_ranges",
        "get_daily_climate",
    ]
    assert calls[-1][1]["location_id"] == 188
    assert result["is_error"] is False

    # The station stayed saved for the following turns.
    assert memory.location_type == "sitio"
    assert memory.country == "GUATEMALA"

    # Without a saved station AND without name, the correction tells
    # the model to add the name — never to ask the user.
    result = asyncio.run(
        skill.handle_tool(
            "query_station_climate",
            {"temporality": "monthly", "start_date": "2023-01-01"},
            AgentMemory(),
            session=object(),
        )
    )
    assert result["is_error"] is True
    assert "adding name=" in result["error"]
    assert "Never ask the user" in result["error"]
    print("PASS query_station_climate resolves inline")


def test_query_station_climate_climatology() -> None:
    """temporality='climatology' routes to get_climatology with months."""
    calls: list = []
    result = run_station_query(
        {"temporality": "climatology", "start_date": "01", "end_date": "12"},
        station_memory(),
        {},
        calls,
    )

    assert result["is_error"] is False
    assert calls == [
        (
            "get_climatology",
            {
                "location_id": 188,
                "start_month": 1,
                "end_month": 12,
                "detail": "summary",
            },
        )
    ]
    print("PASS query_station_climate climatology")


def test_query_point_climate_assembles_the_call() -> None:
    """The point wrapper builds the 7-argument call from 4 simple args.

    Reproduces the observed failure: llama3.3 narrated a plan about
    calling get_point_data_from_coordinates instead of calling it, and
    mutated the coordinates in the text.
    """
    import asyncio

    import melisa.skills.historical_data.skill as hist_module

    memory = AgentMemory()
    memory.location_type = "coord"
    memory.location_format = "spatial"
    memory.coords = (15.86812, -90.34647)
    memory.country = "GUATEMALA"
    memory.country_config = GT_CONFIG

    calls: list = []
    original = hist_module.execute_tool

    async def fake_execute_tool(session, tool_name, tool_arguments):
        calls.append((tool_name, tool_arguments))
        return {"is_error": False, "structured_content": {"result": "data"}}

    hist_module.execute_tool = fake_execute_tool

    try:
        skill = HistoricalDataSkill()
        result = asyncio.run(
            skill.handle_tool(
                "query_point_climate",
                {
                    "variable": "lluvia",
                    "temporality": "monthly",
                    "start_date": "2023-01-01",
                    "end_date": "2023-12-31",
                },
                memory,
                session=object(),
            )
        )

    finally:
        hist_module.execute_tool = original

    assert result["is_error"] is False
    assert calls == [
        (
            "get_point_data_from_coordinates",
            {
                "lat": 15.86812,
                "lon": -90.34647,
                "workspace": "climate_historical_monthly",
                "store": "climate_historical_monthly_gt_prec",
                "start_date": "2023-01-01",
                "end_date": "2023-12-31",
                "temporality": "monthly",
            },
        )
    ]

    # Without saved coordinates the model is sent to the save step.
    result = asyncio.run(
        skill.handle_tool(
            "query_point_climate",
            {"variable": "prec", "temporality": "monthly", "start_date": "2023-01-01"},
            AgentMemory(),
            session=object(),
        )
    )
    assert result["is_error"] is True
    assert "save_location_context" in result["error"]
    print("PASS query_point_climate assembles the call")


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
    test_range_results_are_annotated()
    test_query_station_climate_monthly()
    test_query_station_climate_clips_and_guards()
    test_query_station_climate_resolves_inline()
    test_query_station_climate_climatology()
    test_query_point_climate_assembles_the_call()
    test_fragment_has_payload_matrix()
    test_base_prompt_truncation_and_internals_rules()
    print("\nAll historical-data tests passed.")
