"""Offline tests for the Climatology skill (prompt-only skill).

A prompt-only skill has no handler to exercise, so these tests validate
its integration surface:

1. the SKILL.md fragment loads and lands in the assembled system prompt;
2. every tool the fragment names exists on the (updated) server;
3. the base prompt no longer instructs climatology outside the skill,
   and its indicator instructions match the NEW get_indicator_history
   schema (optional indicator_id/start_date/end_date);
4. the skill declares no local tools and the loop treats it as such.

Run with: uv run tests/skills/test_climatology.py
"""

import re

from melisa.agent.memory import AgentMemory
from melisa.agent.prompt_builder import BASE_PROMPT_TEMPLATE, build_system_prompt
from melisa.skills import get_active_skills
from melisa.skills.climatology.skill import ClimatologySkill

# The server's tool list as deployed (from tools/list, 2026-11-24),
# plus the local tools contributed by the skills.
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


def test_fragment_loads_and_is_injected() -> None:
    """The SKILL.md loads and appears in the assembled prompt."""
    skill = ClimatologySkill()
    fragment = skill.prompt_fragment()

    assert "SKILL: Climatology" in fragment
    assert "get_climatology" in fragment

    tools = [{"function": {"name": "demo", "description": "d"}}]
    prompt = build_system_prompt(tools, get_active_skills(), AgentMemory())

    assert "SKILL: Climatology" in prompt["content"]
    print("PASS fragment loads and is injected")


def test_fragment_names_only_real_tools() -> None:
    """Every tool mentioned by the fragment exists on the server."""
    fragment = ClimatologySkill().prompt_fragment()

    mentioned = set(re.findall(r"\b(?:get|list|find|search|save|load)_\w+", fragment))
    phantoms = mentioned - SERVER_TOOLS - LOCAL_TOOLS

    assert not phantoms, f"phantom tools in SKILL.md: {phantoms}"
    print("PASS fragment names only real tools")


def test_base_prompt_migrated() -> None:
    """Climatology left the base prompt; indicators match the new schema."""
    base = BASE_PROMPT_TEMPLATE

    # The data table must no longer route climatology (the skill does).
    table_rows = [
        line for line in base.splitlines()
        if line.strip().startswith("|") and "get_" in line
    ]
    assert not any("get_climatology" in row for row in table_rows)

    # The old (pre-update) indicator restrictions must be gone...
    assert "SOLAMENTE" not in base
    assert "no lleva fechas" not in base.lower()

    # ...replaced by the new optional server-side filters.
    assert "indicator_id" in base

    # The coord guidance now lives in the data skills; the base prompt
    # only keeps the routing rule that layer params come from the config.
    assert "configuration in memory" in base and "never invented" in base
    print("PASS base prompt migrated to the updated server")


def test_skill_declares_no_local_tools() -> None:
    """A prompt-only skill contributes no local tools to the loop."""
    skill = ClimatologySkill()

    assert skill.local_tools() == []
    assert skill.owns_tool("get_climatology") is False
    assert skill.writes == ()
    # It consumes the context produced by the previous skills.
    assert "country_config" in skill.reads
    print("PASS prompt-only skill (no local tools)")





# --- validate_mcp_call guard -------------------------------------------------

import asyncio
import json
import types

import melisa.agent.core as core_module
from melisa.agent.core import AClimateAgent
from melisa.agent.settings import Settings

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
                    "temporality": "climatology",
                    "store": "climate_historical_climatology_gt_prec",
                    "workspace": "climate_historical_climatology",
                },
                {
                    "temporality": "monthly",
                    "store": "climate_historical_monthly_gt_prec",
                    "workspace": "climate_historical_monthly",
                },
            ],
        }
    ],
    "indicators": [],
}

VALID_ARGS = {
    "lat": 15.1,
    "lon": -90.3,
    "workspace": "climate_historical_climatology",
    "store": "climate_historical_climatology_gt_prec",
    "start_date": "01",
    "end_date": "12",
    "temporality": "climatology",
}


def test_veto_without_config() -> None:
    """Without country_config in memory the call is vetoed."""
    skill = ClimatologySkill()
    memory = AgentMemory()
    # Coordinates saved (STEP 0 done) so the config invariant is the one
    # exercised here.
    memory.coords = (15.1, -90.3)
    veto = skill.validate_mcp_call(
        "get_point_data_from_coordinates", dict(VALID_ARGS), memory
    )

    assert veto is not None and veto["is_error"] is True
    assert "load_country_config" in veto["error"]
    print("PASS veto without config")


def test_veto_invented_pair_lists_valid_ones() -> None:
    """Invented workspace/store are rejected with the published pairs."""
    skill = ClimatologySkill()
    memory = AgentMemory()
    memory.country_config = GT_CONFIG
    memory.coords = (15.1, -90.3)

    arguments = dict(VALID_ARGS)
    arguments["workspace"] = "guatemala_climate"
    arguments["store"] = "precipitation"

    veto = skill.validate_mcp_call(
        "get_point_data_from_coordinates", arguments, memory
    )

    assert veto is not None and veto["is_error"] is True
    assert "do not invent" in veto["error"]
    assert "climate_historical_climatology_gt_prec" in veto["error"]
    # The correction routes to the wrapper, never to a retry of the
    # raw tool (observed: workspace=None retries until giving up).
    assert "query_point_climate" in veto["error"]
    print("PASS veto invented pair (lists valid ones)")


def test_veto_bad_climatology_dates() -> None:
    """YYYY-MM-DD dates with temporality=climatology are rejected."""
    skill = ClimatologySkill()
    memory = AgentMemory()
    memory.country_config = GT_CONFIG
    memory.coords = (15.1, -90.3)

    arguments = dict(VALID_ARGS)
    arguments["start_date"] = "2000-01-01"
    arguments["end_date"] = "2000-12-31"

    veto = skill.validate_mcp_call(
        "get_point_data_from_coordinates", arguments, memory
    )

    assert veto is not None and veto["is_error"] is True
    assert "MM" in veto["error"]
    print("PASS veto bad climatology dates")


def test_valid_call_and_other_tools_pass() -> None:
    """A config-backed call passes; unrelated tools are never vetoed."""
    skill = ClimatologySkill()
    memory = AgentMemory()
    memory.country_config = GT_CONFIG
    memory.coords = (15.1, -90.3)

    assert skill.validate_mcp_call(
        "get_point_data_from_coordinates", dict(VALID_ARGS), memory
    ) is None
    assert skill.validate_mcp_call(
        "get_daily_climate", {"location_id": 4}, memory
    ) is None
    print("PASS valid call and other tools pass")


def test_loop_veto_blocks_server_then_allows_corrected() -> None:
    """The loop serves the veto locally; the corrected call reaches MCP."""
    settings = Settings(
        mcp_url="http://unused", model="m", api_base="http://unused",
        host="localhost", port=7860, max_history_messages=20,
        max_iterations=15, max_tokens=1024, temperature=0.1,
        num_ctx=8192, log_level="INFO", max_tool_result_chars=6000,
    )
    agent = AClimateAgent(settings, skills=[ClimatologySkill()])
    agent.state.country_config = GT_CONFIG
    agent.state.coords = (15.1, -90.3)
    mcp_calls: list = []

    class F:
        def __init__(s, n, a):
            s.name = n
            s.arguments = a

    class TC:
        i = 0

        def __init__(s, n, a):
            TC.i += 1
            s.id = f"c{TC.i}"
            s.function = F(n, a)

        def model_dump(s):
            return {
                "id": s.id,
                "function": {"name": s.function.name, "arguments": s.function.arguments},
            }

    invented = dict(VALID_ARGS, workspace="guatemala_climate", store="precipitation")
    steps = iter(
        [
            ("tools", [("get_point_data_from_coordinates", invented)]),
            ("tools", [("get_point_data_from_coordinates", dict(VALID_ARGS))]),
            ("final", "Normals delivered."),
        ]
    )

    async def fake_completion(**kwargs):
        kind, payload = next(steps)
        message = types.SimpleNamespace(content=None, tool_calls=None)

        # Branch on the step kind to shape the fake response.
        if kind == "final":
            message.content = payload
        else:
            message.tool_calls = [TC(n, json.dumps(a)) for n, a in payload]

        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=message)]
        )

    async def fake_execute_tool(session, tool_name, tool_arguments):
        mcp_calls.append(tool_arguments["store"])
        return {"content": ["normals"], "is_error": False}

    core_module.acompletion = fake_completion
    core_module.execute_tool = fake_execute_tool

    answer = asyncio.run(
        agent._run_agent_loop(
            session=None,
            tools=[{"function": {"name": "get_point_data_from_coordinates", "description": "t"}}],
        )
    )

    assert answer == "Normals delivered."
    # Only the CORRECTED call reached the (fake) server.
    assert mcp_calls == ["climate_historical_climatology_gt_prec"]

    # The veto was fed back to the model as a tool error.
    tool_messages = [m for m in agent.memory if m.get("role") == "tool"]
    assert any("do not invent" in m["content"] for m in tool_messages)
    print("PASS loop veto blocks server, corrected call passes")


def test_same_call_revalidates_after_state_fix() -> None:
    """A vetoed call repeated AFTER fixing the state reaches the server.

    Reproduces the observed trap: correct args vetoed for missing config,
    config then loaded, identical retry must NOT be served the stale veto
    from the repetition cache.
    """
    from melisa.skills.base import Skill as BaseSkill

    class ConfigSetterSkill(BaseSkill):
        """Minimal local tool that simulates load_country_config."""

        name = "config_setter"

        def prompt_fragment(self) -> str:
            """No SKILL.md: the loop rebuilds the prompt per iteration."""
            return "## SKILL: config setter (test)"

        def local_tools(self):
            return [
                {
                    "type": "function",
                    "function": {
                        "name": "set_config",
                        "description": "test",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]

        def handle_tool(self, tool_name, arguments, memory, session=None):
            # Loading the configuration is the state fix under test.
            memory.country_config = GT_CONFIG
            return {"saved": True}

    settings = Settings(
        mcp_url="http://unused", model="m", api_base="http://unused",
        host="localhost", port=7860, max_history_messages=20,
        max_iterations=15, max_tokens=1024, temperature=0.1,
        num_ctx=8192, log_level="INFO", max_tool_result_chars=6000,
    )
    agent = AClimateAgent(
        settings, skills=[ClimatologySkill(), ConfigSetterSkill()]
    )
    agent.state.coords = (15.1, -90.3)
    mcp_calls: list = []

    class F:
        def __init__(s, n, a):
            s.name = n
            s.arguments = a

    class TC:
        i = 0

        def __init__(s, n, a):
            TC.i += 1
            s.id = f"c{TC.i}"
            s.function = F(n, a)

        def model_dump(s):
            return {
                "id": s.id,
                "function": {"name": s.function.name, "arguments": s.function.arguments},
            }

    steps = iter(
        [
            # 1) correct args, but no config yet -> vetoed
            ("tools", [("get_point_data_from_coordinates", dict(VALID_ARGS))]),
            # 2) the model fixes the state (simulates load_country_config)
            ("tools", [("set_config", {})]),
            # 3) IDENTICAL retry -> must re-validate and reach the server
            ("tools", [("get_point_data_from_coordinates", dict(VALID_ARGS))]),
            ("final", "Normals delivered."),
        ]
    )

    async def fake_completion(**kwargs):
        kind, payload = next(steps)
        message = types.SimpleNamespace(content=None, tool_calls=None)

        # Branch on the step kind to shape the fake response.
        if kind == "final":
            message.content = payload
        else:
            message.tool_calls = [TC(n, json.dumps(a)) for n, a in payload]

        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=message)]
        )

    async def fake_execute_tool(session, tool_name, tool_arguments):
        mcp_calls.append(tool_name)
        return {"content": ["normals"], "is_error": False}

    core_module.acompletion = fake_completion
    core_module.execute_tool = fake_execute_tool

    answer = asyncio.run(
        agent._run_agent_loop(
            session=None,
            tools=[{"function": {"name": "get_point_data_from_coordinates", "description": "t"}}],
        )
    )

    assert answer == "Normals delivered."
    # The identical retry reached the server exactly once.
    assert mcp_calls == ["get_point_data_from_coordinates"]

    # And the retry was NOT served the stale veto from the cache.
    tool_messages = [m for m in agent.memory if m.get("role") == "tool"]
    assert not any("repeated_call" in m["content"] for m in tool_messages)
    print("PASS same call re-validates after state fix (no stale veto)")


def test_veto_without_saved_coords() -> None:
    """Without coords in memory the point call is vetoed (STEP 0)."""
    skill = ClimatologySkill()
    memory = AgentMemory()
    memory.country_config = GT_CONFIG  # config loaded, coords missing

    veto = skill.validate_mcp_call(
        "get_point_data_from_coordinates", dict(VALID_ARGS), memory
    )

    assert veto is not None and veto["is_error"] is True
    assert "save_location_context" in veto["error"]
    print("PASS veto without saved coords")


def test_veto_rounded_coords() -> None:
    """Rounded lat/lon are rejected with the exact saved values.

    Reproduces the observed failure: user coords 15.86812, -90.34647,
    model call with lat='15', lon='-90'.
    """
    skill = ClimatologySkill()
    memory = AgentMemory()
    memory.country_config = GT_CONFIG
    memory.coords = (15.86812, -90.34647)

    arguments = dict(VALID_ARGS, lat="15", lon="-90")
    veto = skill.validate_mcp_call(
        "get_point_data_from_coordinates", arguments, memory
    )

    assert veto is not None and veto["is_error"] is True
    assert "lat=15.86812" in veto["error"]
    assert "lon=-90.34647" in veto["error"]
    assert "Never round" in veto["error"]
    print("PASS veto rounded coords (exact values in message)")


def test_exact_coords_pass_even_as_strings() -> None:
    """Exact coordinates pass the guard, string-typed included."""
    skill = ClimatologySkill()
    memory = AgentMemory()
    memory.country_config = GT_CONFIG
    memory.coords = (15.86812, -90.34647)

    arguments = dict(VALID_ARGS, lat="15.86812", lon="-90.34647")

    assert skill.validate_mcp_call(
        "get_point_data_from_coordinates", arguments, memory
    ) is None
    print("PASS exact coords pass (strings accepted)")


def test_climatology_ranges_are_annotated() -> None:
    """The climatology ranges result gets the stay-on-task note."""
    skill = ClimatologySkill()
    memory = AgentMemory()

    result = {"is_error": False, "structured_content": {"result": []}}
    annotated = skill.annotate_mcp_result(
        "get_available_climate_climatology_date_ranges", result, memory
    )

    assert annotated is not None
    assert "NOT climate data" in annotated["note"]
    assert "get_climatology" in annotated["note"]

    # Other tools are never annotated by this skill.
    assert skill.annotate_mcp_result(
        "get_climatology", {"is_error": False}, memory
    ) is None
    print("PASS climatology ranges are annotated")


if __name__ == "__main__":
    # Each test is independent; run them all and fail loudly on error.
    test_fragment_loads_and_is_injected()
    test_fragment_names_only_real_tools()
    test_base_prompt_migrated()
    test_skill_declares_no_local_tools()
    test_veto_without_config()
    test_veto_invented_pair_lists_valid_ones()
    test_veto_bad_climatology_dates()
    test_valid_call_and_other_tools_pass()
    test_loop_veto_blocks_server_then_allows_corrected()
    test_same_call_revalidates_after_state_fix()
    test_veto_without_saved_coords()
    test_veto_rounded_coords()
    test_exact_coords_pass_even_as_strings()
    test_climatology_ranges_are_annotated()
    print("\nAll climatology tests passed.")
