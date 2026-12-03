"""Offline tests for the Detail Level skill (no LLM, no MCP needed).

Covers:
1. valid saves for the three levels;
2. invalid values rejected without touching memory;
3. coexistence: saving the detail level never clobbers the location
   written by the Location skill, and vice versa;
4. loop integration: both skills active in one turn, each local tool
   routed in-process, both memory fields populated.

Run with: uv run tests/skills/test_detail_level.py
"""

import asyncio
import json
import types

import melisa.agent.core as core_module
from melisa.agent.core import AClimateAgent
from melisa.agent.memory import AgentMemory
from melisa.agent.settings import Settings
from melisa.skills.detail_level.skill import DetailLevelSkill
from melisa.skills.location.skill import LocationSkill


def make_settings() -> Settings:
    """Build fixed Settings so tests never depend on the local .env."""
    return Settings(
        mcp_url="http://unused",
        model="test-model",
        api_base="http://unused",
        host="localhost",
        port=7860,
        max_history_messages=20,
        max_iterations=15,
        max_tokens=1024,
        temperature=0.1,
        num_ctx=8192,
        log_level="INFO",
        max_tool_result_chars=6000,
    )


def test_valid_levels() -> None:
    """Each allowed level is saved and echoed back."""
    skill = DetailLevelSkill()
    memory = AgentMemory()

    # Loop: every allowed value must save successfully.
    for level in ("detail", "aggregation", "summary"):
        result = skill.handle_tool(
            "save_detail_level", {"detail_level": level}, memory
        )
        assert result.get("saved") is True
        assert memory.detail_level == level

    print("PASS valid levels")


def test_invalid_levels_rejected() -> None:
    """Unknown values are rejected and memory stays untouched."""
    skill = DetailLevelSkill()
    memory = AgentMemory()

    # Loop: each invalid payload must return is_error without writing.
    for arguments in ({"detail_level": "full"}, {"detail_level": None}, {}):
        result = skill.handle_tool("save_detail_level", arguments, memory)
        assert result.get("is_error") is True, arguments

    assert memory.detail_level is None
    print("PASS invalid levels rejected")


def test_no_clobber_between_skills() -> None:
    """Detail saves keep the location; location saves keep the level."""
    location = LocationSkill()
    detail = DetailLevelSkill()
    memory = AgentMemory()

    # The Location skill writes a station context first.
    location.handle_tool(
        "save_location_context",
        {
            "location_type": "sitio",
            "location_format": "location",
            "country": "AMAZONIA",
            "locations": [{"name": "CONDAGUA", "id": 4}],
        },
        memory,
    )

    # Saving a detail level must NOT touch any location field.
    detail.handle_tool(
        "save_detail_level", {"detail_level": "aggregation"}, memory
    )
    assert memory.location_type == "sitio"
    assert memory.country == "AMAZONIA"
    assert memory.detail_level == "aggregation"

    # Saving a NEW location resets location fields but keeps the level
    # (reset_location() preserves detail_level by design).
    location.handle_tool(
        "save_location_context",
        {
            "location_type": "area",
            "location_format": "spatial",
            "area_name": "Putumayo",
        },
        memory,
    )
    assert memory.location_type == "area"
    assert memory.detail_level == "aggregation"

    # Both fields must show up in the prompt summary together.
    summary = memory.to_prompt_summary()
    assert "detail_level: aggregation" in summary
    assert "area_name: Putumayo" in summary
    print("PASS no clobber between skills")


def test_loop_routes_both_local_tools() -> None:
    """One turn can run both local tools in-process, none via MCP."""
    agent = AClimateAgent(
        make_settings(), skills=[LocationSkill(), DetailLevelSkill()]
    )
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
            # Model searches (MCP), then saves location and level (local).
            ("tools", [("search_locations_by_name", {"name": "CONDAGUA"})]),
            (
                "tools",
                [
                    (
                        "save_location_context",
                        {
                            "location_type": "sitio",
                            "location_format": "location",
                            "country": "AMAZONIA",
                            "locations": [{"name": "CONDAGUA", "id": 4}],
                        },
                    ),
                    ("save_detail_level", {"detail_level": "detail"}),
                ],
            ),
            ("final", "Context ready."),
        ]
    )

    async def fake_completion(**kwargs):
        """Serve the next scripted step as an LLM response."""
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
        """Record MCP-routed calls only."""
        mcp_calls.append(tool_name)
        return {"content": ["ok"], "is_error": False}

    core_module.acompletion = fake_completion
    core_module.execute_tool = fake_execute_tool

    answer = asyncio.run(
        agent._run_agent_loop(
            session=None,
            tools=[{"function": {"name": "search_locations_by_name", "description": "t"}}],
            system_prompt={"role": "system", "content": "test"},
        )
    )

    assert answer == "Context ready."
    # Only the search reached the (fake) MCP server.
    assert mcp_calls == ["search_locations_by_name"]
    # Both local tools wrote their fields into the same memory.
    assert agent.state.location_type == "sitio"
    assert agent.state.detail_level == "detail"
    print("PASS loop routes both local tools")


if __name__ == "__main__":
    # Each test is independent; run them all and fail loudly on error.
    test_valid_levels()
    test_invalid_levels_rejected()
    test_no_clobber_between_skills()
    test_loop_routes_both_local_tools()
    print("\nAll detail-level tests passed.")
