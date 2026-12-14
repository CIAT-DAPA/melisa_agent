"""Offline tests for the Location skill (no LLM, no MCP server needed).

Covers:
1. valid saves for the three location types write the memory correctly;
2. invalid or inconsistent classifications are rejected as tool errors;
3. a new save fully replaces the previous location;
4. loop integration: the agent routes save_location_context in-process
   (it never reaches the MCP server) and the memory summary shows up in
   the next prompt;
5. the SessionStore keeps one memory per session and evicts over the cap.

Run with: uv run tests/skills/test_location.py
"""

import asyncio
import json
import types

import melisa.agent.core as core_module
from melisa.agent.core import AClimateAgent
from melisa.agent.memory import AgentMemory
from melisa.agent.session_store import SessionStore
from melisa.agent.settings import Settings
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


def test_save_sitio() -> None:
    """A station save writes type, format, country and matches."""
    skill = LocationSkill()
    memory = AgentMemory()

    result = skill.handle_tool(
        "save_location_context",
        {
            "location_type": "sitio",
            "location_format": "location",
            "country": "AMAZONIA",
            "locations": [{"name": "CONDAGUA", "id": 4, "country": "AMAZONIA"}],
        },
        memory,
    )

    assert result.get("saved") is True
    assert memory.location_type == "sitio"
    assert memory.location_format == "location"
    assert memory.country == "AMAZONIA"
    assert memory.locations[0]["name"] == "CONDAGUA"
    print("PASS save sitio")


def test_save_coord_and_area() -> None:
    """Coord and area saves store their payloads and spatial format."""
    skill = LocationSkill()
    memory = AgentMemory()

    result = skill.handle_tool(
        "save_location_context",
        {
            "location_type": "coord",
            "location_format": "spatial",
            "coords": [1.28, -76.58],
            "country": "AMAZONIA",
        },
        memory,
    )
    assert result.get("saved") is True
    assert memory.coords == (1.28, -76.58)

    result = skill.handle_tool(
        "save_location_context",
        {
            "location_type": "area",
            "location_format": "spatial",
            "area_name": "Putumayo",
        },
        memory,
    )
    assert result.get("saved") is True
    assert memory.area_name == "Putumayo"
    # The coord payload must be gone: a save replaces the previous location.
    assert memory.coords is None
    # Country was omitted, so the result must ask for it.
    assert "country" in result.get("note", "")
    print("PASS save coord + area (replacement + country note)")


def test_invalid_saves_are_errors() -> None:
    """Bad type, mismatched format or missing payloads return is_error."""
    skill = LocationSkill()
    memory = AgentMemory()

    cases = [
        # Unknown location_type.
        {"location_type": "city", "location_format": "location"},
        # Format inconsistent with the type (coord must be spatial).
        {"location_type": "coord", "location_format": "location"},
        # coord without coords.
        {"location_type": "coord", "location_format": "spatial"},
        # sitio without matches.
        {"location_type": "sitio", "location_format": "location"},
        # area without area_name.
        {"location_type": "area", "location_format": "spatial"},
        # coords with wrong shape.
        {
            "location_type": "coord",
            "location_format": "spatial",
            "coords": [1.28],
        },
    ]

    # Loop: every invalid case must be rejected and must NOT write memory.
    for arguments in cases:
        result = skill.handle_tool("save_location_context", arguments, memory)
        assert result.get("is_error") is True, arguments

    assert memory.location_type is None
    print("PASS invalid saves rejected:", len(cases), "cases")


def test_loop_routes_local_tool() -> None:
    """The agent executes save_location_context in-process (not via MCP)."""
    agent = AClimateAgent(make_settings(), skills=[LocationSkill()])
    mcp_calls: list = []
    steps = iter(
        [
            # Model searches (MCP), then saves (local), then answers.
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
                    )
                ],
            ),
            ("final", "CONDAGUA saved and ready."),
        ]
    )

    class FakeFunction:
        def __init__(self, name, arguments):
            self.name = name
            self.arguments = arguments

    class FakeToolCall:
        count = 0

        def __init__(self, name, arguments):
            FakeToolCall.count += 1
            self.id = f"c{FakeToolCall.count}"
            self.function = FakeFunction(name, arguments)

        def model_dump(self):
            return {
                "id": self.id,
                "function": {
                    "name": self.function.name,
                    "arguments": self.function.arguments,
                },
            }

    async def fake_completion(**kwargs):
        """Serve the next scripted step as an LLM response."""
        kind, payload = next(steps)
        message = types.SimpleNamespace(content=None, tool_calls=None)

        # Branch on the step kind to shape the fake response.
        if kind == "final":
            message.content = payload
        else:
            message.tool_calls = [
                FakeToolCall(n, json.dumps(a)) for n, a in payload
            ]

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
            tools=[],
            system_prompt={"role": "system", "content": "test"},
        )
    )

    assert answer == "CONDAGUA saved and ready."
    # The search went to MCP; the save did NOT.
    assert mcp_calls == ["search_locations_by_name"]
    # The memory was written by the local tool.
    assert agent.state.location_type == "sitio"
    assert agent.state.country == "AMAZONIA"
    # And the next prompt would carry the session state.
    assert "location_type: sitio" in agent.state.to_prompt_summary()
    print("PASS loop routes local tool + memory persisted")


def test_coords_serialization_shapes() -> None:
    """Every equivalent coords serialization is accepted and normalized.

    Reproduces the observed failure: the model sent the pair as ONE
    JSON-encoded string ('[15.86812, -90.34647]') and was rejected.
    """
    skill = LocationSkill()

    shapes = [
        [15.86812, -90.34647],            # list of numbers (canonical)
        ["15.86812", "-90.34647"],        # list of numeric strings
        "[15.86812, -90.34647]",          # the observed one-string form
        "15.86812, -90.34647",            # plain comma-separated string
    ]

    # Loop: every shape must save the same normalized float pair.
    for coords in shapes:
        memory = AgentMemory()
        result = skill.handle_tool(
            "save_location_context",
            {
                "location_type": "coord",
                "location_format": "spatial",
                "coords": coords,
                "country": "GUATEMALA",
            },
            memory,
        )
        assert result.get("saved") is True, coords
        assert memory.coords == (15.86812, -90.34647), coords

    # Real garbage is still rejected, with the example call to copy.
    for bad in ("abc", [1, 2, 3], "", None, [True, False]):
        memory = AgentMemory()
        result = skill.handle_tool(
            "save_location_context",
            {
                "location_type": "coord",
                "location_format": "spatial",
                "coords": bad,
            },
            memory,
        )
        assert result.get("is_error") is True, bad
        assert "Example call" in result["error"], bad
        assert memory.coords is None, bad

    print("PASS coords serialization shapes (4 accepted, 5 rejected)")


def test_station_guard() -> None:
    """Station tools require a saved, matching location_id.

    Reproduces the observed failure: the model invented location_id
    '12345' for get_daily_climate without ever searching or saving the
    station; the server answered an empty payload instead of an error.
    """
    skill = LocationSkill()

    # 1) No station saved -> veto with the resolution steps.
    veto = skill.validate_mcp_call(
        "get_daily_climate", {"location_id": "12345"}, AgentMemory()
    )
    assert veto is not None and veto["is_error"] is True
    assert "search_locations_by_name" in veto["error"]
    # The message must NOT order a literal retry of the same call (the
    # model was observed repeating daily+raw for a full year because of
    # it), and it must be positive-imperative: observed give-up ("Lo
    # siento, no tengo informacion sobre Salama") came right after a
    # version that ended with a negation.
    assert "retry this call" not in veto["error"]
    assert "Resolve it YOURSELF now" in veto["error"]
    assert "Never give up or apologize" in veto["error"]

    # 2) Station saved, invented id -> veto listing the valid stations.
    memory = AgentMemory()
    memory.locations = [{"name": "Salama", "id": 188, "country": "GUATEMALA"}]

    veto = skill.validate_mcp_call(
        "get_daily_climate", {"location_id": "12345"}, memory
    )
    assert veto is not None and veto["is_error"] is True
    assert "do not invent ids" in veto["error"]
    assert "Salama (id=188)" in veto["error"]
    # The message must order the corrected retry with a copyable example
    # and forbid giving up (observed: "Lo siento, no tengo acceso..."
    # right after this veto, instead of repeating with id=188).
    assert "Repeat the SAME call NOW" in veto["error"]
    assert "location_id=188" in veto["error"]
    assert "Never give up or apologize" in veto["error"]

    # 3) A saved id passes, whether sent as string or integer.
    for location_id in ("188", 188):
        assert skill.validate_mcp_call(
            "get_daily_climate", {"location_id": location_id}, memory
        ) is None

    # 4) Range and indicator tools are guarded the same way...
    veto = skill.validate_mcp_call(
        "get_indicator_history", {"location_id": 999}, memory
    )
    assert veto is not None and veto["is_error"] is True

    # ...while non-station tools are never vetoed by this skill.
    assert skill.validate_mcp_call(
        "search_locations_by_name", {"name": "Salama"}, AgentMemory()
    ) is None
    assert skill.validate_mcp_call(
        "get_point_data_from_coordinates", {"lat": 1}, AgentMemory()
    ) is None
    print("PASS station guard (no save / invented id / valid id / scope)")


def test_locations_serialization_shapes() -> None:
    """'locations' sent as a JSON STRING is parsed into real dicts.

    Reproduces the observed failure: the model sent locations as one
    JSON-encoded string; list() over it stored its CHARACTERS, and the
    station guard, finding no verifiable ids, let invented location_ids
    ('Salama', '12345') reach the server unvetoed.
    """
    skill = LocationSkill()
    payload = (
        '[{"id": 188, "name": "Salama", "country_name": "GUATEMALA"}]'
    )

    memory = AgentMemory()
    result = skill.handle_tool(
        "save_location_context",
        {
            "location_type": "sitio",
            "location_format": "location",
            "country": "GUATEMALA",
            "locations": payload,
        },
        memory,
    )

    # The save succeeds and the memory holds REAL dicts, not characters.
    assert result.get("saved") is True
    assert memory.locations == [
        {"id": 188, "name": "Salama", "country_name": "GUATEMALA"}
    ]

    # The prompt summary must expose the id the data tools need: the
    # model was observed inventing "ID de Salama" on the first call of
    # a new turn because only the name reached the prompt.
    assert "Salama (id=188)" in memory.to_prompt_summary()

    # ...so the guard vetoes invented ids and allows the real one.
    veto = skill.validate_mcp_call(
        "get_daily_climate", {"location_id": "12345"}, memory
    )
    assert veto is not None and "Salama (id=188)" in veto["error"]
    assert skill.validate_mcp_call(
        "get_daily_climate", {"location_id": 188}, memory
    ) is None

    # A garbage string is rejected and the memory stays untouched.
    memory2 = AgentMemory()
    result = skill.handle_tool(
        "save_location_context",
        {
            "location_type": "sitio",
            "location_format": "location",
            "locations": "Salama y alrededores",
        },
        memory2,
    )
    assert result["is_error"] is True
    assert "search_locations_by_name" in result["error"]
    assert memory2.locations == []

    # A single match sent as a bare object is wrapped into a list.
    memory3 = AgentMemory()
    result = skill.handle_tool(
        "save_location_context",
        {
            "location_type": "sitio",
            "location_format": "location",
            "locations": {"id": 188, "name": "Salama"},
        },
        memory3,
    )
    assert result.get("saved") is True
    assert memory3.locations == [{"id": 188, "name": "Salama"}]
    print("PASS locations serialization shapes")


def test_station_guard_with_poisoned_memory() -> None:
    """Saved entries without usable ids veto instead of passing all.

    Defense in depth: if a poisoned save ever slips into the memory
    (e.g. a list of characters), the guard must behave like an empty
    memory — the observed bug let EVERY location_id through.
    """
    skill = LocationSkill()
    memory = AgentMemory()
    # Simulate the poisoned state observed in the log: characters.
    memory.locations = list('[{"id": 188}]')

    veto = skill.validate_mcp_call(
        "get_daily_climate", {"location_id": "12345"}, memory
    )

    assert veto is not None and veto["is_error"] is True
    assert "no usable ids" in veto["error"]
    assert "search_locations_by_name" in veto["error"]
    print("PASS station guard with poisoned memory")


def test_fragment_has_resolution_procedure() -> None:
    """SKILL.md carries the mandatory STEP 0 resolution procedure."""
    fragment = LocationSkill().prompt_fragment()

    # The procedure must run first on every request...
    assert "STEP 0" in fragment
    assert "ALWAYS FIRST, on EVERY request" in fragment
    # ...cover reuse, replacement and the ask-only-when-empty case...
    assert "reuse it" in fragment
    assert "replaces the old one" in fragment
    assert "ask the user for a location and STOP" in fragment
    # ...and forbid asking for a country stated in the message.
    assert "Never ask for something the user already said" in fragment
    print("PASS fragment has STEP 0 resolution procedure")


def test_session_store() -> None:
    """One memory per session id; LRU eviction beyond the cap."""
    store = SessionStore(max_sessions=2)

    memory_a = store.get("a")
    memory_a.country = "GUATEMALA"

    # Same id returns the same instance with its state intact.
    assert store.get("a") is memory_a
    assert store.get("a").country == "GUATEMALA"

    # Different ids get independent memories.
    memory_b = store.get("b")
    assert memory_b is not memory_a

    # Refresh "a" so "b" becomes the least-recently-used entry...
    store.get("a")

    # ...then adding a third session evicts "b", while "a" survives.
    store.get("c")
    assert store.get("a") is memory_a
    assert store.get("b") is not memory_b
    print("PASS session store (isolation + LRU)")


if __name__ == "__main__":
    # Each test is independent; run them all and fail loudly on error.
    test_save_sitio()
    test_save_coord_and_area()
    test_invalid_saves_are_errors()
    test_loop_routes_local_tool()
    test_coords_serialization_shapes()
    test_station_guard()
    test_locations_serialization_shapes()
    test_station_guard_with_poisoned_memory()
    test_fragment_has_resolution_procedure()
    test_session_store()
    print("\nAll location-skill tests passed.")
