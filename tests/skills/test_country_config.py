"""Offline tests for the Country Configuration skill (no server needed).

The MCP session is faked with an object exposing ``list_resources`` and
``read_resource``, so these tests validate:

1. resource discovery by name and envelope-tolerant parsing;
2. country found (case-insensitive) -> config saved into memory;
3. country not found -> error listing available countries;
4. resource missing/broken -> tool error, never an exception;
5. loop integration: the async handler is awaited by the agent loop and
   the prompt summary shows the country variables.

Run with: uv run tests/skills/test_country_config.py
"""

import asyncio
import json
import types

import melisa.agent.core as core_module
from melisa.agent.core import AClimateAgent
from melisa.agent.memory import AgentMemory
from melisa.agent.settings import Settings
from melisa.skills.country_config.skill import CountryConfigSkill

# A catalogue shaped like the real "list_countries" resource is expected
# to be: one entry per country with its climate variables and the layer
# parameters (workspace/store) used by spatial queries.
CATALOGUE = [
    {
        "id": 6,
        "name": "GUATEMALA",
        "iso2": "GT",
        "stations": 51,
        "climate_measures": [
            {
                "name": "Precipitation",
                "short_name": "prec",
                "unit": "mm",
                "location_climate": True,
                "spatial_climate": True,
                "location_climate_conf": ["daily", "monthly", "climatology"],
                "spatial_climate_conf": [
                    {
                        "temporality": "monthly",
                        "store": "climate_historical_monthly_gt_prec",
                        "workspace": "climate_historical_monthly",
                    }
                ],
            },
            {
                "name": "Evapotranspiration",
                "short_name": "et0",
                "unit": "mm",
                "location_climate": False,
                "spatial_climate": True,
                "location_climate_conf": None,
                "spatial_climate_conf": [
                    {
                        "temporality": "daily",
                        "store": "climate_historical_daily_gt_et0",
                        "workspace": "climate_historical_daily",
                    }
                ],
            },
        ],
        "indicators": [
            {
                "type": "climate",
                "name": "Dias secos consecutivos",
                "short_name": "CDD",
                "unit": "dias",
                "temporality": "annual",
                "description": "x" * 500,
                "spatial_climate": True,
            }
        ],
    },
    {
        "id": 5,
        "name": "EL SALVADOR",
        "iso2": "SV",
        "stations": 25,
        "climate_measures": [],
        "indicators": [],
    },
]


class FakeResource:
    """One resource row as returned by list_resources()."""

    def __init__(self, name: str, uri: str) -> None:
        self.name = name
        self.uri = uri


class FakeBlock:
    """One text content block of a read resource."""

    def __init__(self, text: str) -> None:
        self.text = text


class FakeSession:
    """Stands in for the MCP ClientSession resource API."""

    def __init__(self, resources: list, payload) -> None:
        self._resources = resources
        self._payload = payload
        self.read_uris: list = []

    async def list_resources(self):
        """Return the fake resource listing."""
        return types.SimpleNamespace(resources=self._resources)

    async def read_resource(self, uri):
        """Record the URI and return the fake JSON payload."""
        self.read_uris.append(uri)
        return types.SimpleNamespace(
            contents=[FakeBlock(json.dumps(self._payload))]
        )


def make_session(payload) -> FakeSession:
    """Build a fake session exposing one countries resource."""
    return FakeSession(
        resources=[
            FakeResource("analyze_climate_risk", "aclimate://prompts/risk"),
            FakeResource("list_countries", "aclimate://countries"),
        ],
        payload=payload,
    )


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


def test_load_existing_country() -> None:
    """A catalogued country is found case-insensitively and saved."""
    skill = CountryConfigSkill()
    memory = AgentMemory()

    result = asyncio.run(
        skill.handle_tool(
            "load_country_config",
            {"country": "guatemala"},
            memory,
            session=make_session(CATALOGUE),
        )
    )

    assert result.get("saved") is True
    assert result.get("country") == "GUATEMALA"
    assert result.get("stations") == 51

    # The model receives a COMPACT summary (no long descriptions, no
    # workspace/store), with the availability flags per measure...
    measures = result["climate_measures"]
    assert {m["short_name"] for m in measures} == {"prec", "et0"}
    assert measures[0]["location_temporalities"] == ["daily", "monthly", "climatology"]
    assert "spatial_climate_conf" not in measures[0]
    indicator = result["indicators"][0]
    assert indicator["short_name"] == "CDD"
    assert "description" not in indicator

    # ...while the memory keeps the FULL entry, workspace/store included,
    # for the spatial data skills of later steps.
    assert memory.country_config["id"] == 6
    conf = memory.country_config["climate_measures"][0]["spatial_climate_conf"][0]
    assert conf["workspace"] == "climate_historical_monthly"
    assert conf["store"] == "climate_historical_monthly_gt_prec"

    # Without a location in memory this IS likely the country-offer
    # question: the summary may be narrated, so no plumbing note.
    assert "note" not in result
    print("PASS load existing country (compact summary + full memory)")


def test_load_with_location_adds_plumbing_note() -> None:
    """With a location resolved, the result warns it is plumbing.

    Reproduces the observed failure: in the coordinates flow the model
    narrated this summary as the country's data offer and forgot the
    user's question.
    """
    skill = CountryConfigSkill()

    # Coord flow: the note includes the point-data continuation hint.
    memory = AgentMemory()
    memory.location_type = "coord"
    memory.location_format = "spatial"
    memory.coords = (15.86812, -90.34647)

    result = asyncio.run(
        skill.handle_tool(
            "load_country_config",
            {"country": "GUATEMALA"},
            memory,
            session=make_session(CATALOGUE),
        )
    )

    assert result.get("saved") is True
    assert "do NOT describe it" in result["note"]
    # The continuation points to the WRAPPER, never to the raw tool
    # (the old note sent the model to get_point_data_from_coordinates,
    # which it called with workspace=None and then gave up).
    assert "query_point_climate" in result["note"]
    assert "Never call get_point_data_from_coordinates" in result["note"]

    # Station flow: the note is present without the coord hint.
    memory = AgentMemory()
    memory.location_type = "sitio"
    memory.locations = [{"id": 188, "name": "Salama"}]

    result = asyncio.run(
        skill.handle_tool(
            "load_country_config",
            {"country": "GUATEMALA"},
            memory,
            session=make_session(CATALOGUE),
        )
    )

    assert "do NOT describe it" in result["note"]
    assert "query_point_climate" not in result["note"]
    print("PASS load with location adds plumbing note")


def test_envelope_shapes() -> None:
    """The catalogue may arrive wrapped in one or two envelope levels."""
    skill = CountryConfigSkill()

    # Loop: every supported envelope shape must parse to the same result.
    for payload in (
        CATALOGUE,
        {"countries": CATALOGUE},
        {"result": {"countries": CATALOGUE}},
    ):
        memory = AgentMemory()
        result = asyncio.run(
            skill.handle_tool(
                "load_country_config",
                {"country": "EL SALVADOR"},
                memory,
                session=make_session(payload),
            )
        )
        assert result.get("saved") is True, payload
        assert memory.country_config["id"] == 5

    print("PASS envelope shapes (bare list, 1 and 2 wrapper levels)")


def test_unknown_country_lists_available() -> None:
    """A country outside the catalogue returns the available names."""
    skill = CountryConfigSkill()
    memory = AgentMemory()

    result = asyncio.run(
        skill.handle_tool(
            "load_country_config",
            {"country": "HONDURAS"},
            memory,
            session=make_session(CATALOGUE),
        )
    )

    assert result.get("is_error") is True
    assert "GUATEMALA" in result["error"]
    assert "EL SALVADOR" in result["error"]
    assert memory.country_config is None
    print("PASS unknown country lists available ones")


def test_resource_failures_become_tool_errors() -> None:
    """Missing resource or broken JSON must not raise out of the skill."""
    skill = CountryConfigSkill()

    # No countries resource on the server.
    no_resource = FakeSession(
        resources=[FakeResource("other", "aclimate://other")],
        payload=CATALOGUE,
    )
    result = asyncio.run(
        skill.handle_tool(
            "load_country_config",
            {"country": "GUATEMALA"},
            AgentMemory(),
            session=no_resource,
        )
    )
    assert result.get("is_error") is True

    # Missing arguments and missing session are also tool errors.
    result = asyncio.run(
        skill.handle_tool("load_country_config", {}, AgentMemory(), session=None)
    )
    assert result.get("is_error") is True

    result = asyncio.run(
        skill.handle_tool(
            "load_country_config",
            {"country": "GUATEMALA"},
            AgentMemory(),
            session=None,
        )
    )
    assert result.get("is_error") is True
    print("PASS resource failures become tool errors")


def test_country_argument_aliases() -> None:
    """country_name / country_id aliases and numeric ids are accepted."""
    skill = CountryConfigSkill()

    cases = [
        {"country_name": "GUATEMALA"},   # alias with the name
        {"country_id": "GUATEMALA"},     # alias misused for the name
        {"country_id": 6},               # numeric catalogue id
        {"country": "6"},                # id as digit string
    ]

    # Loop: every spelling must resolve to the same catalogue entry.
    for arguments in cases:
        memory = AgentMemory()
        result = asyncio.run(
            skill.handle_tool(
                "load_country_config",
                arguments,
                memory,
                session=make_session(CATALOGUE),
            )
        )
        assert result.get("saved") is True, arguments
        assert memory.country_config["id"] == 6, arguments

    # With no usable value at all, the error shows the canonical call.
    result = asyncio.run(
        skill.handle_tool(
            "load_country_config", {}, AgentMemory(),
            session=make_session(CATALOGUE),
        )
    )
    assert result.get("is_error") is True
    assert "country='GUATEMALA'" in result["error"]
    print("PASS country argument aliases + numeric id")


def test_loop_awaits_async_handler() -> None:
    """The agent loop awaits the async handler and stores the config."""
    agent = AClimateAgent(make_settings(), skills=[CountryConfigSkill()])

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
            ("tools", [("load_country_config", {"country": "GUATEMALA"})]),
            ("final", "Configuration ready."),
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

    core_module.acompletion = fake_completion

    answer = asyncio.run(
        agent._run_agent_loop(
            session=make_session(CATALOGUE),
            tools=[],
        )
    )

    assert answer == "Configuration ready."
    assert agent.state.country_config["name"] == "GUATEMALA"

    # The prompt summary must list the measures with their formats.
    summary = agent.state.to_prompt_summary()
    assert "prec(location+spatial)" in summary
    assert "et0(spatial)" in summary
    print("PASS loop awaits async handler + summary shows variables")


if __name__ == "__main__":
    # Each test is independent; run them all and fail loudly on error.
    test_load_existing_country()
    test_load_with_location_adds_plumbing_note()
    test_envelope_shapes()
    test_unknown_country_lists_available()
    test_resource_failures_become_tool_errors()
    test_country_argument_aliases()
    test_loop_awaits_async_handler()
    print("\nAll country-config tests passed.")
