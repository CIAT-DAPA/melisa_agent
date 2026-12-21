"""Offline tests for the agent loop (no LLM, no MCP server needed).

The LLM (``acompletion``) and the MCP execution (``execute_tool``) are
replaced with fakes, so these tests validate the loop's guarantees:

1. happy path: sequential tool calls end in a final answer;
2. repetition guard: identical calls (even with reordered arguments)
   hit the cache and the turn is aborted after two stalled iterations;
3. plain-text rescue: tool calls emitted as JSON text still execute;
4. malformed arguments: returned to the model as a tool error, the turn
   survives and the model can correct itself;
5. prompt assembly: memory summary and skill fragments are included.

Run with: uv run tests/test_agent_loop.py
"""

import asyncio
import json
import types

import melisa.agent.core as core_module
from melisa.agent.core import AClimateAgent
from melisa.agent.memory import AgentMemory
from melisa.agent.prompt_builder import build_system_prompt
from melisa.agent.settings import Settings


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


class FakeFunction:
    """Stands in for a native tool call's .function attribute."""

    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class FakeToolCall:
    """Stands in for a native (structured) tool call object."""

    _counter = 0

    def __init__(self, name: str, arguments: str) -> None:
        FakeToolCall._counter += 1
        self.id = f"call_{FakeToolCall._counter}"
        self.function = FakeFunction(name, arguments)

    def model_dump(self) -> dict:
        """Serialize like litellm's tool-call objects do."""
        return {
            "id": self.id,
            "function": {
                "name": self.function.name,
                "arguments": self.function.arguments,
            },
        }


class FakeMessage:
    """Stands in for one LLM response message."""

    def __init__(self, content, tool_calls) -> None:
        self.content = content
        self.tool_calls = tool_calls


def make_response(message: FakeMessage):
    """Wrap a FakeMessage the way litellm's response object does."""
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=message)]
    )


async def run_script(
    script: list,
    tool_result: dict = None,
    skills: list = None,
    prompts: list = None,
) -> tuple:
    """Drive one agent turn against a scripted sequence of LLM replies.

    Args:
        script: Steps consumed one per loop iteration. Each step is one of
            ("tools", [(name, args_dict), ...])  -> structured tool calls
            ("badjson", name, raw_args_string)   -> structured call, broken args
            ("text", content)                    -> plain text content
            ("final", content)                   -> final answer, no calls
        tool_result: Optional canned result every fake MCP call returns
            (defaults to a simple text success result).
        skills: Optional active skills (e.g. one with a veto hook).
        prompts: Optional output list; when given, the SYSTEM prompt
            content of every LLM call is appended to it.

    Returns:
        (answer, executed, agent): the turn's final text, the list of
        (tool, args) actually executed against the fake MCP, and the agent.
    """
    agent = AClimateAgent(make_settings(), skills=skills or [])
    executed: list = []
    steps = iter(script)

    async def fake_completion(**kwargs):
        """Return the next scripted LLM reply (final answer when exhausted)."""
        # Record the system prompt actually sent on this iteration.
        if prompts is not None:
            prompts.append(kwargs["messages"][0]["content"])

        try:
            step = next(steps)
        except StopIteration:
            step = ("final", "script exhausted")

        kind = step[0]

        # Each branch below builds the response shape for that step kind.
        if kind == "final":
            return make_response(FakeMessage(step[1], None))
        if kind == "text":
            return make_response(FakeMessage(step[1], None))
        if kind == "badjson":
            return make_response(
                FakeMessage(None, [FakeToolCall(step[1], step[2])])
            )
        # kind == "tools": structured calls with well-formed JSON args.
        calls = [FakeToolCall(n, json.dumps(a)) for n, a in step[1]]
        return make_response(FakeMessage(None, calls))

    async def fake_execute_tool(session, tool_name, tool_arguments):
        """Record the call and return a canned success result."""
        executed.append((tool_name, tool_arguments))

        # A configured canned result is copied so the loop may pop keys.
        if tool_result is not None:
            return dict(tool_result)

        return {"content": [f"data from {tool_name}"], "is_error": False}

    # Patch the names the agent core actually uses.
    core_module.acompletion = fake_completion
    core_module.execute_tool = fake_execute_tool

    # The rescue parser only accepts names of REAL tools, so the loop
    # receives the definitions of every tool used by the test scripts.
    tool_defs = [
        {
            "function": {
                "name": "search_locations_by_name",
                "description": "test tool",
                "parameters": {
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            }
        },
        {"function": {"name": "get_available_climate_daily_date_ranges", "description": "test tool"}},
        {"function": {"name": "get_daily_climate", "description": "test tool"}},
    ]

    answer = await agent._run_agent_loop(
        session=None,
        tools=tool_defs,
    )

    return answer, executed, agent


def test_happy_path() -> None:
    """Sequential tool calls end in the scripted final answer."""
    answer, executed, _ = asyncio.run(
        run_script(
            [
                ("tools", [("search_locations_by_name", {"name": "CONDAGUA"})]),
                ("tools", [("get_available_climate_daily_date_ranges", {"location_id": 4})]),
                ("tools", [("get_daily_climate", {"location_id": 4, "start_date": "2020-01-01", "end_date": "2020-12-31"})]),
                ("final", "Total rainfall 2020: 3200 mm."),
            ]
        )
    )

    assert answer == "Total rainfall 2020: 3200 mm."
    assert [name for name, _ in executed] == [
        "search_locations_by_name",
        "get_available_climate_daily_date_ranges",
        "get_daily_climate",
    ]
    print("PASS happy path")


def test_repetition_guard_and_stall() -> None:
    """Identical calls (even reordered args) execute once, then abort."""
    answer, executed, _ = asyncio.run(
        run_script(
            [
                ("tools", [("get_daily_climate", {"location_id": 4, "start_date": "2020-01-01"})]),
                ("tools", [("get_daily_climate", {"start_date": "2020-01-01", "location_id": 4})]),
                ("tools", [("get_daily_climate", {"location_id": 4, "start_date": "2020-01-01"})]),
                ("final", "should never be reached"),
            ]
        )
    )

    # Only the first call reaches the (fake) server...
    assert len(executed) == 1
    # ...and two stalled iterations abort the turn with the notice.
    assert "No fue posible avanzar" in answer
    print("PASS repetition guard + stall")


def test_plain_text_rescue() -> None:
    """A tool call emitted as JSON text is rescued and executed."""
    answer, executed, _ = asyncio.run(
        run_script(
            [
                ("text", '{"type": "function", "name": "search_locations_by_name", "parameters": {"name": "CONDAGUA"}}'),
                ("final", "CONDAGUA is available."),
            ]
        )
    )

    assert executed == [("search_locations_by_name", {"name": "CONDAGUA"})]
    assert answer == "CONDAGUA is available."
    print("PASS plain-text rescue")


def test_prose_is_not_rescued() -> None:
    """Normal prose (and bare JSON data) must pass through as the answer."""
    answer, executed, _ = asyncio.run(
        run_script([("text", "Hola, soy Melisa. Sobre que estacion necesitas datos?")])
    )

    assert executed == []
    assert answer.startswith("Hola, soy Melisa")
    print("PASS prose passthrough")


def test_fenced_json_in_prose_is_rescued() -> None:
    """A tool call fenced in ```json inside prose is rescued and run.

    This reproduces the llama failure mode where the model narrates the
    plan and pastes the call (even twice) instead of invoking it.
    """
    narrated = (
        "Para responder, primero debemos identificar la ubicacion.\n\n"
        "```json\n"
        '{"name": "search_locations_by_name", "parameters": {"name": "CONDAGUA"}}\n'
        "```\n\n"
        "Luego procederiamos con los rangos. Comenzamos con la busqueda:\n\n"
        "```json\n"
        '{"name": "search_locations_by_name", "parameters": {"name": "CONDAGUA"}}\n'
        "```\n"
    )

    answer, executed, _ = asyncio.run(
        run_script(
            [
                ("text", narrated),
                ("final", "CONDAGUA encontrada."),
            ]
        )
    )

    # The duplicated block must collapse into ONE executed call.
    assert executed == [("search_locations_by_name", {"name": "CONDAGUA"})]
    assert answer == "CONDAGUA encontrada."
    print("PASS fenced JSON in prose rescued (deduplicated)")


def test_unknown_tool_in_text_is_not_rescued() -> None:
    """JSON quoting a NON-existent tool must stay a normal answer."""
    quoted = (
        "Una llamada tendria esta forma: "
        '{"name": "made_up_tool", "parameters": {"x": 1}} '
        "pero ese no es el punto de tu pregunta."
    )

    answer, executed, _ = asyncio.run(run_script([("text", quoted)]))

    assert executed == []
    assert "made_up_tool" in answer
    print("PASS unknown tool name not rescued")


def test_oversized_tool_result_is_truncated() -> None:
    """A huge tool result is capped before entering the conversation.

    This reproduces the Putumayo failure: a station search returning a
    massive JSON must not be stored whole, or it would push the system
    prompt out of the model's context window.
    """

    async def scenario() -> AClimateAgent:
        """Run one turn whose only tool returns an oversized payload."""
        agent = AClimateAgent(make_settings(), skills=[])
        steps = iter(
            [
                ("tools", [("search_locations_by_name", {"name": "Putumayo"})]),
                ("final", "Hay varias estaciones en Putumayo."),
            ]
        )

        async def fake_completion(**kwargs):
            kind, payload = next(steps)
            if kind == "final":
                return make_response(FakeMessage(payload, None))
            calls = [FakeToolCall(n, json.dumps(a)) for n, a in payload]
            return make_response(FakeMessage(None, calls))

        async def fake_execute_tool(session, tool_name, tool_arguments):
            # 200 fake station records -> far above the 6000-char cap.
            stations = [
                {"name": f"station_{i}", "id": i, "admin1_name": "Putumayo"}
                for i in range(200)
            ]
            return {"content": [json.dumps(stations)], "is_error": False}

        core_module.acompletion = fake_completion
        core_module.execute_tool = fake_execute_tool

        await agent._run_agent_loop(
            session=None,
            tools=[{"function": {"name": "search_locations_by_name", "description": "t"}}],
        )
        return agent

    agent = asyncio.run(scenario())

    tool_messages = [m for m in agent.memory if m.get("role") == "tool"]
    assert len(tool_messages) == 1

    stored = tool_messages[0]["content"]
    # The stored content must respect the cap (plus the short marker)...
    assert len(stored) < 6000 + 300
    # ...and carry the refine-your-query marker for the model.
    assert "[TRUNCATED" in stored
    print("PASS oversized tool result truncated")


def test_small_tool_result_is_kept_whole() -> None:
    """Results under the cap are stored exactly as serialized."""
    answer, executed, agent = asyncio.run(
        run_script(
            [
                ("tools", [("search_locations_by_name", {"name": "CONDAGUA"})]),
                ("final", "ok"),
            ]
        )
    )

    tool_messages = [m for m in agent.memory if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    # No truncation marker on a small result.
    assert "[TRUNCATED" not in tool_messages[0]["content"]
    print("PASS small tool result kept whole")


def test_schema_argument_normalization() -> None:
    """A renamed argument is fixed from the tool's schema (1+1 rule).

    Reproduces the observed failure: the model called
    search_locations_by_name with 'location_name' instead of 'name'.
    """
    normalize = AClimateAgent._normalize_tool_arguments

    schema = {
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }

    # The observed rename is corrected...
    fixed = normalize("search_locations_by_name", {"location_name": "Salama"}, schema)
    assert fixed == {"name": "Salama"}

    # ...a canonical call is untouched...
    assert normalize("t", {"name": "Salama"}, schema) == {"name": "Salama"}

    # ...ambiguous cases are untouched (two unknowns, or nothing missing)...
    two_unknown = {"location_name": "a", "place": "b"}
    assert normalize("t", dict(two_unknown), schema) == two_unknown
    extra_key = {"name": "a", "verbose": True}
    assert normalize("t", dict(extra_key), schema) == extra_key

    # ...and a missing/empty schema is a no-op.
    assert normalize("t", {"x": 1}, None) == {"x": 1}
    assert normalize("t", {"x": 1}, {}) == {"x": 1}
    print("PASS schema argument normalization")


def test_loop_applies_normalization_before_server() -> None:
    """The loop sends the FIXED arguments to the (fake) MCP server."""
    answer, executed, _ = asyncio.run(
        run_script(
            [
                ("tools", [("search_locations_by_name", {"location_name": "Salama"})]),
                ("final", "found"),
            ],
        )
    )

    # run_script's tool defs for this tool carry the real schema, so the
    # call must arrive at the server already renamed.
    assert executed == [("search_locations_by_name", {"name": "Salama"})]
    print("PASS loop applies normalization before the server")


def test_malformed_arguments_survive() -> None:
    """Broken JSON args become a tool error; the turn continues."""
    answer, executed, agent = asyncio.run(
        run_script(
            [
                ("badjson", "search_locations_by_name", '{"name": "CONDAGUA'),
                ("tools", [("search_locations_by_name", {"name": "CONDAGUA"})]),
                ("final", "Recovered fine."),
            ]
        )
    )

    assert answer == "Recovered fine."
    assert executed == [("search_locations_by_name", {"name": "CONDAGUA"})]

    # The error must have been fed back to the model as a tool result.
    tool_messages = [m for m in agent.memory if m.get("role") == "tool"]
    assert any("invalid arguments" in m["content"] for m in tool_messages)
    print("PASS malformed arguments")


def test_tool_images_are_collected() -> None:
    """Image paths move to agent.last_images, never to the model.

    The map tool's result carries 'images' (file paths): the loop must
    pop them for the UI and tell the model the image is attached.
    """
    answer, executed, agent = asyncio.run(
        run_script(
            [
                ("tools", [("get_polygon_climate_map", {"layer": "colombia_adm1"})]),
                ("final", "Aqui tienes el mapa de precipitacion."),
            ],
            tool_result={
                "is_error": False,
                "images": ["/tmp/melisa_images/map_abc.png"],
                "structured_content": {"result": "map rendered"},
            },
        )
    )

    assert answer == "Aqui tienes el mapa de precipitacion."
    # The paths are available for app.py to attach...
    assert agent.last_images == ["/tmp/melisa_images/map_abc.png"]

    # ...while the model-facing tool message carries only the note.
    tool_messages = [m for m in agent.memory if m.get("role") == "tool"]
    assert "attached_images" in tool_messages[0]["content"]
    assert "map_abc.png" not in tool_messages[0]["content"]
    print("PASS tool images are collected for the UI")


class VetoUnlessOkSkill:
    """Test skill: vetoes every MCP call whose args lack ok=True."""

    name = "veto_unless_ok"

    def local_tools(self) -> list:
        return []

    def owns_tool(self, tool_name: str) -> bool:
        return False

    def prompt_fragment(self) -> str:
        return "## SKILL: test"

    def validate_mcp_call(self, tool_name, arguments, memory):
        """Reject any call not carrying ok=True (corrective message)."""
        if arguments.get("ok") is True:
            return None

        return {"error": "Rejected: send ok=true.", "is_error": True}

    def annotate_mcp_result(self, tool_name, result, memory):
        """No annotations from this test skill."""
        return None


class AnnotatingSkill(VetoUnlessOkSkill):
    """Test skill that appends a note to one tool's results."""

    name = "annotating"

    def validate_mcp_call(self, tool_name, arguments, memory):
        return None

    def annotate_mcp_result(self, tool_name, result, memory):
        """Annotate only the ranges tool, like the data skills do."""
        if tool_name != "get_available_climate_daily_date_ranges":
            return None

        result["note"] = "These are only the ranges; query the data NOW."
        return result


class SetCountrySkill(VetoUnlessOkSkill):
    """Test skill: a local tool that mutates the session state."""

    name = "set_country"

    def local_tools(self) -> list:
        return [
            {
                "type": "function",
                "function": {
                    "name": "set_country",
                    "description": "t",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    def owns_tool(self, tool_name: str) -> bool:
        return tool_name == "set_country"

    def handle_tool(self, tool_name, arguments, memory, session=None):
        """Write one memory field, like save_location_context does."""
        memory.country = "GUATEMALA"
        return {"saved": True}

    def validate_mcp_call(self, tool_name, arguments, memory):
        return None


def test_system_prompt_is_rebuilt_each_iteration() -> None:
    """Mid-turn state changes reach the next iteration's SESSION MEMORY.

    Reproduces the observed failure: the model saved the location in
    iteration 2, but iterations 3+ still read the turn-start prompt
    with an EMPTY memory, contradicting the tools' notes ("the
    location is already in SESSION MEMORY") — it ended up asking the
    user what the original question was.
    """
    prompts: list = []

    asyncio.run(
        run_script(
            [
                ("tools", [("set_country", {})]),
                ("final", "ok"),
            ],
            skills=[SetCountrySkill()],
            prompts=prompts,
        )
    )

    # Iteration 1 ran before the save: no state in the prompt...
    assert "country: GUATEMALA" not in prompts[0]
    # ...iteration 2 must already see the saved state.
    assert "country: GUATEMALA" in prompts[1]
    print("PASS system prompt is rebuilt each iteration")


def test_mcp_results_are_annotated_by_skills() -> None:
    """A skill's annotation reaches the serialized tool message."""
    answer, executed, agent = asyncio.run(
        run_script(
            [
                ("tools", [("get_available_climate_daily_date_ranges", {"location_id": 188})]),
                ("final", "ok"),
            ],
            skills=[AnnotatingSkill()],
        )
    )

    assert answer == "ok"
    tool_messages = [m for m in agent.memory if m.get("role") == "tool"]
    assert "query the data NOW" in tool_messages[0]["content"]
    print("PASS MCP results are annotated by skills")


def test_converging_vetoed_calls_do_not_stall() -> None:
    """Distinct vetoed calls are course corrections, not a stall.

    Reproduces the observed failure: two successive vetoes (each fixing
    one invented argument) aborted the turn one step before the model
    sent the fully corrected call.
    """
    answer, executed, _ = asyncio.run(
        run_script(
            [
                ("tools", [("get_polygon_climate_stats", {"layer": "bad1"})]),
                ("tools", [("get_polygon_climate_stats", {"layer": "bad2"})]),
                ("tools", [("get_polygon_climate_stats", {"layer": "bad3"})]),
                ("tools", [("get_polygon_climate_stats", {"ok": True})]),
                ("final", "Llovieron 2856 mm en 2023."),
            ],
            skills=[VetoUnlessOkSkill()],
        )
    )

    # The corrected call reached the server and the user got the answer.
    assert answer == "Llovieron 2856 mm en 2023."
    assert executed == [("get_polygon_climate_stats", {"ok": True})]
    print("PASS converging vetoed calls do not stall")


def test_identical_vetoed_calls_still_stall() -> None:
    """Repeating the SAME vetoed call is a real cycle and aborts."""
    answer, executed, _ = asyncio.run(
        run_script(
            [
                ("tools", [("get_polygon_climate_stats", {"layer": "bad"})]),
                ("tools", [("get_polygon_climate_stats", {"layer": "bad"})]),
                ("tools", [("get_polygon_climate_stats", {"layer": "bad"})]),
                ("final", "never reached"),
            ],
            skills=[VetoUnlessOkSkill()],
        )
    )

    assert "No fue posible avanzar" in answer
    assert executed == []
    print("PASS identical vetoed calls still stall")


CANNED_REFUSAL = (
    "Your function definitions do not fully cover the aspects of this "
    "task. Please enhance them."
)


def test_canned_refusal_is_retried() -> None:
    """A canned tool-use refusal triggers ONE corrective retry.

    Reproduces the observed failure: with the area and config already
    in memory, llama3.3 answered the canned 'function definitions do
    not fully cover...' instead of calling the tools.
    """
    answer, executed, agent = asyncio.run(
        run_script(
            [
                ("text", CANNED_REFUSAL),
                ("tools", [("get_daily_climate", {"location_id": 4})]),
                ("final", "Total: 3200 mm en 2023."),
            ]
        )
    )

    # The user receives the real answer, never the canned text.
    assert answer == "Total: 3200 mm en 2023."
    assert len(executed) == 1

    # The corrective note was injected inside the turn's memory.
    user_messages = [
        m["content"] for m in agent.memory if m.get("role") == "user"
    ]
    assert any("That was not an answer" in m for m in user_messages)
    print("PASS canned refusal is retried")


def test_repeated_canned_refusal_gets_honest_fallback() -> None:
    """Two canned refusals end the turn with the Spanish fallback."""
    answer, executed, agent = asyncio.run(
        run_script(
            [
                ("text", CANNED_REFUSAL),
                ("text", CANNED_REFUSAL),
                ("final", "never reached"),
            ]
        )
    )

    # The canned English text never reaches the user.
    assert "function definitions" not in answer
    assert "Lo siento" in answer
    assert executed == []
    print("PASS repeated canned refusal gets honest fallback")


def test_english_giveup_is_retried() -> None:
    """The bare English give-up (mistral-small3.2) triggers the retry.

    Reproduces the observed failure: asked a plain answerable question,
    the model called no tool and answered 'It was not possible to
    generate a response for the query.'.
    """
    answer, executed, agent = asyncio.run(
        run_script(
            [
                (
                    "text",
                    "It was not possible to generate a response for "
                    "the query.",
                ),
                ("tools", [("get_daily_climate", {"location_id": 4})]),
                ("final", "El dia mas lluvioso fue el 29 de julio."),
            ]
        )
    )

    # The user receives the real answer, never the canned give-up.
    assert answer == "El dia mas lluvioso fue el 29 de julio."
    assert len(executed) == 1

    # The corrective note was injected inside the turn's memory.
    user_messages = [
        m["content"] for m in agent.memory if m.get("role") == "user"
    ]
    assert any("That was not an answer" in m for m in user_messages)
    print("PASS english give-up is retried")


PLUMBING_ECHO = (
    'La ubicación ha sido guardada correctamente como "sitio" con el '
    "nombre Salama. ¿Cuál es su consulta sobre Salama?"
)


def test_plumbing_echo_is_retried() -> None:
    """Narrating the save to the user is retried like a refusal.

    Reproduces the observed failure: after save_location_context the
    model echoed the internal note to the user and bounced the
    question back instead of querying the data.
    """
    answer, executed, agent = asyncio.run(
        run_script(
            [
                ("text", PLUMBING_ECHO),
                ("tools", [("get_monthly_climate", {"location_id": 188})]),
                ("final", "La temperatura promedio fue 25.3°C."),
            ]
        )
    )

    # The user receives the real answer, never the bookkeeping echo.
    assert answer == "La temperatura promedio fue 25.3°C."
    assert len(executed) == 1

    # The plumbing-specific corrective note was injected.
    user_messages = [
        m["content"] for m in agent.memory if m.get("role") == "user"
    ]
    assert any("internal bookkeeping" in m for m in user_messages)
    print("PASS plumbing echo is retried")


def test_workspace_leak_is_retried() -> None:
    """A final answer leaking raster plumbing words is retried.

    Reproduces the observed failure: "no puedo proporcionar los datos
    ... debido a que no tengo la información necesaria sobre el
    workspace y el store para ese país".
    """
    leak = (
        "Lo siento, no tengo la información necesaria sobre el "
        "workspace y el store para ese país."
    )

    answer, executed, agent = asyncio.run(
        run_script(
            [
                ("text", leak),
                ("tools", [("get_monthly_climate", {"location_id": 188})]),
                ("final", "Llovieron 1038 mm en 2023."),
            ]
        )
    )

    assert answer == "Llovieron 1038 mm en 2023."
    assert "workspace" not in answer
    print("PASS workspace leak is retried")


def test_country_offer_case_is_scoped() -> None:
    """The country-offer special case excludes messages with a location."""
    from melisa.agent.prompt_builder import BASE_PROMPT_TEMPLATE

    assert "ONLY applies when the message carries NO site" in (
        BASE_PROMPT_TEMPLATE
    )
    assert "country-offering one" in BASE_PROMPT_TEMPLATE
    print("PASS country-offer case is scoped")


def test_loop_exit_reasons_are_logged() -> None:
    """Every way a turn ends leaves an explicit trace in the log.

    Reproduces the observed blind spot: the model gave up with an
    apology ("Lo siento, no tengo informacion sobre Salama") and the log
    showed nothing between the iteration start and the next turn.
    """
    import logging

    class ListHandler(logging.Handler):
        """Collects formatted log messages into a list."""

        def __init__(self) -> None:
            super().__init__()
            self.lines: list = []

        def emit(self, record: logging.LogRecord) -> None:
            self.lines.append(record.getMessage())

    handler = ListHandler()
    core_logger = logging.getLogger("melisa.agent.core")
    core_logger.addHandler(handler)
    old_level = core_logger.level
    core_logger.setLevel(logging.DEBUG)

    try:
        # 1) Normal exit: the final answer text must be in the log.
        asyncio.run(
            run_script(
                [
                    ("tools", [("search_locations_by_name", {"name": "Salama"})]),
                    ("final", "Lo siento, no tengo informacion sobre Salama."),
                ]
            )
        )

        joined = "\n".join(handler.lines)
        assert "Turn ended at iteration 2 with a final answer" in joined
        assert "Lo siento, no tengo informacion sobre Salama." in joined
        # The LLM latency must be measured per iteration.
        assert "LLM call for iteration 1 took" in joined

        # 2) Stall exit: the abort reason must be in the log too.
        handler.lines.clear()
        asyncio.run(
            run_script(
                [
                    ("tools", [("get_daily_climate", {"location_id": 4})]),
                    ("tools", [("get_daily_climate", {"location_id": 4})]),
                    ("tools", [("get_daily_climate", {"location_id": 4})]),
                    ("final", "never reached"),
                ]
            )
        )

        joined = "\n".join(handler.lines)
        assert "stalled (no new tool calls" in joined

    finally:
        core_logger.removeHandler(handler)
        core_logger.setLevel(old_level)

    print("PASS loop exit reasons are logged")


def test_prompt_builder_includes_memory_and_skills() -> None:
    """Memory summary and skill fragments land in the system prompt."""

    class DummySkill:
        """Minimal stand-in for a Skill with a fixed fragment."""

        def prompt_fragment(self) -> str:
            return "## SKILL: dummy\nAlways say hello."

    memory = AgentMemory()
    memory.location_type = "sitio"
    memory.country = "GUATEMALA"

    tools = [{"function": {"name": "demo_tool", "description": "demo"}}]
    prompt = build_system_prompt(tools, [DummySkill()], memory)

    assert prompt["role"] == "system"
    assert "demo_tool" in prompt["content"]
    # The summary BLOCK header (the base prompt text also mentions the
    # words "SESSION MEMORY", so the check targets the block header).
    assert "## SESSION MEMORY (already identified)" in prompt["content"]
    assert "location_type: sitio" in prompt["content"]
    assert "SKILL: dummy" in prompt["content"]

    # An empty memory must contribute no summary block.
    empty_prompt = build_system_prompt(tools, [], AgentMemory())
    assert "## SESSION MEMORY (already identified)" not in empty_prompt["content"]
    print("PASS prompt builder")


def test_disable_thinking_flag_controls_llm_kwargs() -> None:
    """``think=False`` is sent only when ``disable_thinking`` is enabled.

    Reasoning models served by Ollama (qwen3, deepseek-r1, ...) accept a
    ``think`` parameter that turns off their internal reasoning phase.
    The loop must attach it when the setting is on, and must NOT send it
    otherwise (models without a thinking mode could reject it).
    """
    # Local import: ``replace`` is only needed by this test (it clones
    # the frozen Settings dataclass with one field changed).
    from dataclasses import replace

    # The loop below runs once per flag value being verified.
    for flag in (False, True):
        agent = AClimateAgent(
            replace(make_settings(), disable_thinking=flag), skills=[]
        )
        captured: dict = {}

        async def fake_completion(**kwargs):
            """Capture the LLM-call kwargs and answer immediately."""
            captured.update(kwargs)
            return make_response(FakeMessage("done", None))

        core_module.acompletion = fake_completion

        asyncio.run(agent._run_agent_loop(session=None, tools=[]))

        # Conditional: each branch checks the contract for one flag value.
        if flag:
            assert captured.get("think") is False
        else:
            assert "think" not in captured

    print("PASS disable-thinking flag")


if __name__ == "__main__":
    # Each test is independent; run them all and fail loudly on error.
    test_happy_path()
    test_repetition_guard_and_stall()
    test_plain_text_rescue()
    test_prose_is_not_rescued()
    test_fenced_json_in_prose_is_rescued()
    test_unknown_tool_in_text_is_not_rescued()
    test_oversized_tool_result_is_truncated()
    test_small_tool_result_is_kept_whole()
    test_schema_argument_normalization()
    test_loop_applies_normalization_before_server()
    test_malformed_arguments_survive()
    test_tool_images_are_collected()
    test_converging_vetoed_calls_do_not_stall()
    test_identical_vetoed_calls_still_stall()
    test_system_prompt_is_rebuilt_each_iteration()
    test_mcp_results_are_annotated_by_skills()
    test_canned_refusal_is_retried()
    test_repeated_canned_refusal_gets_honest_fallback()
    test_english_giveup_is_retried()
    test_plumbing_echo_is_retried()
    test_workspace_leak_is_retried()
    test_country_offer_case_is_scoped()
    test_loop_exit_reasons_are_logged()
    test_disable_thinking_flag_controls_llm_kwargs()
    test_prompt_builder_includes_memory_and_skills()
    print("\nAll agent-loop tests passed.")
