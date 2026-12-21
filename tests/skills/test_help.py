"""Offline tests for the Help & Scope skill (no server needed).

The MCP session is faked for the dynamic 'paises' topic, so these tests
validate:

1. tool declaration and ownership;
2. every static topic returns its curated Spanish guide plus the relay
   note (the model must deliver, not improvise);
3. unknown/missing/accented topics fall back gracefully;
4. 'paises' reads the live catalogue and lists the real countries;
5. 'paises' failures (broken or empty resource) become tool errors,
   never exceptions;
6. the skill is registered and its SKILL.md reaches the system prompt.

Run with: uv run tests/skills/test_help.py
"""

import asyncio
import json
import types

from melisa.agent.memory import AgentMemory
from melisa.agent.prompt_builder import build_system_prompt
from melisa.skills import get_active_skills
from melisa.skills.help.skill import HELP_TEXTS, RELAY_NOTE, HelpSkill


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

    def __init__(self, payload) -> None:
        self._payload = payload

    async def list_resources(self):
        """Return a listing holding the countries resource."""
        return types.SimpleNamespace(
            resources=[FakeResource("list_countries", "aclimate://countries")]
        )

    async def read_resource(self, uri):
        """Return the fake JSON payload."""
        return types.SimpleNamespace(
            contents=[FakeBlock(json.dumps(self._payload))]
        )


class BrokenSession:
    """A session whose resource API always fails."""

    async def list_resources(self):
        """Simulate a transport failure while listing resources."""
        raise RuntimeError("boom")


def run_tool(skill: HelpSkill, arguments: dict, session=None) -> dict:
    """Execute get_agent_help synchronously for test readability."""
    return asyncio.run(
        skill.handle_tool("get_agent_help", arguments, AgentMemory(), session)
    )


def test_tool_declaration() -> None:
    """The skill declares exactly get_agent_help with the topic enum."""
    skill = HelpSkill()
    tools = skill.local_tools()

    assert len(tools) == 1
    function = tools[0]["function"]
    assert function["name"] == "get_agent_help"
    assert function["parameters"]["required"] == ["topic"]
    assert "paises" in function["parameters"]["properties"]["topic"]["enum"]
    assert skill.owns_tool("get_agent_help")
    assert not skill.owns_tool("resolve_station")
    print("PASS tool declaration")


def test_static_topics_return_curated_guides() -> None:
    """Each static topic returns its curated text plus the relay note."""
    skill = HelpSkill()

    # Loop: every curated topic must come back verbatim with the note.
    for topic, text in HELP_TEXTS.items():
        result = run_tool(skill, {"topic": topic})

        assert result.get("is_error") is not True
        assert result["topic"] == topic
        assert result["help"] == text
        assert result["note"] == RELAY_NOTE

    # The general guide must show the three example questions the
    # SKILL.md promises (station, coordinates, area).
    general = HELP_TEXTS["general"]
    assert "Salama" in general
    assert "15.86812" in general
    assert "Putumayo" in general
    print("PASS static topics")


def test_unknown_topic_falls_back_to_general() -> None:
    """Bad topics orient the user anyway instead of erroring the turn."""
    skill = HelpSkill()

    # Loop: each malformed topic value must fall back to 'general'.
    for bad in ("", None, "banana", "AYUDA"):
        result = run_tool(skill, {"topic": bad})

        assert result.get("is_error") is not True
        assert result["topic"] == "general"

    # Accented spelling of the dynamic topic still routes to it (and
    # errors because there is no session, not because of the accent).
    result = run_tool(skill, {"topic": "Países"}, session=BrokenSession())
    assert result.get("is_error") is True
    print("PASS unknown-topic fallback")


def test_countries_topic_lists_live_catalogue() -> None:
    """'paises' reads the resource and lists the real country names."""
    skill = HelpSkill()
    payload = [
        {"id": 6, "name": "GUATEMALA"},
        {"id": 5, "name": "EL SALVADOR"},
        "garbage-row",
        {"id": 9, "country_name": "NICARAGUA"},
    ]

    result = run_tool(skill, {"topic": "paises"}, session=FakeSession(payload))

    assert result.get("is_error") is not True
    assert result["topic"] == "paises"
    assert "GUATEMALA" in result["help"]
    assert "EL SALVADOR" in result["help"]
    assert "NICARAGUA" in result["help"]
    assert result["note"] == RELAY_NOTE
    print("PASS live countries")


def test_countries_failures_become_tool_errors() -> None:
    """Broken or empty catalogues produce errors, never exceptions."""
    skill = HelpSkill()

    broken = run_tool(skill, {"topic": "paises"}, session=BrokenSession())
    assert broken.get("is_error") is True
    assert "do not invent" in broken["error"]

    empty = run_tool(skill, {"topic": "paises"}, session=FakeSession([]))
    assert empty.get("is_error") is True
    print("PASS countries failures")


def test_unknown_tool_is_rejected() -> None:
    """A mis-routed tool name returns a wiring error result."""
    skill = HelpSkill()
    result = asyncio.run(
        skill.handle_tool("something_else", {}, AgentMemory(), None)
    )

    assert result.get("is_error") is True
    print("PASS unknown tool")


def test_registered_and_in_prompt() -> None:
    """The skill is active and its SKILL.md lands in the system prompt."""
    skills = get_active_skills()
    assert any(s.name == "help" for s in skills)

    prompt = build_system_prompt(
        [{"function": {"name": "demo_tool", "description": "demo"}}],
        skills,
        AgentMemory(),
    )
    assert "SKILL: Help & Scope" in prompt["content"]
    assert "get_agent_help" in prompt["content"]
    print("PASS registration and prompt")


if __name__ == "__main__":
    # Each test is independent; run them all and fail loudly on error.
    test_tool_declaration()
    test_static_topics_return_curated_guides()
    test_unknown_topic_falls_back_to_general()
    test_countries_topic_lists_live_catalogue()
    test_countries_failures_become_tool_errors()
    test_unknown_tool_is_rejected()
    test_registered_and_in_prompt()
    print("\nAll help-skill tests passed.")
