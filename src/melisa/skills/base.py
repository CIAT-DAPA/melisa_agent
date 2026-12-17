"""Base class for agent skills (SKILL.md pattern).

A skill is a folder ``src/melisa/skills/<skill_name>/`` with:

- ``SKILL.md``: model-facing instructions in English, appended to the
  system prompt by the prompt builder. This is the ONLY place where the
  skill's behaviour is described to the model.
- ``skill.py``: a ``Skill`` subclass declaring the memory contract
  (which ``AgentMemory`` fields it reads/writes) and optional LOCAL tools
  the agent loop executes in-process (as opposed to MCP tools, which run
  on the server).
- ``__init__.py``: exposes the subclass.

Skills become active by being added to ``melisa.skills.ACTIVE_SKILLS``.
"""

from importlib import resources

from melisa.agent.memory import AgentMemory


class Skill:
    """Base class every skill inherits from.

    Class attributes to override in subclasses:
        name: Unique skill identifier (snake_case).
        package: Import path of the skill package, e.g.
            ``"melisa.skills.location"``. Used to locate SKILL.md.
        reads: ``AgentMemory`` field names the skill consumes.
        writes: ``AgentMemory`` field names the skill produces.

    ``reads``/``writes`` are documentation AND a cheap integration check:
    the prompt builder can verify that every field a skill reads is
    written by some previously registered skill.
    """

    name: str = ""
    package: str = ""
    reads: tuple = ()
    writes: tuple = ()

    def prompt_fragment(self) -> str:
        """Return this skill's SKILL.md content for the system prompt.

        The file is read through ``importlib.resources`` so it resolves
        correctly both from a source checkout and from an installed wheel.

        Returns:
            The raw markdown text of the skill's SKILL.md.

        Raises:
            FileNotFoundError: if the skill folder has no SKILL.md, which
                means the skill is mis-packaged and must not be registered.
        """
        return (
            resources.files(self.package)
            .joinpath("SKILL.md")
            .read_text(encoding="utf-8")
        )

    def local_tools(self) -> list:
        """Return extra tool definitions (OpenAI format) this skill adds.

        These tools are executed IN-PROCESS by the agent loop (they never
        reach the MCP server). Most skills only need the MCP tools plus
        prompt instructions, so the default is an empty list; skills that
        persist values into ``AgentMemory`` (e.g. Location) override this.

        Returns:
            A list of OpenAI-format tool definition dicts (possibly empty).
        """
        return []

    def owns_tool(self, tool_name: str) -> bool:
        """Tell whether ``tool_name`` is one of this skill's local tools.

        Args:
            tool_name: Name of the tool the model asked to call.

        Returns:
            True when this skill defined the tool in ``local_tools()``.
        """
        # Loop: compare against each declared local tool's name; the
        # definitions are few, so a linear scan is fine.
        for tool in self.local_tools():
            if tool.get("function", {}).get("name") == tool_name:
                return True

        return False

    def handle_tool(
        self,
        tool_name: str,
        arguments: dict,
        memory: AgentMemory,
        session=None,
    ):
        """Execute one of this skill's local tools.

        Args:
            tool_name: Name of the local tool being called.
            arguments: Parsed arguments from the model.
            memory: The session's ``AgentMemory`` to read/write.
            session: The open MCP ``ClientSession`` of this turn. Most
                skills ignore it; skills that read server resources
                (e.g. Country Configuration) use it.

        Returns:
            A JSON-serializable result dict fed back to the model, with
            ``is_error: True`` when validation failed (never raises for
            bad model input: errors go back as tool results). Overrides
            MAY be ``async def``: the agent loop awaits the result when
            it is awaitable.
        """
        # The base class owns no tools; reaching here is a wiring bug.
        raise NotImplementedError(
            f"Skill '{self.name}' received tool '{tool_name}' "
            "but does not implement handle_tool()."
        )

    def validate_mcp_call(
        self,
        tool_name: str,
        arguments: dict,
        memory: AgentMemory,
    ):
        """Pre-flight check of an MCP (server) tool call.

        The agent loop consults every active skill BEFORE sending a call
        to the MCP server; the first skill that returns a dict VETOES the
        call, and that dict is fed back to the model as the tool result
        (so it must carry ``is_error: True`` and a corrective message).

        This is how skills enforce invariants the prompt alone cannot
        guarantee — e.g. the Climatology skill rejects
        ``get_point_data_from_coordinates`` calls whose workspace/store
        were not taken from the country configuration.

        Args:
            tool_name: Name of the MCP tool about to be called.
            arguments: Parsed arguments from the model.
            memory: The session's ``AgentMemory`` (read-only here).

        Returns:
            ``None`` to allow the call (the default), or an error-result
            dict to veto it without touching the server.
        """
        return None

    def annotate_mcp_result(
        self,
        tool_name: str,
        result: dict,
        memory: AgentMemory,
    ):
        """Post-process one MCP tool result before the model reads it.

        The agent loop offers every SUCCESSFUL server result to the
        active skills; the first skill that returns a dict REPLACES the
        result fed back to the model (normally the same dict with a
        directive ``note`` appended). This is how skills keep the model
        ON TASK after intermediate results that look like answers —
        observed: llama3.3 narrated the *_date_ranges result to the
        user as if it were the climate data, misreading single-day
        samples as extremes, and never queried the data tool.

        Args:
            tool_name: Name of the MCP tool that produced the result.
            result: The normalized result dict (mutable).
            memory: The session's ``AgentMemory`` (read-only here).

        Returns:
            ``None`` to leave the result as is (the default), or the
            dict to use instead.
        """
        return None
