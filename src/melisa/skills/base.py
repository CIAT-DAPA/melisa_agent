"""Base class for agent skills (SKILL.md pattern).

A skill is a folder ``src/melisa/skills/<skill_name>/`` with:

- ``SKILL.md``: model-facing instructions in English, appended to the
  system prompt by the prompt builder. This is the ONLY place where the
  skill's behaviour is described to the model.
- ``skill.py``: a ``Skill`` subclass declaring the memory contract
  (which ``AgentMemory`` fields it reads/writes) and optional local tools.
- ``__init__.py``: exposes the subclass.

Skills become active by being added to ``melisa.skills.ACTIVE_SKILLS``.
"""

from importlib import resources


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

        Most skills only need the MCP tools plus prompt instructions, so
        the default is an empty list. Skills that persist values into
        ``AgentMemory`` (e.g. Location) override this to expose local
        "save to memory" tools that the agent loop executes in-process.

        Returns:
            A list of OpenAI-format tool definition dicts (possibly empty).
        """
        return []
