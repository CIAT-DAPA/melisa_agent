"""Melisa: LLM agent that serves agroclimatic information from AClimate.

Package layout:
- config: typed access to environment configuration (.env).
- agent: the tool-calling loop, structured memory and prompt assembly.
- skills: self-contained capabilities following the SKILL.md pattern.
- mcp_client: connection helpers for the AClimate MCP server.
"""

__version__ = "2.0.0.dev0"
