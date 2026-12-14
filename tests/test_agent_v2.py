"""End-to-end agent test: one real question through LLM + MCP.

Requires the LLM backend (Ollama) and the MCP server to be reachable.
Run with: uv run tests/test_agent.py
"""

import asyncio

from melisa.agent.core import AClimateAgent


async def main() -> None:
    """Send one sample query through the full agent loop and print it."""
    agent = AClimateAgent()

    response = await agent.chat("Está CONDAGUA en los sitios disponibles?")

    print(response)


if __name__ == "__main__":
    asyncio.run(main())
