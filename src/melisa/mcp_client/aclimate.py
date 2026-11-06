"""Connection helpers for the AClimate MCP server.

This module isolates every MCP-specific detail (transport, session,
result normalization) so the agent loop and the skills never import
``mcp`` directly. Swapping the server or adding auth only touches here.
"""

import logging
from contextlib import asynccontextmanager
from typing import Any

from litellm.experimental_mcp_client import load_mcp_tools
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

logger = logging.getLogger(__name__)


@asynccontextmanager
async def open_aclimate_session(mcp_url: str):
    """Open an initialized MCP session against the AClimate server.

    Args:
        mcp_url: Streamable-HTTP endpoint of the server
            (e.g. ``https://mcp.aclimate.org/mcp``).

    Yields:
        A ``(session, tools)`` pair: the initialized ``ClientSession``
        and the server's tools converted to OpenAI format for the LLM.

    The context stays open for the WHOLE tool-calling loop of one user
    turn, so every ``tools/call`` reuses the same HTTP session instead of
    reconnecting per call.
    """
    async with streamablehttp_client(mcp_url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # Load the server's tool definitions once per turn; the agent
            # loop passes them to the LLM on every iteration.
            tools = await load_mcp_tools(session=session, format="openai")

            yield session, tools


async def execute_tool(
    session: ClientSession,
    tool_name: str,
    tool_arguments: dict,
) -> dict:
    """Call one MCP tool and normalize its result for the LLM.

    Args:
        session: An initialized MCP ``ClientSession``.
        tool_name: Name of the tool to call (as listed by the server).
        tool_arguments: JSON-serializable arguments for the tool.

    Returns:
        A dict with:
        - ``content``: list of text blocks returned by the tool.
        - ``is_error``: True when the server flagged the call as failed
          or the call raised locally.
        - ``structured_content`` (optional): the tool's structured output.
        - ``error`` (only on local failure): human-readable description.

    Errors are RETURNED, never raised: the agent loop feeds them back to
    the model as tool results so it can correct itself.
    """
    try:
        mcp_result = await session.call_tool(
            name=tool_name,
            arguments=tool_arguments,
        )

        # Loop: keep only the blocks that actually carry text; other
        # block types (images, resources) have no use for this agent yet.
        text_blocks = [
            block.text
            for block in mcp_result.content
            if hasattr(block, "text")
        ]

        result: dict[str, Any] = {
            "content": text_blocks,
            "is_error": bool(getattr(mcp_result, "isError", False)),
        }

        structured_content = getattr(mcp_result, "structuredContent", None)

        # Only attach the structured payload when the server sent one,
        # to avoid feeding the model a useless null field.
        if structured_content is not None:
            result["structured_content"] = structured_content

        return result

    except Exception as exc:
        # Any transport/validation failure is logged with stack trace and
        # converted into an error result the model can read and react to.
        logger.exception("Error executing MCP tool %s", tool_name)

        return {
            "error": f"Error executing {tool_name}: {exc}",
            "is_error": True,
        }
