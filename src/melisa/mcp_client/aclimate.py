"""Connection helpers for the AClimate MCP server.

This module isolates every MCP-specific detail (transport, session,
result normalization) so the agent loop and the skills never import
``mcp`` directly. Swapping the server or adding auth only touches here.
"""

import base64
import binascii
import json
import logging
import mimetypes
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from litellm.experimental_mcp_client import load_mcp_tools
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

logger = logging.getLogger(__name__)

# Keywords used to locate the countries resource among the server's
# resources, so the client does not depend on one exact URI spelling.
COUNTRIES_RESOURCE_KEYWORDS = ("list_countries", "countries")

# Session-local folder where image blocks (rendered maps) are saved.
# The FILES go to the UI; only their paths travel through the agent.
IMAGE_DIR = Path(tempfile.gettempdir()) / "melisa_images"


def _save_image_block(block) -> "str | None":
    """Persist one MCP ImageContent block to a local file.

    The base64 payload is decoded and written to ``IMAGE_DIR``; only the
    file PATH is returned. The payload must never travel inside the tool
    result: a rendered map is hundreds of KB of base64 and would push
    the system prompt out of the model's context window.

    Args:
        block: An MCP content block with ``data`` (base64 string) and
            ``mimeType`` attributes.

    Returns:
        The saved file's absolute path, or ``None`` when the block's
        payload cannot be decoded (logged, never raised).
    """
    data = getattr(block, "data", None)
    mime_type = getattr(block, "mimeType", None) or "image/png"

    # A block without payload cannot be saved.
    if not data:
        return None

    try:
        raw = base64.b64decode(data)

    except (binascii.Error, ValueError):
        # Corrupt payloads are reported in the log, not to the model.
        logger.warning("Discarding image block with invalid base64 data")
        return None

    # Extension derived from the mime type (".png" when unknown).
    extension = mimetypes.guess_extension(mime_type) or ".png"

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    path = IMAGE_DIR / f"map_{uuid.uuid4().hex}{extension}"
    path.write_bytes(raw)

    logger.info("Saved image block to %s (%s bytes)", path, len(raw))

    return str(path)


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

        text_blocks: list = []
        image_paths: list = []

        # Loop: split the content blocks by kind — text goes to the
        # model, images (rendered maps) are saved to files whose paths
        # the agent loop forwards to the UI.
        for block in mcp_result.content:
            if hasattr(block, "text"):
                text_blocks.append(block.text)

            elif getattr(block, "type", None) == "image" or (
                hasattr(block, "data") and hasattr(block, "mimeType")
            ):
                saved = _save_image_block(block)

                # Only successfully decoded images are forwarded.
                if saved:
                    image_paths.append(saved)

        result: dict[str, Any] = {
            "is_error": bool(getattr(mcp_result, "isError", False)),
        }

        # Image paths ride OUTSIDE the model-facing payload: the agent
        # loop pops this key before serializing the result.
        if image_paths:
            result["images"] = image_paths

        structured_content = getattr(mcp_result, "structuredContent", None)

        # The AClimate server sends the SAME payload twice: pretty-printed
        # text blocks AND structuredContent. Keeping both doubles the size
        # of every result in the conversation, so when the structured
        # payload exists the duplicated text blocks are dropped.
        if structured_content is not None:
            result["structured_content"] = structured_content

        else:
            result["content"] = text_blocks

        return result

    except Exception as exc:
        # Any transport/validation failure is logged with stack trace and
        # converted into an error result the model can read and react to.
        logger.exception("Error executing MCP tool %s", tool_name)

        return {
            "error": f"Error executing {tool_name}: {exc}",
            "is_error": True,
        }


async def read_countries_resource(session: ClientSession) -> list:
    """Read the country catalogue resource ("list_countries") from the server.

    The resource is located by NAME instead of a hard-coded URI: the
    server's resources are listed and the first one whose name or URI
    contains one of ``COUNTRIES_RESOURCE_KEYWORDS`` is read. This keeps
    the client working if the server renames the URI scheme.

    Args:
        session: An initialized MCP ``ClientSession``.

    Returns:
        The parsed country entries. The resource may wrap the list in an
        envelope object; every dict value that is a list is tried until
        one looks like country entries, so minor shape changes on the
        server do not break the client.

    Raises:
        RuntimeError: when no countries resource exists on the server or
            its content cannot be parsed as JSON. Callers (the Country
            Configuration skill) convert this into a tool-error result.
    """
    listing = await session.list_resources()

    target_uri = None

    # Loop: scan the server's resources for the countries catalogue by
    # keyword, checking both the human name and the URI.
    for resource in listing.resources:
        haystack = f"{getattr(resource, 'name', '')} {resource.uri}".lower()

        # Any keyword hit selects this resource.
        if any(keyword in haystack for keyword in COUNTRIES_RESOURCE_KEYWORDS):
            target_uri = resource.uri
            break

    # No resource matched: the server does not expose the catalogue.
    if target_uri is None:
        raise RuntimeError(
            "The MCP server exposes no countries resource "
            f"(looked for {COUNTRIES_RESOURCE_KEYWORDS} among "
            f"{len(listing.resources)} resources)."
        )

    logger.info("Reading countries resource %s", target_uri)

    result = await session.read_resource(target_uri)

    # Loop: concatenate every text content block of the resource (the
    # catalogue is JSON text; non-text blocks are ignored).
    text = "".join(
        block.text
        for block in result.contents
        if hasattr(block, "text")
    )

    try:
        payload = json.loads(text)

    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Countries resource {target_uri} is not valid JSON: {exc}"
        ) from exc

    # The payload may be the list itself or an envelope around it.
    if isinstance(payload, list):
        return payload

    if isinstance(payload, dict):
        # Loop: return the first list value found in the envelope
        # (e.g. {"countries": [...]} or {"result": [...]}).
        for value in payload.values():
            if isinstance(value, list):
                return value

            # One level deeper for shapes like {"result": {"countries": [...]}}.
            if isinstance(value, dict):
                for inner in value.values():
                    if isinstance(inner, list):
                        return inner

    raise RuntimeError(
        f"Countries resource {target_uri} has an unexpected shape: "
        f"{type(payload).__name__}."
    )
