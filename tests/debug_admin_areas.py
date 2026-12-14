"""Diagnostic dump of the admin-area search behaviour (live server).

Probes find_admin_area on one layer with several search texts, to see
which names the layer actually holds and why a full department name
(e.g. 'Baja Verapaz') may not match.

Run with: uv run tests/debug_admin_areas.py
Optional: uv run tests/debug_admin_areas.py <layer> <name>
"""

import asyncio
import json
import os
import sys

from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

load_dotenv()

MCP_URL = os.getenv("ACLIMATE_MCP_URL", "https://mcp.aclimate.org/mcp")

# Layer and area under diagnosis (overridable from the command line).
LAYER = sys.argv[1] if len(sys.argv) > 1 else "guatemala_adm1"
NAME = sys.argv[2] if len(sys.argv) > 2 else "Baja Verapaz"


def show(label: str, result) -> None:
    """Print one tool result, structured content preferred."""
    print("=" * 70)
    print(label)

    structured = getattr(result, "structuredContent", None)

    if structured is not None:
        print(json.dumps(structured, indent=2, ensure_ascii=False)[:4000])
        return

    # Fall back to the plain content blocks.
    for block in result.content or []:
        text = getattr(block, "text", None)
        print(text[:4000] if text else repr(block)[:400])


async def main() -> None:
    """Run the probe battery against the live server."""
    print(f"Connecting to {MCP_URL}")

    async with streamablehttp_client(MCP_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # The searches to compare: full name, each word, lowercase.
            probes = [NAME, *NAME.split(), NAME.lower()]

            # Loop: summary search per probe text.
            for text in probes:
                result = await session.call_tool(
                    "find_admin_area",
                    arguments={"layer": LAYER, "description": text},
                )
                show(f"find_admin_area({LAYER!r}, {text!r}) [summary]", result)

            # Raw search with the shortest word: what names exist there?
            shortest = min(NAME.split(), key=len)
            result = await session.call_tool(
                "find_admin_area",
                arguments={
                    "layer": LAYER,
                    "description": shortest,
                    "detail": "raw",
                },
            )
            show(f"find_admin_area({LAYER!r}, {shortest!r}) [raw]", result)


if __name__ == "__main__":
    asyncio.run(main())
