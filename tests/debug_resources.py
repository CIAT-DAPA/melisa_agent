"""Dump every resource exposed by the AClimate MCP server.

Lists the resources (name, URI, description) and prints the full content
of the countries catalogue ("list_countries"), so the real JSON shape can
be inspected before adjusting the Country Configuration skill.

Run with:  uv run tests/debug_resources.py
"""

import asyncio
import json
import os

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

MCP_URL = os.getenv("ACLIMATE_MCP_URL", "https://mcp.aclimate.org/mcp")


async def main() -> None:
    """List resources and dump the countries catalogue content."""
    print(f"Connecting to {MCP_URL}\n")

    async with streamablehttp_client(MCP_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()

            listing = await session.list_resources()
            print(f"RESOURCES ({len(listing.resources)}):")

            # Loop: show every resource so renames are easy to spot.
            for resource in listing.resources:
                print(f"  name={getattr(resource, 'name', '?')}")
                print(f"    uri={resource.uri}")
                description = getattr(resource, "description", None)

                if description:
                    print(f"    desc={description.strip()[:120]}")

            # Dump the content of every resource that looks like the
            # countries catalogue.
            for resource in listing.resources:
                haystack = (
                    f"{getattr(resource, 'name', '')} {resource.uri}".lower()
                )

                # Only the countries catalogue is dumped in full.
                if "countr" not in haystack:
                    continue

                print("\n" + "=" * 70)
                print(f"CONTENT OF {resource.uri}:")

                result = await session.read_resource(resource.uri)

                # Loop: print each text block, pretty-printed when JSON.
                for block in result.contents:
                    text = getattr(block, "text", None)

                    if text is None:
                        continue

                    try:
                        print(json.dumps(json.loads(text), indent=2, ensure_ascii=False))

                    except json.JSONDecodeError:
                        print(text)


if __name__ == "__main__":
    asyncio.run(main())
