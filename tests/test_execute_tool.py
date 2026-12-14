"""Offline tests for mcp_client.execute_tool result normalization.

The MCP session is faked, so these tests validate:

1. structured_content present -> the duplicated text blocks are DROPPED
   (the AClimate server sends the same payload twice, and keeping both
   doubles every result in the conversation);
2. no structured_content -> the text blocks are kept;
3. a raised exception becomes an is_error result, never propagates.

Run with: uv run tests/test_execute_tool.py
"""

import asyncio
import types

from melisa.mcp_client.aclimate import execute_tool


class FakeBlock:
    """One text content block of a tool result."""

    def __init__(self, text: str) -> None:
        self.text = text


class FakeSession:
    """Stands in for ClientSession.call_tool with a canned result."""

    def __init__(self, result=None, raises: bool = False) -> None:
        self._result = result
        self._raises = raises

    async def call_tool(self, name, arguments):
        """Return the canned result or raise, as configured."""
        # The failure mode is simulated with a plain exception.
        if self._raises:
            raise ValueError("boom")

        return self._result


def test_structured_content_drops_text_blocks() -> None:
    """With structuredContent, the duplicated text blocks are dropped."""
    mcp_result = types.SimpleNamespace(
        content=[FakeBlock('{"id": 1}'), FakeBlock('{"id": 2}')],
        isError=False,
        structuredContent={"result": [{"id": 1}, {"id": 2}]},
    )

    result = asyncio.run(
        execute_tool(FakeSession(mcp_result), "demo_tool", {})
    )

    assert result["is_error"] is False
    assert result["structured_content"] == {"result": [{"id": 1}, {"id": 2}]}
    # The duplicated text payload must NOT travel to the conversation.
    assert "content" not in result
    print("PASS structured content drops duplicated text blocks")


def test_text_blocks_kept_without_structured() -> None:
    """Without structuredContent, the text blocks are the payload."""
    mcp_result = types.SimpleNamespace(
        content=[FakeBlock("plain answer")],
        isError=False,
        structuredContent=None,
    )

    result = asyncio.run(
        execute_tool(FakeSession(mcp_result), "demo_tool", {})
    )

    assert result["content"] == ["plain answer"]
    assert "structured_content" not in result
    print("PASS text blocks kept when no structured content")


def test_image_blocks_become_files() -> None:
    """ImageContent blocks are saved to files; base64 never travels.

    get_polygon_climate_map returns the rendered map as an MCP
    ImageContent block (base64 + mimeType): the agent must receive only
    the saved file's PATH, outside the model-facing payload.
    """
    import base64
    import json
    import pathlib

    png_bytes = b"\x89PNG\r\n\x1a\nfakeimagedata"
    image_block = types.SimpleNamespace(
        type="image",
        data=base64.b64encode(png_bytes).decode("ascii"),
        mimeType="image/png",
    )
    mcp_result = types.SimpleNamespace(
        content=[image_block],
        isError=False,
        structuredContent=None,
    )

    result = asyncio.run(
        execute_tool(FakeSession(mcp_result), "get_polygon_climate_map", {})
    )

    # One image saved, its bytes intact on disk.
    assert result["is_error"] is False
    assert len(result["images"]) == 1

    path = pathlib.Path(result["images"][0])
    assert path.exists()
    assert path.read_bytes() == png_bytes
    assert path.suffix == ".png"

    # The base64 payload must NOT be anywhere in the serialized result.
    assert image_block.data not in json.dumps(result)

    # A corrupt image block is dropped without failing the call.
    bad_block = types.SimpleNamespace(
        type="image", data="%%%not-base64%%%", mimeType="image/png"
    )
    mcp_result = types.SimpleNamespace(
        content=[bad_block], isError=False, structuredContent=None
    )
    result = asyncio.run(
        execute_tool(FakeSession(mcp_result), "get_polygon_climate_map", {})
    )
    assert result["is_error"] is False
    assert "images" not in result

    path.unlink()
    print("PASS image blocks become files")


def test_exception_becomes_error_result() -> None:
    """A transport failure returns is_error instead of raising."""
    result = asyncio.run(
        execute_tool(FakeSession(raises=True), "demo_tool", {})
    )

    assert result["is_error"] is True
    assert "boom" in result["error"]
    print("PASS exception becomes error result")


if __name__ == "__main__":
    # Each test is independent; run them all and fail loudly on error.
    test_structured_content_drops_text_blocks()
    test_text_blocks_kept_without_structured()
    test_image_blocks_become_files()
    test_exception_becomes_error_result()
    print("\nAll execute_tool tests passed.")
