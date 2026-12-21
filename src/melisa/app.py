"""Gradio chat interface for the Melisa agent.

The agent itself is stateless across turns: Gradio keeps one chat history
per browser session and passes it on every call, and this module rebuilds
the agent's conversation memory from it. That gives per-user isolation
(no state shared between browsers) without managing sessions by hand.
"""

import gradio as gr

from melisa.agent.core import AClimateAgent
from melisa.agent.session_store import SessionStore
from melisa.agent.settings import Settings
from melisa.logging_setup import configure_logging

# Loaded once at import time; reads .env through load_dotenv().
SETTINGS = Settings.from_env()

# Make the agent's tool-call logs visible on the console from startup
# (which tool runs, with which arguments; DEBUG adds full results).
configure_logging(SETTINGS.log_level)

# One structured AgentMemory per browser session (LRU-capped). The TEXT
# history still comes from Gradio; this keeps only the structured state
# (location, country, detail level, ...) the skills read and write.
SESSIONS = SessionStore()


def extract_text(content) -> str:
    """Get the plain text out of a Gradio message content.

    Gradio 6 passes message content as a list of blocks
    (``[{"text": "...", "type": "text"}]``); older versions pass a plain
    string. Non-text blocks (files, images) are ignored.

    Args:
        content: The ``content`` field of one Gradio history message.

    Returns:
        The concatenated text of the message ("" when there is none).
    """
    # Plain string: legacy format, return as-is.
    if isinstance(content, str):
        return content

    # List of content blocks: keep only well-formed text blocks.
    if isinstance(content, list):
        return " ".join(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )

    # Any other shape (None, component payloads) carries no text.
    return ""


def build_memory_from_history(history: list) -> list:
    """Rebuild the agent conversation memory from Gradio's history.

    Args:
        history: Per-session message list as Gradio passes it
            (``[{"role": ..., "content": ...}, ...]``).

    Returns:
        OpenAI-format messages (user/assistant text turns only), trimmed
        to the most recent ``SETTINGS.max_history_messages`` entries to
        protect the model's context window.
    """
    memory = []

    # Loop: walk the history in order, keeping only clean text turns.
    for msg in history:
        # Skip anything that is not a dict (defensive against future
        # Gradio payload shapes).
        if not isinstance(msg, dict):
            continue

        # Only user/assistant turns belong in the model conversation.
        if msg.get("role") not in ("user", "assistant"):
            continue

        text = extract_text(msg.get("content")).strip()

        # Empty messages (files-only turns, blanks) add nothing.
        if text:
            memory.append({"role": msg["role"], "content": text})

    return memory[-SETTINGS.max_history_messages:]


async def chat(message, history, request: gr.Request = None):
    """Gradio ChatInterface callback: one user turn.

    A NEW agent is created per call so no loop state is shared between
    users. Two things persist across the turns of one browser session:
    the text history (kept by Gradio and rebuilt here) and the structured
    ``AgentMemory`` (kept in ``SESSIONS``, keyed by Gradio's session hash).

    Args:
        message: The text the user just sent.
        history: That session's previous messages (Gradio format).
        request: Injected by Gradio; carries the session hash.

    Returns:
        The agent's answer for this turn: plain text, or a multimodal
        ``{"text": ..., "files": [...]}`` dict when tools produced
        images this turn (e.g. a rendered climate map).
    """
    # Derive a stable session id; fall back to a shared bucket when the
    # request is unavailable (e.g. direct programmatic calls in tests).
    session_id = request.session_hash if request else "default"

    agent = AClimateAgent(SETTINGS, state=SESSIONS.get(session_id))
    agent.memory = build_memory_from_history(history)

    answer = await agent.chat(message)

    # Tool-produced images (rendered maps) ride next to the text so
    # Gradio displays them in the chat; the model never saw their data.
    if agent.last_images:
        return {"text": answer, "files": list(agent.last_images)}

    return answer


def build_app() -> gr.ChatInterface:
    """Create the Gradio ChatInterface (separated for testability)."""
    return gr.ChatInterface(
        fn=chat,
        title="Melisa Agent - AClimate",
        description=(
            "Asistente de informacion agroclimatica para todos los países disponibles en "
            "AClimate https://www.aclimate.org/."
        ),
    )


def main() -> None:
    """Entry point: build the app and serve it (``uv run melisa``)."""
    app = build_app()
    app.launch(server_name=SETTINGS.host, server_port=SETTINGS.port)


# Allow `uv run src/melisa/app.py` in addition to the `melisa` script.
if __name__ == "__main__":
    main()
