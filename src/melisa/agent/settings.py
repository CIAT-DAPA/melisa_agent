"""Typed application settings (lives in ``melisa.agent``).

This module is the ONLY place in the codebase that reads environment
variables. Every other module receives a ``Settings`` instance, so the
full configuration surface is visible in one file and easy to document
in ``.env.example``.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Container for every configuration value used by the agent.

    Attributes:
        mcp_url: URL of the AClimate MCP server.
        model: LiteLLM model identifier. Keep the ``ollama_chat/`` prefix
            for Ollama backends: it uses /api/chat, which supports native
            tool calling (the ``ollama/`` prefix emulates it via prompt).
        api_base: Base URL of the LLM backend (e.g. an Ollama instance).
        host: Bind address for the Gradio app (use "0.0.0.0" to expose).
        port: TCP port for the Gradio app.
        max_history_messages: How many recent chat messages are rebuilt
            into the agent memory on each turn (context budget control).
        max_iterations: Upper bound of LLM calls per user turn.
        max_tokens: Completion token limit per LLM call.
        temperature: Sampling temperature for the LLM.
        num_ctx: Context window requested from Ollama. The Ollama default
            (2048) silently truncates the prompt, so keep this >= 8192.
        log_level: Logging level for the ``melisa`` loggers (DEBUG, INFO,
            WARNING, ...). INFO shows every tool call with its arguments;
            DEBUG adds full tool results and the per-iteration memory.
        disable_thinking: When True, the LLM call carries ``think=False``
            so reasoning models served by Ollama (qwen3, deepseek-r1, ...)
            skip their internal "thinking" phase and answer directly. This
            recovers the latency those models otherwise spend reasoning.
            Leave it False for models without a thinking mode (llama3.3,
            mistral, ...): they could reject the unknown parameter.
        max_tool_result_chars: Maximum characters of ONE tool result kept
            in the conversation. Larger results are truncated with a
            marker telling the model to refine its query. This protects
            the context window: an oversized result would push the system
            prompt out of ``num_ctx`` (Ollama truncates from the top) and
            the model would lose its identity and instructions.
    """

    mcp_url: str
    model: str
    api_base: str
    host: str
    port: int
    max_history_messages: int
    max_iterations: int
    max_tokens: int
    temperature: float
    num_ctx: int
    log_level: str
    max_tool_result_chars: int
    disable_thinking: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        """Build a ``Settings`` instance from the process environment.

        ``load_dotenv()`` is called first so values defined in a local
        ``.env`` file become available; variables already exported in the
        shell take precedence over the file (python-dotenv default).

        Returns:
            A frozen ``Settings`` instance with every field populated,
            falling back to the documented defaults when a variable is
            not set.
        """
        load_dotenv()

        return cls(
            mcp_url=os.getenv("ACLIMATE_MCP_URL", "https://mcp.aclimate.org/mcp"),
            model=os.getenv("ACLIMATE_AGENT_MODEL", "ollama_chat/llama3.3"),
            api_base=os.getenv("ACLIMATE_AGENT_API_BASE", "http://localhost:11434"),
            host=os.getenv("ACLIMATE_AGENT_HOST", "localhost"),
            port=int(os.getenv("ACLIMATE_AGENT_PORT", "7860")),
            max_history_messages=int(os.getenv("ACLIMATE_AGENT_MAX_HISTORY", "20")),
            max_iterations=int(os.getenv("ACLIMATE_AGENT_MAX_ITERATIONS", "15")),
            max_tokens=int(os.getenv("ACLIMATE_AGENT_MAX_TOKENS", "1024")),
            temperature=float(os.getenv("ACLIMATE_AGENT_TEMPERATURE", "0.1")),
            num_ctx=int(os.getenv("ACLIMATE_AGENT_NUM_CTX", "8192")),
            log_level=os.getenv("ACLIMATE_AGENT_LOG_LEVEL", "INFO"),
            max_tool_result_chars=int(
                os.getenv("ACLIMATE_AGENT_MAX_TOOL_RESULT_CHARS", "6000")
            ),
            # Accepted truthy spellings: "true", "1", "yes" (any casing).
            disable_thinking=os.getenv(
                "ACLIMATE_AGENT_DISABLE_THINKING", "false"
            ).strip().lower()
            in ("true", "1", "yes"),
        )
