# Melisa Agent

AI assistant for agroclimatic information powered by the [AClimate](https://aclimate.org) MCP server. Provides a Gradio chat interface where agricultural technicians, farmers, and researchers can query real climate data through natural language.

Current data coverage (station-based): Guatemala, Nicaragua, El Salvador, and the Colombian Amazon. Available variables vary by station; agroclimatic indicators are currently served for El Salvador only.

## Requirements

- [uv](https://docs.astral.sh/uv/getting-started/installation/) (package manager)
- Python 3.10
- An LLM backend accessible via [LiteLLM](https://docs.litellm.ai/) (default: Ollama with `llama3.3`)

## Setup

```bash
# Clone the repository
git clone https://github.com/CIAT-DAPA/melisa_agent.git
cd melisa_agent

# Install dependencies (also installs the melisa package in editable mode)
uv sync
```

## Configuration

The agent is configured via environment variables. Copy `.env.example` to `.env` and adjust; every variable is optional and documented there.

| Variable | Default | Description |
|---|---|---|
| `ACLIMATE_MCP_URL` | `https://mcp.aclimate.org/mcp` | AClimate MCP server URL |
| `ACLIMATE_AGENT_MODEL` | `ollama_chat/llama3.3` | LiteLLM model identifier (use the `ollama_chat/` prefix for native tool calling) |
| `ACLIMATE_AGENT_API_BASE` | `http://localhost:11434` | LLM API base URL (e.g. your Ollama instance) |
| `ACLIMATE_AGENT_HOST` | `localhost` | Bind address (`0.0.0.0` to listen on all interfaces) |
| `ACLIMATE_AGENT_PORT` | `7860` | Port for the Gradio interface |
| `ACLIMATE_AGENT_MAX_HISTORY` | `20` | Chat messages rebuilt into the model conversation per turn |
| `ACLIMATE_AGENT_MAX_ITERATIONS` | `15` | Agent loop iterations per user turn |
| `ACLIMATE_AGENT_MAX_TOKENS` | `1024` | Completion token limit per LLM call |
| `ACLIMATE_AGENT_TEMPERATURE` | `0.1` | LLM sampling temperature |
| `ACLIMATE_AGENT_NUM_CTX` | `8192` | Ollama context window (its 2048 default truncates the prompt; 16384+ recommended for llama3.3) |
| `ACLIMATE_AGENT_MAX_TOOL_RESULT_CHARS` | `6000` | Max characters of one tool result kept in the conversation; larger results are truncated with a refine-your-query marker |
| `ACLIMATE_AGENT_LOG_LEVEL` | `INFO` | Agent log level: `INFO` shows each tool call with its arguments, `DEBUG` adds full results |

## Running the app

```bash
uv run melisa
```

The Gradio interface will be available at `http://localhost:7860` (or the configured host/port).

## Running the tests

All test scripts are standalone and run directly with `uv run`.

**Agent loop (offline, no LLM or server needed):** validates the tool-calling loop guards — repetition cache, stall detection, plain-text tool-call rescue, malformed-argument recovery, and prompt assembly.

```bash
uv run tests/test_agent_loop.py
```

**MCP connection:** verifies connectivity to the AClimate MCP server and lists available tools.

```bash
uv run tests/test_mcp_connection.py
```

**Tool schemas (debug):** prints the input schema of every tool exposed by the MCP server.

```bash
uv run tests/debug_tool_schemas.py
```

**Agent integration (requires Ollama + server):** sends a sample query through the full agent loop.

```bash
uv run tests/test_agent.py
```

## Architecture (v2)

The agent follows a **skills** architecture: each capability is a folder with a `SKILL.md` (model-facing instructions, injected into the system prompt) and a `skill.py` (the `Skill` subclass with its memory contract). Skills share a structured per-session `AgentMemory` (location, country, detail level, country configuration, area polygon).

```
melisa_agent/
├── src/melisa/
│   ├── app.py                  # Gradio chat interface (entry point)
│   ├── config/
│   │   └── settings.py         # Typed settings; the only reader of .env
│   ├── agent/
│   │   ├── core.py             # Tool-calling loop with safety guards
│   │   ├── memory.py           # AgentMemory: state shared between skills
│   │   └── prompt_builder.py   # Base prompt + memory summary + SKILL.md fragments
│   ├── skills/
│   │   ├── base.py             # Skill base class (SKILL.md pattern)
│   │   ├── __init__.py         # ACTIVE_SKILLS registry
│   │   └── <skill_name>/       # One folder per skill:
│   │       ├── SKILL.md        #   instructions for the model
│   │       └── skill.py        #   Skill subclass (memory contract, local tools)
│   └── mcp_client/
│       └── aclimate.py         # MCP session + tool execution (isolated from the loop)
├── tests/
│   ├── test_agent_loop.py      # Offline loop tests
│   ├── test_agent.py           # End-to-end test (needs LLM + server)
│   ├── test_mcp_connection.py  # Server connectivity
│   └── debug_tool_schemas.py   # Tool schema dump
├── .env.example                # Documented configuration template
├── pyproject.toml
└── uv.lock
```

Planned skills (developed module by module): Location, Detail Level, Country Configuration, Get Area, Climatology, Historical Data.
