# Melisa Agent

AI assistant for agroclimatic information powered by the [AClimate](https://aclimate.org) MCP server. Provides a Gradio chat interface where agricultural technicians, farmers, and researchers can query real climate data through natural language.

Current data coverage (station-based): Guatemala, Nicaragua, El Salvador, and the Colombian Amazon. Available variables vary by station; agroclimatic indicators are currently served for El Salvador only.

## Requirements

- [uv](https://docs.astral.sh/uv/getting-started/installation/) (package manager)
- Python 3.10
- An LLM backend accessible via [LiteLLM](https://docs.litellm.ai/) (default: Ollama with `llama3.1:8b`)

## Setup

```bash
# Clone the repository
git clone https://github.com/CIAT-DAPA/melisa_agent.git
cd melisa_agent

# Install dependencies
uv sync
```

## Configuration

The agent is configured via environment variables. Create a `.env` file or export them in your shell:

| Variable | Default | Description |
|---|---|---|
| `ACLIMATE_MCP_URL` | `https://mcp.aclimate.org/mcp` | AClimate MCP server URL |
| `ACLIMATE_AGENT_MODEL` | `ollama_chat/llama3.1:8b` | LiteLLM model identifier (use the `ollama_chat/` prefix for native tool calling) |
| `ACLIMATE_AGENT_API_BASE` | `http://localhost:11434` | LLM API base URL (e.g. your Ollama instance) |
| `ACLIMATE_AGENT_PORT` | `7860` | Port for the Gradio interface |
| `ACLIMATE_AGENT_HOST` | `localhost` | Bind address (`0.0.0.0` to listen on all interfaces) |

Example using a different Ollama host:

```bash
export ACLIMATE_AGENT_MODEL="ollama_chat/llama3.1:8b"
export ACLIMATE_AGENT_API_BASE="http://localhost:11434"
```

## Running the app

```bash
# Linux
uv run src/app.py

# Windows
uv run src\app.py
```

The Gradio interface will be available at `http://localhost:7860`.

## Running the tests

Both test scripts are standalone (no pytest required) and are run directly with `uv run`.

**Test 1 — MCP connection:** verifies connectivity to the AClimate MCP server and lists available tools.

```bash
# Linux
uv run tests/test_mcp_connection.py

# Windows
uv run tests\test_mcp_connection.py
```

**Test 2 — Agent integration:** sends a sample query through the full agent loop and prints the response (requires the LLM backend to be reachable).

```bash
# Linux
uv run src/test_agent.py

# Windows
uv run src\test_agent.py
```

**Debug — tool schemas:** prints the input schema of every tool exposed by the MCP server. Useful to verify argument names before changing the system prompt.

```bash
# Linux
uv run tests/debug_tool_schemas.py

# Windows
uv run tests\debug_tool_schemas.py
```

## Project structure

```
melisa_agent/
├── src/
│   ├── app.py              # Gradio chat interface (entry point)
│   ├── aclimate_agent.py   # AClimateAgent class
│   └── test_agent.py       # End-to-end agent test
├── tests/
│   ├── test_mcp_connection.py   # MCP connectivity test
│   └── debug_tool_schemas.py    # Dumps tool input schemas
├── pyproject.toml
├── .python-version         # Python 3.10
└── uv.lock
```
