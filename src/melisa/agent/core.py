"""The agent core: tool-calling loop with safety guards.

``AClimateAgent`` carries the v1 loop unchanged in behaviour:

- repetition guard: identical (tool, arguments) calls are served from a
  per-turn cache instead of hitting the server again;
- stall detection: two consecutive iterations without any new tool call
  end the turn with a clear message;
- plain-text tool-call rescue: llama3.1 sometimes emits the tool call as
  JSON text instead of using the structured channel;
- malformed-argument handling: invalid JSON from the model is returned
  to it as a tool error instead of crashing the turn.

What changed vs v1 is only the wiring: MCP connectivity lives in
``melisa.mcp_client``, prompt assembly in ``melisa.agent.prompt_builder``,
configuration in ``melisa.config`` and session state in
``melisa.agent.memory``.
"""

import json
import logging
from typing import Any, Optional

from litellm import acompletion

from melisa.agent.memory import AgentMemory
from melisa.agent.prompt_builder import build_system_prompt
from melisa.config.settings import Settings
from melisa.mcp_client.aclimate import execute_tool, open_aclimate_session
from melisa.skills import get_active_skills

logger = logging.getLogger(__name__)


class _RescuedFunction:
    """Mimics the ``.function`` attribute of a native tool call."""

    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _RescuedToolCall:
    """Tool call reconstructed from JSON the model emitted as plain text."""

    _counter = 0

    def __init__(self, name: str, arguments: dict) -> None:
        _RescuedToolCall._counter += 1
        self.id = f"rescued_call_{_RescuedToolCall._counter}"
        self.function = _RescuedFunction(
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False),
        )

    def model_dump(self) -> dict:
        """Serialize like litellm's native tool-call objects do."""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.function.name,
                "arguments": self.function.arguments,
            },
        }


class AClimateAgent:
    """LLM agent that consumes tools exposed by the AClimate MCP server.

    Args:
        settings: Full application configuration. When omitted it is
            loaded from the environment (``Settings.from_env()``).
        skills: Active skills; defaults to the global registry
            (``melisa.skills.ACTIVE_SKILLS``).
        state: Structured session memory; a fresh ``AgentMemory`` is
            created when not provided. The caller (app.py) owns it so it
            can persist across turns of the same browser session.

    Attributes:
        memory: Conversation history in OpenAI message format. The name
            is kept from v1 so app.py's history rebuilding keeps working.
        state: The structured ``AgentMemory`` shared with the skills.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        skills: Optional[list] = None,
        state: Optional[AgentMemory] = None,
    ) -> None:
        # Fall back to environment-driven settings so standalone scripts
        # can simply do AClimateAgent() like in v1.
        self.settings = settings if settings is not None else Settings.from_env()
        self.skills = skills if skills is not None else get_active_skills()
        self.state = state if state is not None else AgentMemory()

        self.memory: list = []

    def reset_memory(self) -> None:
        """Clear the conversation history (not the structured state)."""
        self.memory.clear()

    async def chat(self, user_message: str) -> str:
        """Process one user message through the LLM and the MCP tools.

        Args:
            user_message: The raw text the user typed.

        Returns:
            The agent's final answer for this turn.
        """
        # Guard: an empty message has nothing to process, so short-circuit
        # before opening any connection.
        if not user_message.strip():
            return "Please provide a non-empty message to process."

        self.memory.append(
            {
                "role": "user",
                "content": user_message,
            }
        )

        # Keep the MCP context open for the complete tool-calling loop so
        # every tools/call of this turn reuses one HTTP session.
        async with open_aclimate_session(self.settings.mcp_url) as (session, tools):
            logger.debug(
                "Tools: %s", [tool["function"]["name"] for tool in tools]
            )

            system_prompt = build_system_prompt(
                tools=tools,
                skills=self.skills,
                memory=self.state,
            )

            return await self._run_agent_loop(
                session=session,
                tools=tools,
                system_prompt=system_prompt,
            )

    async def _run_agent_loop(
        self,
        session: Any,
        tools: list,
        system_prompt: dict,
    ) -> str:
        """Run the iterative tool-calling loop for one user turn.

        Args:
            session: Open MCP session (passed to ``execute_tool``).
            tools: OpenAI-format tool definitions for the LLM call.
            system_prompt: System message produced by the prompt builder.

        Returns:
            The final assistant text for this turn (normal answer, stall
            notice, or max-iterations fallback).
        """
        # Cache of results already obtained this turn, keyed by
        # (tool name + normalized arguments). Serves repeated calls
        # without touching the server.
        executed_calls: dict = {}

        # Consecutive iterations in which the model produced no NEW tool
        # call; two in a row means it is going in circles.
        stalled_iterations = 0

        # Loop: one iteration == one LLM call. Tool calls inside a single
        # response are all executed within the same iteration.
        for iteration in range(1, self.settings.max_iterations + 1):
            logger.debug("Agent iteration %s", iteration)
            logger.debug("Memory: %s", self.memory)

            response = await acompletion(
                model=self.settings.model,
                api_base=self.settings.api_base,
                messages=[
                    system_prompt,
                    *self.memory,
                ],
                tools=tools,
                max_tokens=self.settings.max_tokens,
                temperature=self.settings.temperature,
                num_ctx=self.settings.num_ctx,
            )

            message = response.choices[0].message
            tool_calls = message.tool_calls or []

            # llama3.1 sometimes emits the tool call as plain JSON text
            # instead of using the structured channel; rescue it before
            # mistaking it for a final answer.
            if not tool_calls and message.content:
                rescued = self._extract_text_tool_calls(message.content)

                if rescued:
                    logger.warning(
                        "Rescued %s tool call(s) emitted as plain text",
                        len(rescued),
                    )
                    tool_calls = rescued
                    # Do not store the raw JSON as content: the model
                    # would imitate that format in later turns.
                    message.content = None

            # No tool calls (native or rescued) means the model produced
            # its final answer for this turn.
            if not tool_calls:
                final_content = message.content or (
                    "It was not possible to generate a response for the query."
                )

                self.memory.append(
                    {
                        "role": "assistant",
                        "content": final_content,
                    }
                )

                return final_content

            self.memory.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        tool_call.model_dump()
                        for tool_call in tool_calls
                    ],
                }
            )

            made_progress = False

            logger.debug("Tool calls detected: %s", len(tool_calls))

            # Loop: execute every tool call of this LLM response, feeding
            # each result back into the conversation memory.
            for tool_call in tool_calls:
                tool_name = tool_call.function.name

                try:
                    tool_arguments = self._parse_tool_arguments(
                        tool_call.function.arguments
                    )

                except ValueError as exc:
                    # Malformed arguments from the model: return them as a
                    # tool error so it can correct itself, instead of
                    # crashing the whole Gradio turn with an exception.
                    logger.warning(
                        "Invalid tool arguments for %s: %s", tool_name, exc
                    )

                    self.memory.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "name": tool_name,
                            "content": json.dumps(
                                {
                                    "error": f"invalid arguments: {exc}",
                                    "is_error": True,
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )
                    continue

                call_key = self._build_call_key(tool_name, tool_arguments)

                # Repetition guard: an identical call this turn is served
                # from cache, with a note telling the model to move on.
                if call_key in executed_calls:
                    logger.warning(
                        "Repeated call to %s with %s - serving cached result",
                        tool_name,
                        tool_arguments,
                    )

                    result = {
                        "repeated_call": True,
                        "note": (
                            f"Ya llamaste '{tool_name}' con estos mismos argumentos "
                            f"en esta conversacion. Abajo esta el resultado que ya "
                            f"obtuviste; no se volvio a ejecutar la tool. Usa ese dato "
                            f"para avanzar al siguiente paso del flujo, o cambia de "
                            f"estrategia (otros argumentos u otra tool). No repitas "
                            f"esta llamada."
                        ),
                        "previous_result": executed_calls[call_key],
                    }

                else:
                    logger.info(
                        "Executing MCP tool %s with arguments %s",
                        tool_name,
                        tool_arguments,
                    )

                    result = await execute_tool(
                        session=session,
                        tool_name=tool_name,
                        tool_arguments=tool_arguments,
                    )

                    logger.debug("Result from %s: %s", tool_name, result)

                    executed_calls[call_key] = result
                    made_progress = True

                self.memory.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": json.dumps(
                            result,
                            ensure_ascii=False,
                            default=str,
                        ),
                    }
                )

            # Stall bookkeeping: a new executed call resets the counter;
            # otherwise two quiet iterations in a row abort the turn.
            if made_progress:
                stalled_iterations = 0

            else:
                stalled_iterations += 1

                logger.warning(
                    "Iteration %s produced no new tool calls (stalled=%s)",
                    iteration,
                    stalled_iterations,
                )

                if stalled_iterations >= 2:
                    stalled = (
                        "No fue posible avanzar: el agente repitio las mismas consultas "
                        "sin obtener informacion nueva. Por favor reformula la pregunta "
                        "o especifica la ubicacion, la variable y el periodo."
                    )

                    self.memory.append(
                        {
                            "role": "assistant",
                            "content": stalled,
                        }
                    )

                    return stalled

        fallback = (
            "It was not possible to complete the request within the maximum "
            "number of allowed iterations."
        )

        self.memory.append(
            {
                "role": "assistant",
                "content": fallback,
            }
        )

        return fallback

    @staticmethod
    def _extract_text_tool_calls(content: str) -> list:
        """Detect tool calls that llama3.1 emitted as plain-text JSON.

        Recognized shapes (one JSON object, or several separated by
        newlines or semicolons)::

            {"type": "function", "name": "tool", "parameters": {...}}
            {"name": "tool", "parameters": {...}}
            {"name": "tool", "arguments": {...}}

        Args:
            content: The assistant message text.

        Returns:
            Rescued tool calls, or ``[]`` when the content is not
            exclusively tool-call JSON (normal prose must never match).
        """
        text = content.strip()

        # Fast reject: prose answers never start with '{', so anything
        # else is treated as a normal answer immediately.
        if not text.startswith("{"):
            return []

        candidates: list = []

        try:
            json.loads(text)
            candidates = [text]

        except json.JSONDecodeError:
            # The content may hold several JSON objects separated by
            # newlines or semicolons; split and keep the object-like parts.
            parts = [
                p.strip().rstrip(";")
                for p in text.replace("};", "}\n").splitlines()
            ]
            candidates = [p for p in parts if p.startswith("{")]

        rescued: list = []

        # Loop: validate every candidate; ONE invalid candidate aborts the
        # rescue entirely, because mixed content means it was prose.
        for candidate in candidates:
            try:
                obj = json.loads(candidate)

            except json.JSONDecodeError:
                return []

            # The candidate must be a JSON object to be a tool call.
            if not isinstance(obj, dict):
                return []

            name = obj.get("name")
            arguments = obj.get("parameters", obj.get("arguments"))

            # A tool call needs a string name and a dict of arguments;
            # anything else (e.g. a data payload) is a normal answer.
            if not isinstance(name, str) or not isinstance(arguments, dict):
                return []

            rescued.append(_RescuedToolCall(name=name, arguments=arguments))

        return rescued

    @staticmethod
    def _build_call_key(tool_name: str, tool_arguments: dict) -> str:
        """Build the identity key of a call: name + normalized arguments.

        ``sort_keys=True`` makes ``{"a":1,"b":2}`` and ``{"b":2,"a":1}``
        collapse to the same key, so argument reordering cannot evade the
        repetition guard.
        """
        return f"{tool_name}:" + json.dumps(
            tool_arguments,
            sort_keys=True,
            default=str,
        )

    @staticmethod
    def _parse_tool_arguments(arguments: Any) -> dict:
        """Normalize a tool call's arguments into a dict.

        Args:
            arguments: Either an already-parsed dict, an empty value, or a
                JSON string produced by the model.

        Returns:
            The arguments as a dict (empty when the model sent nothing).

        Raises:
            ValueError: when the string is not valid JSON or does not
                decode to an object. The agent loop converts this into a
                tool-error result for the model.
        """
        # Already a dict: nothing to parse.
        if isinstance(arguments, dict):
            return arguments

        # None or empty string: the tool takes no arguments.
        if not arguments:
            return {}

        try:
            parsed = json.loads(arguments)

        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Invalid JSON arguments received from the model: {arguments}"
            ) from exc

        # Valid JSON but not an object (e.g. a bare list or number) is
        # not a usable argument payload.
        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must decode to a JSON object.")

        return parsed
