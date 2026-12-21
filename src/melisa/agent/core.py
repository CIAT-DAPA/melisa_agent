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
configuration in ``melisa.agent.settings`` and session state in
``melisa.agent.memory``.
"""

import inspect
import json
import logging
import re
import time
from typing import Any, Optional

from litellm import acompletion

from melisa.agent.memory import AgentMemory
from melisa.agent.prompt_builder import build_system_prompt
from melisa.agent.settings import Settings
from melisa.mcp_client.aclimate import execute_tool, open_aclimate_session
from melisa.skills import get_active_skills

logger = logging.getLogger(__name__)

# Canned tool-use refusals some models emit instead of calling tools
# (observed verbatim from llama3.3: "Your function definitions do not
# fully cover the aspects of this task. Please enhance them."). They are
# training artifacts, not real answers, and must never reach the user.
CANNED_REFUSAL_PATTERNS = (
    "function definitions do not fully cover",
    "do not fully cover the aspects of this task",
    "please enhance them",
    "functions do not cover",
    "tools do not cover",
    # Observed with mistral-small3.2: a bare English give-up with no
    # tool calls ("It was not possible to generate a response for the
    # query."), delivered even for answerable Spanish questions.
    "not possible to generate a response",
    "unable to generate a response",
    "cannot generate a response",
)

# Final answers that merely narrate internal bookkeeping (observed:
# "La ubicación ha sido guardada correctamente... ¿Cuál es su consulta?"
# right after save_location_context, bouncing the question back to the
# user instead of querying the data).
PLUMBING_ECHO_PATTERNS = (
    "ha sido guardada",
    "ha sido guardado",
    "guardada correctamente",
    "guardado correctamente",
    "has been saved",
    "saved successfully",
    "puedo continuar con la pregunta",
    "continuar con la pregunta original",
    # Internal raster plumbing must never reach the user (observed:
    # "no tengo la información necesaria sobre el workspace y el
    # store para ese país").
    "workspace",
)

# Internal nudge after a plumbing echo: the context is saved, answer.
PLUMBING_RETRY_MESSAGE = (
    "You described internal bookkeeping, not an answer. The context is "
    "already saved: answer the user's ORIGINAL question NOW, calling "
    "the data tools you need with the ids from SESSION MEMORY. Never "
    "mention saving, memory or internal steps to the user, and never "
    "ask them to repeat their question."
)

# Internal nudge sent back to the model after a canned refusal. It only
# lives inside the current turn: app.py rebuilds the next turn's memory
# from Gradio's history, which keeps user/assistant text only.
REFUSAL_RETRY_MESSAGE = (
    "That was not an answer to the user. The available tools DO cover "
    "this request: the SESSION MEMORY already holds the resolved "
    "location/area, country and valid workspace/store pairs. Follow the "
    "skills' flows, call the tools you need NOW, and answer the user's "
    "question in their language. Never reply about function or tool "
    "definitions."
)

# Honest fallback (in the product's language) when the model repeats
# the canned refusal even after the corrective retry.
# Emitted directly by code (no LLM call), so it cannot adapt to the
# user's language at runtime: it is bilingual on purpose.
REFUSAL_FALLBACK_ANSWER = (
    "Lo siento, tuve un problema interno al procesar tu consulta en "
    "este intento. Por favor enviala de nuevo. / Sorry, I hit an "
    "internal problem processing your request this time. Please send "
    "it again."
)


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

        # Image files produced by tools during the CURRENT turn (e.g.
        # rendered maps). app.py attaches them to the answer; reset at
        # the start of every chat() call.
        self.last_images: list = []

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

        # Images belong to ONE turn only: clear leftovers from the
        # previous one before any tool runs.
        self.last_images = []

        self.memory.append(
            {
                "role": "user",
                "content": user_message,
            }
        )

        # Keep the MCP context open for the complete tool-calling loop so
        # every tools/call of this turn reuses one HTTP session.
        async with open_aclimate_session(self.settings.mcp_url) as (session, tools):
            # Merge the skills' LOCAL tools with the server's tools so the
            # model sees one flat tool list; the loop routes local names
            # in-process and everything else to the MCP server.
            all_tools = [*tools, *self._collect_local_tools()]

            logger.debug(
                "Tools: %s", [tool["function"]["name"] for tool in all_tools]
            )

            return await self._run_agent_loop(
                session=session,
                tools=all_tools,
            )

    def _collect_local_tools(self) -> list:
        """Gather every local tool definition declared by active skills.

        Returns:
            OpenAI-format tool definitions, in skill registration order.
        """
        local_tools: list = []

        # Loop: each skill contributes zero or more local tools.
        for skill in self.skills:
            local_tools.extend(skill.local_tools())

        return local_tools

    def _validate_mcp_call(self, tool_name: str, tool_arguments: dict):
        """Ask every active skill to pre-validate an MCP call.

        Args:
            tool_name: Name of the server tool about to be called.
            tool_arguments: Parsed arguments from the model.

        Returns:
            The first veto (an error-result dict) returned by a skill's
            ``validate_mcp_call``, or ``None`` when every skill allows
            the call. A skill that raises inside its validator is logged
            and skipped: a validator bug must never block real calls.
        """
        # Loop: first skill that vetoes wins (registration order).
        for skill in self.skills:
            try:
                veto = skill.validate_mcp_call(
                    tool_name=tool_name,
                    arguments=tool_arguments,
                    memory=self.state,
                )

            except Exception:
                # A broken validator is a bug in the skill, not a reason
                # to block the user's query: log and continue.
                logger.exception(
                    "validate_mcp_call failed in skill '%s'", skill.name
                )
                continue

            # A dict means this skill vetoed the call.
            if veto is not None:
                return veto

        return None

    def _annotate_mcp_result(self, tool_name: str, result: dict) -> dict:
        """Let active skills post-process a successful MCP result.

        Args:
            tool_name: Server tool that produced the result.
            result: The normalized result dict.

        Returns:
            The first annotation returned by a skill (registration
            order), or the original result. A skill that raises inside
            its annotator is logged and skipped: an annotation bug must
            never lose a real result.
        """
        # Loop: first skill that annotates wins (registration order).
        for skill in self.skills:
            try:
                annotated = skill.annotate_mcp_result(
                    tool_name=tool_name,
                    result=result,
                    memory=self.state,
                )

            except Exception:
                # A broken annotator is a bug in the skill, not a
                # reason to drop the server's result: log and continue.
                logger.exception(
                    "annotate_mcp_result failed in skill '%s'", skill.name
                )
                continue

            # A dict means this skill rewrote/annotated the result.
            if annotated is not None:
                return annotated

        return result

    def _find_skill_for_tool(self, tool_name: str):
        """Find the active skill that owns a local tool, if any.

        Args:
            tool_name: Name of the tool the model asked to call.

        Returns:
            The owning ``Skill`` instance, or ``None`` when the tool is
            not local (meaning it must be executed on the MCP server).
        """
        # Loop: first skill that declares the tool wins (names must be
        # unique across skills; registration order breaks ties).
        for skill in self.skills:
            if skill.owns_tool(tool_name):
                return skill

        return None

    async def _run_agent_loop(
        self,
        session: Any,
        tools: list,
    ) -> str:
        """Run the iterative tool-calling loop for one user turn.

        The system prompt is REBUILT on every iteration so the SESSION
        MEMORY block reflects the live state. Observed with the stale
        once-per-turn prompt: the model saved the coordinates, a tool
        note told it "the location is already in SESSION MEMORY", but
        the prompt it read still showed an empty memory — and it asked
        the user what the original question was.

        Args:
            session: Open MCP session (passed to ``execute_tool``).
            tools: OpenAI-format tool definitions for the LLM call.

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

        # Whether the one corrective retry after a canned tool-use
        # refusal has been spent this turn (never more than one).
        refusal_retried = False

        # Every call key ATTEMPTED this turn (executed, cached or
        # vetoed). A vetoed iteration whose calls are all new keys is
        # the model CORRECTING course, not cycling, and must not feed
        # the stall counter (observed: two successive vetoes, each
        # fixing one invented argument, aborted a converging turn).
        attempted_calls: set = set()

        # Names the rescue parser accepts: only real tools (MCP + local)
        # can be rescued from plain text, so quoted examples or data JSON
        # with made-up names are never executed by mistake.
        valid_tool_names = {
            tool.get("function", {}).get("name") for tool in tools
        }

        # Parameter schema per tool, used to auto-correct an argument the
        # model renamed (e.g. 'location_name' instead of 'name').
        tool_schemas = {
            tool.get("function", {}).get("name"): tool.get("function", {}).get(
                "parameters", {}
            )
            for tool in tools
        }

        # Loop: one iteration == one LLM call. Tool calls inside a single
        # response are all executed within the same iteration.
        for iteration in range(1, self.settings.max_iterations + 1):
            logger.debug("Agent iteration %s", iteration)
            logger.debug("Memory: %s", self.memory)

            # The system prompt is rebuilt EVERY iteration: tool calls
            # like save_location_context mutate the session state, and
            # the SESSION MEMORY block must show it within this turn.
            system_prompt = build_system_prompt(
                tools=tools,
                skills=self.skills,
                memory=self.state,
            )

            # Time the LLM call: anomalous latencies (e.g. a model
            # generating a very long give-up answer) show up in the log.
            llm_started = time.monotonic()

            # Provider-specific extras, built per call so models that do
            # not understand them never receive them. ``think=False`` asks
            # Ollama to skip the "thinking" phase of reasoning models
            # (qwen3, deepseek-r1, ...), recovering their latency.
            extra_llm_kwargs: dict[str, Any] = {}

            # Conditional: only attach ``think`` when the operator enabled
            # ACLIMATE_AGENT_DISABLE_THINKING in the environment.
            if self.settings.disable_thinking:
                extra_llm_kwargs["think"] = False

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
                **extra_llm_kwargs,
            )

            logger.debug(
                "LLM call for iteration %s took %.1fs",
                iteration,
                time.monotonic() - llm_started,
            )

            message = response.choices[0].message
            tool_calls = message.tool_calls or []

            # Some models emit tool calls as JSON text (bare, fenced in
            # ```json blocks, or embedded in prose) instead of using the
            # structured channel; rescue them before mistaking the text
            # for a final answer.
            if not tool_calls and message.content:
                rescued = self._extract_text_tool_calls(
                    message.content, valid_tool_names
                )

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

                # Non-answers (canned refusals, internal-bookkeeping
                # echoes) are never accepted: retry ONCE with the
                # matching corrective note; a repeat gets an honest
                # fallback so the artifact never reaches the user.
                retry_message = self._classify_non_answer(final_content)

                if retry_message is not None:
                    if (
                        not refusal_retried
                        and iteration < self.settings.max_iterations
                    ):
                        refusal_retried = True

                        logger.warning(
                            "Non-answer detected at iteration %s - "
                            "retrying with a corrective note: %s",
                            iteration,
                            final_content[:200],
                        )

                        self.memory.append(
                            {
                                "role": "assistant",
                                "content": final_content,
                            }
                        )
                        self.memory.append(
                            {
                                "role": "user",
                                "content": retry_message,
                            }
                        )
                        continue

                    logger.warning(
                        "Turn ended at iteration %s: non-answer "
                        "repeated - returning the honest fallback",
                        iteration,
                    )

                    self.memory.append(
                        {
                            "role": "assistant",
                            "content": REFUSAL_FALLBACK_ANSWER,
                        }
                    )

                    return REFUSAL_FALLBACK_ANSWER

                # Log how the turn ended and WHAT was answered: without
                # this, a model that gives up with an apology instead of
                # calling tools leaves no trace in the log.
                logger.info(
                    "Turn ended at iteration %s with a final answer: %s",
                    iteration,
                    final_content[:500],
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

            # Whether this iteration tried at least one call with
            # arguments never attempted before this turn.
            novel_attempt = False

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

                # Schema-driven normalization: fix the one-missing /
                # one-unknown argument rename case before validation,
                # caching and execution all see the arguments.
                tool_arguments = self._normalize_tool_arguments(
                    tool_name,
                    tool_arguments,
                    tool_schemas.get(tool_name),
                )

                call_key = self._build_call_key(tool_name, tool_arguments)

                # First time these exact arguments are tried this turn.
                if call_key not in attempted_calls:
                    novel_attempt = True
                    attempted_calls.add(call_key)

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
                    skill = self._find_skill_for_tool(tool_name)

                    # Local tools run in-process against the session
                    # memory; everything else goes to the MCP server.
                    if skill is not None:
                        logger.info(
                            "Executing local tool %s (skill '%s') with %s",
                            tool_name,
                            skill.name,
                            tool_arguments,
                        )

                        try:
                            result = skill.handle_tool(
                                tool_name=tool_name,
                                arguments=tool_arguments,
                                memory=self.state,
                                session=session,
                            )

                            # Async handlers (e.g. skills reading MCP
                            # resources) return a coroutine: await it.
                            if inspect.isawaitable(result):
                                result = await result

                        except Exception as exc:
                            # A skill bug must not kill the turn: convert
                            # it into a tool error the model can read.
                            logger.exception(
                                "Local tool %s failed", tool_name
                            )
                            result = {
                                "error": f"Error executing {tool_name}: {exc}",
                                "is_error": True,
                            }

                        # Local tools may also produce images (e.g.
                        # query_area_climate requesting a map): same
                        # path collection as the MCP branch.
                        result = self._collect_result_images(result)

                        # A local tool execution counts as progress and
                        # is cached (local tools are idempotent: saving
                        # the same context twice yields the same state).
                        made_progress = True
                        executed_calls[call_key] = result

                    else:
                        # Pre-flight: active skills may VETO an MCP call
                        # whose arguments violate an invariant (e.g.
                        # invented workspace/store). A veto is fed back
                        # to the model as a corrective tool error and
                        # the server is never contacted.
                        veto = self._validate_mcp_call(
                            tool_name, tool_arguments
                        )

                        if veto is not None:
                            logger.warning(
                                "Call to %s VETOED: %s",
                                tool_name,
                                veto.get("error"),
                            )
                            result = veto

                            # A veto is NEVER cached: it depends on the
                            # session state (e.g. "config not loaded"),
                            # not on the arguments. The correct recovery
                            # is to fix the state and REPEAT the call, so
                            # the repeat must re-validate instead of
                            # being served a stale veto. Vetoed calls do
                            # not count as progress either, so a model
                            # that repeats without fixing the state hits
                            # the stall guard.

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

                            # Image files (rendered maps) never enter
                            # the conversation: their paths move to
                            # last_images for the UI.
                            result = self._collect_result_images(result)

                            # Skills may append a directive note to a
                            # successful result (e.g. "these are only
                            # the ranges, now query the data").
                            if not result.get("is_error"):
                                result = self._annotate_mcp_result(
                                    tool_name, result
                                )

                            # Only a call that actually reached the
                            # server counts as progress and is cached
                            # for the repetition guard.
                            made_progress = True
                            executed_calls[call_key] = result

                    logger.debug("Result from %s: %s", tool_name, result)

                self.memory.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": self._serialize_tool_result(
                            tool_name, result
                        ),
                    }
                )

            # Stall bookkeeping: a new executed call resets the counter;
            # otherwise two quiet iterations in a row abort the turn.
            if made_progress:
                stalled_iterations = 0

            elif novel_attempt:
                # Only vetoed/failed calls, but with NEW arguments: the
                # model is correcting course (each veto message fixes
                # one thing), so the turn is allowed to continue; the
                # hard bound stays max_iterations.
                logger.info(
                    "Iteration %s had only rejected calls, but with new "
                    "arguments - not counted as stalled",
                    iteration,
                )

            else:
                stalled_iterations += 1

                logger.warning(
                    "Iteration %s produced no new tool calls (stalled=%s)",
                    iteration,
                    stalled_iterations,
                )

                if stalled_iterations >= 2:
                    logger.warning(
                        "Turn ended at iteration %s: stalled (no new "
                        "tool calls in 2 consecutive iterations)",
                        iteration,
                    )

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

        logger.warning(
            "Turn ended: max iterations (%s) reached without a final answer",
            self.settings.max_iterations,
        )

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

    def _serialize_tool_result(self, tool_name: str, result: dict) -> str:
        """Serialize a tool result for the conversation, capped in size.

        Args:
            tool_name: Tool the result came from (for the log line).
            result: The result dict to serialize.

        Returns:
            The JSON text of the result or, when it exceeds
            ``settings.max_tool_result_chars``, its truncated prefix plus
            a marker that tells the model the result was cut and how to
            get a smaller one.

        Why: one oversized result (e.g. a station search returning dozens
        of full records) would push the system prompt out of the model's
        context window — Ollama truncates from the top — and the agent
        would lose its identity and instructions mid-conversation.
        """
        serialized = json.dumps(result, ensure_ascii=False, default=str)
        limit = self.settings.max_tool_result_chars

        # Within budget: store the result as-is.
        if len(serialized) <= limit:
            return serialized

        logger.warning(
            "Result from %s truncated: %s chars (limit %s)",
            tool_name,
            len(serialized),
            limit,
        )

        return (
            serialized[:limit]
            + f'... [TRUNCATED: the tool result was too large '
            f'({len(serialized)} chars, limit {limit}). Retry YOURSELF '
            f'now with less data: detail="summary", a coarser temporality '
            f'(monthly instead of daily) or a shorter period. NEVER ask '
            f'the user to refine the query, and never mention internal '
            f'parameters to the user.]'
        )

    def _collect_result_images(self, result):
        """Move tool-produced image paths from a result to the UI side.

        Args:
            result: The tool result (any shape; only dicts carrying an
                ``images`` key are touched).

        Returns:
            The result, with ``images`` replaced by ``attached_images``
            plus the model-facing note. The paths are appended to
            ``self.last_images`` for app.py to attach to the answer —
            neither image data nor file paths ever reach the model.
        """
        # Non-dict results carry no images.
        if not isinstance(result, dict):
            return result

        images = result.pop("images", None)

        if images:
            self.last_images.extend(images)
            result["attached_images"] = len(images)
            result["note"] = (
                "The image is already attached to your final answer "
                "automatically. Describe briefly what it shows "
                "(variable, area, period) and finish. Never paste "
                "image data or file paths into the text."
            )

        return result

    @staticmethod
    def _is_canned_refusal(content: str) -> bool:
        """Detect a canned tool-use refusal masquerading as an answer.

        Args:
            content: The model's final text for an iteration.

        Returns:
            ``True`` when the text matches a known refusal pattern
            (``CANNED_REFUSAL_PATTERNS``), case-insensitively.
        """
        lowered = content.casefold()

        # Loop: any known pattern marks the text as a canned refusal.
        return any(
            pattern in lowered for pattern in CANNED_REFUSAL_PATTERNS
        )

    @staticmethod
    def _classify_non_answer(content: str):
        """Classify a final text that is not a real answer, if any.

        Two families are detected (both observed live): canned tool-use
        refusals, and echoes of internal bookkeeping ("la ubicación ha
        sido guardada... ¿cuál es su consulta?") that bounce the
        question back to the user.

        Args:
            content: The model's final text for an iteration.

        Returns:
            The corrective retry message to inject, or ``None`` when
            the text is an acceptable answer.
        """
        lowered = content.casefold()

        # Canned refusals take their own corrective message.
        if any(pattern in lowered for pattern in CANNED_REFUSAL_PATTERNS):
            return REFUSAL_RETRY_MESSAGE

        # Plumbing echoes take the back-to-the-question message.
        if any(pattern in lowered for pattern in PLUMBING_ECHO_PATTERNS):
            return PLUMBING_RETRY_MESSAGE

        return None

    @staticmethod
    def _extract_text_tool_calls(content: str, valid_tool_names: set) -> list:
        """Detect tool calls the model emitted as text instead of using
        the structured channel.

        Handles bare JSON, JSON inside ```json fenced blocks, and JSON
        objects embedded in prose. Recognized object shapes::

            {"type": "function", "name": "tool", "parameters": {...}}
            {"name": "tool", "parameters": {...}}
            {"name": "tool", "arguments": {...}}

        A candidate is rescued ONLY when its ``name`` matches a real tool
        (``valid_tool_names``), so quoted examples with invented names or
        plain data JSON are never executed by mistake.

        Args:
            content: The assistant message text.
            valid_tool_names: Names of every tool offered to the model
                this turn (MCP tools plus skill local tools).

        Returns:
            Rescued tool calls (deduplicated, in order of appearance), or
            ``[]`` when nothing in the text is a valid tool call.
        """
        decoder = json.JSONDecoder()
        rescued: list = []
        seen_keys: set = set()

        # Loop: every '{' that starts a JSON object whose first key is
        # "name" or "type" is a potential tool call; raw_decode parses the
        # complete object from that position, which works equally for bare
        # JSON, fenced blocks and objects surrounded by prose.
        for match in re.finditer(r'\{\s*"(?:name|type)"', content):
            try:
                obj, _ = decoder.raw_decode(content[match.start():])

            except json.JSONDecodeError:
                # Not a complete/valid object at this position: skip it.
                continue

            # The candidate must be a JSON object to be a tool call.
            if not isinstance(obj, dict):
                continue

            name = obj.get("name")
            arguments = obj.get("parameters", obj.get("arguments"))

            # A tool call needs a string name and a dict of arguments.
            if not isinstance(name, str) or not isinstance(arguments, dict):
                continue

            # Reject names that are not real tools this turn: this is the
            # safety filter that keeps quoted examples from running.
            if name not in valid_tool_names:
                continue

            # Deduplicate identical calls repeated in the same message
            # (models often paste the same JSON block twice).
            key = name + ":" + json.dumps(arguments, sort_keys=True, default=str)

            if key in seen_keys:
                continue

            seen_keys.add(key)
            rescued.append(_RescuedToolCall(name=name, arguments=arguments))

        return rescued

    @staticmethod
    def _normalize_tool_arguments(
        tool_name: str,
        arguments: dict,
        schema,
    ) -> dict:
        """Auto-correct ONE renamed argument using the tool's own schema.

        Models occasionally rename a parameter between runs (observed:
        'location_name' instead of 'name', 'country_id' instead of
        'country'). Instead of maintaining per-tool alias tables, the
        tool's published schema is compared against the call: when
        EXACTLY ONE required parameter is missing and EXACTLY ONE unknown
        key is present, the unknown key is renamed to the missing one.

        Any other mismatch (several missing, several unknown, nothing
        missing) is left untouched, so the server reports its real error
        and nothing ambiguous is ever "guessed".

        Args:
            tool_name: Tool being called (for the log line).
            arguments: Parsed arguments from the model.
            schema: The tool's JSON schema ({"properties", "required"}),
                or ``None``/empty when unknown.

        Returns:
            The (possibly fixed) arguments dict.
        """
        # Without a schema there is nothing to compare against.
        if not isinstance(schema, dict):
            return arguments

        properties = set(schema.get("properties") or {})

        # An empty declared parameter set means nothing to normalize.
        if not properties:
            return arguments

        required = schema.get("required") or []
        missing = [key for key in required if key not in arguments]
        unknown = [key for key in arguments if key not in properties]

        # Only the unambiguous case is corrected: one hole, one stray.
        if len(missing) == 1 and len(unknown) == 1:
            fixed = dict(arguments)
            fixed[missing[0]] = fixed.pop(unknown[0])

            logger.info(
                "Normalized argument '%s' -> '%s' for %s",
                unknown[0],
                missing[0],
                tool_name,
            )

            return fixed

        return arguments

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
