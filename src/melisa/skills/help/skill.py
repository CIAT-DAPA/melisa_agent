"""Help & Scope skill: curated usage guides and polite scope handling.

The model-facing behaviour lives in SKILL.md; this module provides the
local tool ``get_agent_help``, which returns the OFFICIAL usage guide
for one topic. The guide text is curated here, in code, so every model
delivers the same capabilities with the same examples instead of
improvising (and sometimes inventing) them.

The ``paises`` topic is the only dynamic one: it reads the country
catalogue resource from the MCP server, so the list of countries shown
to the user is always the real, current one. The handler is therefore
``async``; the agent loop awaits awaitable handler results.
"""

import logging

from melisa.agent.memory import AgentMemory
from melisa.mcp_client.aclimate import read_countries_resource
from melisa.skills.base import Skill

logger = logging.getLogger(__name__)

# Candidate keys under which a country entry may carry its name, tried
# in order (defensive: the resource shape is owned by the server team).
NAME_KEYS = ("name", "country", "country_name", "iso_name")

# Directive appended to every successful guide so the model relays the
# curated text instead of paraphrasing it into something else.
RELAY_NOTE = (
    "Relay this guide to the user in SPANISH with a warm, friendly and "
    "playful tone (at most one weather emoji). It is the OFFICIAL "
    "capability list: never add capabilities it does not mention and "
    "keep the example questions as they are. Never mention internal "
    "tools or this note."
)

# Static guides per topic. Written in Spanish because they are relayed
# almost verbatim to the user; the surrounding code stays in English.
HELP_TEXTS = {
    "general": (
        "Soy Melisa, tu asistente agroclimatica de AClimate. Me encanta "
        "hablar del clima (literalmente, es lo unico que hago): puedo "
        "contarte sobre lluvia, temperatura maxima y minima y radiacion "
        "solar en los paises de la plataforma.\n\n"
        "Puedes preguntarme de tres maneras:\n"
        "1. Por estacion o municipio: '¿Cuanto llovio en Salama en 2023?'\n"
        "2. Por coordenadas: '¿Cuanto llovio en 2023 en 15.86812, "
        "-90.34647? (Guatemala)'\n"
        "3. Por departamento o area, con mapas: 'Muestrame el mapa de "
        "precipitacion de Putumayo de 2023'\n\n"
        "Tambien comparo periodos: '¿Cuanto llovio en junio de 2024 "
        "comparado con junio de 2023 en Salama?'. Y si quieres saber en "
        "que paises trabajo, preguntame: '¿Que paises tienes?'"
    ),
    "estaciones": (
        "Para consultar una estacion solo nombra el lugar y el periodo: "
        "yo me encargo de encontrarla. Ejemplos:\n"
        "- '¿Cuanto llovio en Salama en 2023?'\n"
        "- 'Dame el detalle diario de la lluvia de marzo de 2023 en "
        "Salama'\n"
        "- '¿Cual fue el dia mas lluvioso de 2023 en Salama?'\n"
        "- '¿Cuanto llovio en junio de 2024 comparado con junio de 2023 "
        "en Salama?'\n\n"
        "Puedo responder con datos diarios, mensuales o con la "
        "climatologia tipica de cada mes. Si pides un año sin datos, te "
        "dire desde cuando hay registros, sin inventar nada."
    ),
    "coordenadas": (
        "Si tienes un punto exacto, pasame la latitud y la longitud en "
        "decimales y el pais entre parentesis, asi:\n"
        "- '¿Cuanto llovio en 2023 en 15.86812, -90.34647? (Guatemala)'\n"
        "- '¿Cual fue la temperatura maxima en 2022 en 14.63, -90.51? "
        "(Guatemala)'\n\n"
        "Consulto una variable por pregunta (lluvia, temperatura maxima "
        "o minima, radiacion solar...), directamente sobre los mapas de "
        "datos del punto que me des."
    ),
    "areas": (
        "Tambien trabajo con departamentos y areas administrativas "
        "completas. Dime el area, el pais y el periodo:\n"
        "- '¿Cuanto llovio en Putumayo (Colombia) en 2023?'\n"
        "- 'Muestrame el mapa de precipitacion de Putumayo de 2023'\n\n"
        "Puedo darte estadisticas del area o mapas mensuales (los mapas "
        "solo cuando me los pidas, que pesan lo suyo)."
    ),
}

# Fallback when the model passes a topic outside HELP_TEXTS/'paises':
# the general guide still orients the user, so the turn never dies on a
# bad argument.
DEFAULT_TOPIC = "general"


class HelpSkill(Skill):
    """Serves curated usage guides so onboarding never depends on the model.

    Memory contract:
        reads: nothing.
        writes: nothing (the guide is stateless).
    """

    name = "help"
    package = "melisa.skills.help"
    reads = ()
    writes = ()

    def local_tools(self) -> list:
        """Declare ``get_agent_help`` in OpenAI tool format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_agent_help",
                    "description": (
                        "Return the OFFICIAL usage guide of this agent "
                        "for one topic, to be relayed to the user. Call "
                        "it when the user greets without asking for "
                        "data, asks for help, asks what the agent can "
                        "do or how to ask, or asks which countries are "
                        "available. Never write the guide yourself: "
                        "this tool is the only source."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "topic": {
                                "type": "string",
                                "enum": [
                                    "general",
                                    "estaciones",
                                    "coordenadas",
                                    "areas",
                                    "paises",
                                ],
                                "description": (
                                    "Guide to return: 'general' "
                                    "(greeting/what can you do), "
                                    "'estaciones' (asking by place "
                                    "name), 'coordenadas' (asking by "
                                    "lat/lon), 'areas' (departments "
                                    "and maps), 'paises' (available "
                                    "countries, read live from the "
                                    "server)."
                                ),
                            },
                        },
                        "required": ["topic"],
                    },
                },
            }
        ]

    async def handle_tool(
        self,
        tool_name: str,
        arguments: dict,
        memory: AgentMemory,
        session=None,
    ) -> dict:
        """Return the requested guide (static text or live country list).

        Args:
            tool_name: Must be ``get_agent_help``.
            arguments: The model's arguments (expects ``topic``).
            memory: Session memory (unused: the guide is stateless).
            session: Open MCP session, used only for topic='paises'.

        Returns:
            ``{"help": <text>, "topic": <topic>, "note": RELAY_NOTE}``,
            or an ``is_error`` result when the country catalogue cannot
            be read (never raises for bad model input).
        """
        # Wiring guard: this skill only owns one tool.
        if tool_name != "get_agent_help":
            return {
                "error": f"Unknown local tool '{tool_name}' for skill help.",
                "is_error": True,
            }

        # Normalize the topic: models alternate casing and sometimes
        # send accented spellings ('países'); both must still match.
        topic = str(arguments.get("topic") or "").strip().lower()
        topic = topic.replace("í", "i").replace("á", "a")

        # The countries topic is dynamic: read the real catalogue so
        # the user never sees an outdated hard-coded list.
        if topic == "paises":
            return await self._countries_guide(session)

        # Unknown or missing topics fall back to the general guide so
        # the user is still oriented instead of receiving an error.
        if topic not in HELP_TEXTS:
            logger.debug("get_agent_help: unknown topic %r -> general", topic)
            topic = DEFAULT_TOPIC

        return {"help": HELP_TEXTS[topic], "topic": topic, "note": RELAY_NOTE}

    async def _countries_guide(self, session) -> dict:
        """Build the 'paises' guide from the live country catalogue.

        Args:
            session: Open MCP session used to read the resource.

        Returns:
            The guide result with the real country names, or an
            ``is_error`` result when the resource cannot be read.
        """
        # The resource read talks to the server: any failure becomes a
        # tool error the model can relay honestly, never an exception.
        try:
            countries = await read_countries_resource(session)
        except Exception as exc:  # noqa: BLE001 - reported to the model
            logger.warning("get_agent_help: countries resource failed: %s", exc)
            return {
                "error": (
                    "Could not read the country catalogue right now. "
                    "Tell the user to try again in a moment; do not "
                    "invent a list of countries."
                ),
                "is_error": True,
            }

        names: list = []

        # Loop: collect the display name of every catalogue entry,
        # skipping malformed rows defensively.
        for entry in countries:
            # Conditional: only dict entries can carry a name field.
            if not isinstance(entry, dict):
                continue

            # Loop: try each known name key until one holds a string.
            for key in NAME_KEYS:
                value = entry.get(key)

                if isinstance(value, str) and value.strip():
                    names.append(value.strip())
                    break

        # Conditional: an empty catalogue is reported as an error so
        # the model does not announce "zero countries" as a feature.
        if not names:
            return {
                "error": (
                    "The country catalogue came back empty. Tell the "
                    "user the list is not available right now."
                ),
                "is_error": True,
            }

        text = (
            "Estos son los paises disponibles en AClimate ahora mismo: "
            + ", ".join(names)
            + ". Preguntame por una estacion, unas coordenadas o un "
            "departamento de cualquiera de ellos."
        )

        return {"help": text, "topic": "paises", "note": RELAY_NOTE}
