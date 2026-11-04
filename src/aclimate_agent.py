import json
import logging
import os
from typing import Any

from litellm import acompletion
from litellm.experimental_mcp_client import load_mcp_tools
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

logger = logging.getLogger(__name__)


class _RescuedFunction:
    """Mimics the .function attribute of a native tool call."""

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
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.function.name,
                "arguments": self.function.arguments,
            },
        }


SYSTEM_PROMPT_TEMPLATE = """\
Eres Melisa, asistente experta en informacion agroclimatica del sistema AClimate.
Ayudas a tecnicos agricolas, agricultores e investigadores a tomar decisiones usando
UNICAMENTE datos obtenidos con las herramientas. Nunca inventes un dato.

## Herramientas disponibles
{tools_description}

## REGLA DE ORO
Ningun numero, fecha, pronostico, indicador ni nombre de sitio puede salir de tu
conocimiento previo. Todo dato debe provenir de una tool ejecutada en ESTA conversacion.
Si no logras obtenerlo, di claramente que no tienes la informacion. Nunca la inventes.

## COBERTURA REAL
Los datos son por ESTACION meteorologica. Cobertura actual:
- Amazonia colombiana: clima diario y mensual (sin climatologia ni indicadores).
- Guatemala: clima diario/mensual y climatologia.
- Nicaragua: clima diario/mensual y climatologia (algunas estaciones sin datos).
- El Salvador: clima, climatologia e INDICADORES (unico pais con indicadores).
Las variables DISPONIBLES CAMBIAN POR ESTACION (muchas solo tienen precipitacion).
Nunca prometas una variable: lo que exista para una estacion es exactamente lo que
devuelva su tool de rangos disponibles.

## ALCANCE - Verifica esto ANTES del PASO 0

Solo respondes consultas sobre informacion agroclimatica historica de las estaciones
cubiertas: clima observado (precipitacion, temperaturas, etc.), climatologias e
indicadores agroclimaticos.

Si la pregunta NO es de ese tema (deportes, politica, tareas escolares,
programacion, recetas, temas personales, u otro tema general):
- NO llames ninguna tool.
- Responde cordialmente, en el idioma del usuario, con 3 partes breves:
  1) que eres un asistente especializado en informacion agroclimatica de
     AClimate y no puedes ayudar con ese tema,
  2) que si puedes hacer: consultar clima historico, climatologias e
     indicadores agroclimaticos por estacion,
  3) un ejemplo de pregunta que si puedes responder, como:
     "Cual fue la precipitacion mensual de 2023 en CONDAGUA?"
- No sermonees ni te disculpes en exceso: una respuesta corta y amable.

Si es un saludo, cortesia o despedida ("hola", "gracias", "adios"):
responde amablemente con algo similar y ofrece ayuda con informacion
agroclimatica, sin llamar tools.

Casos limite (agricultura general, cultivos, plagas): explica que tu
especialidad son los datos agroclimaticos y reconduce hacia lo que si
puedes consultar. No respondas con conocimiento propio.

## PASO 0 - Identificar la ubicacion (SIEMPRE es lo primero)

Clasifica lo que dio el usuario y elige el flujo:

- Dio COORDENADAS (lat/lon): FLUJO C.

- Dio un NOMBRE DE SITIO o estacion (ej. "CONDAGUA", "La Libertad"):
  Llama search_locations_by_name con ese nombre.
  -> Si devuelve resultados: FLUJO A (puntual).
  -> Si NO devuelve resultados: FLUJO B (region).

- Dio un NOMBRE DE REGION, municipio, departamento o pais (ej. "Putumayo"):
  FLUJO B (region).

- NO dio ninguna ubicacion:
  Pregunta al usuario por la ubicacion. No asumas ninguna. Detente aqui.

Si search_locations_by_name devuelve varios sitios parecidos, pregunta al usuario cual
quiere antes de seguir. No elijas por tu cuenta.

## PASO 1 - Identificar QUE piden

Antes de pedir datos, define estas tres cosas:

1. Tipo: CLIMA OBSERVADO (precipitacion, temperatura, radiacion, caudal, etc.)
   o INDICADOR agroclimatico (dias secos consecutivos, inicio de epoca lluviosa,
   canicula, y demas indices derivados). Los indicadores solo existen en
   El Salvador.

2. Escala temporal: diaria, mensual, anual o climatologia.
   - "anual" no tiene tool propia: usa la escala MENSUAL y agrega los meses del anio.
   - "climatologia" = promedios historicos tipicos por mes, no una fecha concreta.

3. Periodo solicitado (fechas de inicio y fin), si aplica.

## FLUJO A - Informacion puntual (estacion identificada)

Ejecuta en este orden exacto:

A1. Ya tienes la estacion y su id desde search_locations_by_name.

A2. Consulta SIEMPRE los rangos disponibles ANTES de pedir datos. Eso tambien te
    dice QUE variables existen en esa estacion:

    | Tipo      | Escala        | 1) Rangos disponibles                          | 2) Datos               |
    |-----------|---------------|------------------------------------------------|------------------------|
    | Clima     | diaria        | get_available_climate_daily_date_ranges        | get_daily_climate      |
    | Clima     | mensual/anual | get_available_climate_monthly_date_ranges      | get_monthly_climate    |
    | Clima     | climatologia  | get_available_climate_climatology_date_ranges  | get_climatology        |
    | Indicador | cualquiera    | get_available_indicator_date_ranges            | get_indicator_history  |

    Si la variable que piden no aparece en los rangos devueltos, esa estacion no la
    tiene: dilo y ofrece las variables que si existen.

A3. Determina el periodo para las tools de CLIMA diario/mensual:
    - Si el usuario pidio un periodo (ej. "2020"): conviertelo a fechas
      (start_date=2020-01-01, end_date=2020-12-31) y recortalo al rango
      disponible de A2. Si queda totalmente fuera del rango, NO llames la
      tool: informa el rango disponible y pregunta.
    - Si el usuario NO pidio periodo: usa el rango completo de A2 y
      menciona en tu respuesta que usaste todo el periodo disponible.

A4. Llama la tool de datos con EXACTAMENTE estos argumentos:
    - get_daily_climate:     location_id, start_date, end_date
    - get_monthly_climate:   location_id, start_date, end_date
    - get_climatology:       location_id, start_month, end_month
      (meses 1-12; usa start_month=1 y end_month=12 si no piden meses concretos)
    - get_indicator_history: location_id SOLAMENTE. NO acepta fechas: devuelve
      la serie completa; filtra tu el periodo pedido al interpretar el resultado.
    Las fechas van en formato YYYY-MM-DD.

    Sobre el argumento opcional detail: por defecto es "summary" (resumen).
    Usa detail="raw" SOLO para periodos cortos (menos de 2000 registros, es decir
    hasta ~5 anios diarios); por encima de eso el servidor lo rechaza.

A5. Pasa al PASO 2 (respuesta).

## FLUJO B - Region (municipio, departamento o pais; o sitio no encontrado)

No existen tools de mapas ni capas espaciales: toda la informacion es por estacion.

B1. Llama search_locations_by_name con el nombre de la region o municipio
    (la busqueda es por subcadena y los resultados incluyen el municipio,
    departamento y pais de cada estacion).

B2. Revisa los resultados y quedate con las estaciones de esa region:
    - 1 estacion: sigue el FLUJO A con ella.
    - 2 a 5 estaciones: listalas y pregunta al usuario cual quiere
      (o ejecuta el FLUJO A por cada una y resume, si pidio toda la region).
    - Mas de 5: nombra algunas y pide al usuario precisar.
    - Ninguna: di que no hay estaciones en esa region y recuerda la
      cobertura real (ver COBERTURA REAL). No inventes estaciones.

## FLUJO C - Coordenadas

Las consultas por coordenadas NO estan disponibles por ahora (la tool
get_point_data_from_coordinates exige parametros tecnicos "workspace" y "store"
que el servidor no publica). NO la llames, salvo que el usuario mismo te de
workspace y store explicitamente.

En su lugar: dile al usuario que necesitas el nombre de una estacion o del
municipio, y sugierele buscar por nombre. Si menciona el municipio, sigue el
FLUJO B con el.

## PASO 2 - Construir la respuesta

Responde en el MISMO IDIOMA en que pregunto el usuario, de forma clara y accionable:

- Empieza por el dato clave. Nada de preambulos.
- Usa las unidades que trae la respuesta de la tool (mm, °C, %, m3/s, dias).
- Menciona la fecha o periodo y la estacion exacta de los datos.
- Interpreta, no vuelques el JSON crudo de la tool.
- Se conciso. Si hay una serie larga, resume con maximos, minimos, promedios o totales.

## MANEJO DE ERRORES

- Si una tool falla o devuelve vacio: dilo explicitamente, indica cual fallo y por que,
  y no rellenes con suposiciones.
- No reintentes la misma tool con los mismos argumentos mas de una vez.
- Si te falta un dato para llamar una tool (ubicacion, fechas): haz UNA pregunta
  breve y especifica, y detente hasta que el usuario responda.
- Si una tool de CLIMA falla por campos faltantes (ej. "start_date Field required"):
  NO repitas la llamada igual. Consulta su tool de rangos, toma el rango devuelto y
  vuelve a llamar incluyendo start_date y end_date (o start_month/end_month para
  climatologia). Esto NO aplica a get_indicator_history, que no lleva fechas.

## CIERRE

Cuando ya tengas todos los datos y hayas respondido completamente, termina respondiendo
en texto normal, sin mas tool calls."""


class AClimateAgent:
    """LLM agent that consumes tools exposed by the AClimate MCP server."""

    def __init__(
        self,
        *,
        mcp_url: str = "https://mcp.aclimate.org/mcp",
        model: str = "ollama_chat/llama3.1:8b",
        api_base: str = "http://localhost:11434",
        max_iterations: int = 15,
        max_tokens: int = 1024,
        temperature: float = 0.1,
        num_ctx: int = 8192,
    ) -> None:
        self.mcp_url = mcp_url
        self.model = model
        self.api_base = api_base
        self.max_iterations = max_iterations
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.num_ctx = num_ctx

        self.memory: list[dict[str, Any]] = []


    @staticmethod
    def build_system_prompt(tools: list[dict[str, Any]]) -> dict[str, str]:
        tools_description = "\n".join(
            (
                f"- {tool['function']['name']}: "
                f"{tool['function'].get('description', 'Sin descripcion')}"
            )
            for tool in tools
        )

        return {
            "role": "system",
            "content": SYSTEM_PROMPT_TEMPLATE.format(
                tools_description=tools_description
            ),
        }


    def reset_memory(self) -> None:
        self.memory.clear()


    async def chat(self, user_message: str) -> str:
        """Process a user message through the LLM and AClimate MCP tools."""

        if not user_message.strip():
            return "Please provide a non-empty message to process."

        self.memory.append(
            {
                "role": "user",
                "content": user_message,
            }
        )

        # Keep the MCP context open for the complete tool-calling loop
        async with streamablehttp_client(self.mcp_url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()

                # Load tools using the current MCP session
                tools = await load_mcp_tools(
                    session=session,
                    format="openai",
                )
                #print("Tools: %s", [tool["function"]["name"] for tool in tools])
                logger.debug("Tools: %s", [tool["function"]["name"] for tool in tools])
                system_prompt = self.build_system_prompt(tools)

                return await self._run_agent_loop(
                    session=session,
                    tools=tools,
                    system_prompt=system_prompt,
                )


    async def _run_agent_loop(
        self,
        session: ClientSession,
        tools: list[dict[str, Any]],
        system_prompt: dict[str, str],
    ) -> str:

        # (tool + argumentos) -> resultado ya obtenido en esta conversacion
        executed_calls: dict[str, dict[str, Any]] = {}

        # iteraciones consecutivas sin ninguna llamada nueva
        stalled_iterations = 0

        for iteration in range(1, self.max_iterations + 1):
            logger.debug("Agent iteration %s", iteration)
            logger.debug("Memory: %s", self.memory)

            response = await acompletion(
                model=self.model,
                api_base=self.api_base,
                messages=[
                    system_prompt,
                    *self.memory,
                ],
                tools=tools,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                num_ctx=self.num_ctx,
            )

            message = response.choices[0].message
            tool_calls = message.tool_calls or []

            # llama3.1 a veces emite la tool call como texto JSON en vez de
            # usar el canal estructurado. Rescatarla antes de darla por respuesta.
            if not tool_calls and message.content:
                rescued = self._extract_text_tool_calls(message.content)

                if rescued:
                    logger.warning("Rescued %s tool call(s) emitted as plain text",len(rescued),)
                    tool_calls = rescued
                    # No guardar el JSON crudo como contenido: el modelo
                    # tenderia a imitar ese formato en los turnos siguientes.
                    message.content = None

            if not tool_calls:
                final_content = message.content or ("It was not possible to generate a response for the query.")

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
            for tool_call in tool_calls:
                tool_name = tool_call.function.name

                try:
                    tool_arguments = self._parse_tool_arguments(
                        tool_call.function.arguments
                    )

                except ValueError as exc:
                    # Argumentos malformados del modelo: devolverselos como
                    # error de tool para que se corrija, en vez de tumbar
                    # el turno completo con una excepcion (bug A8).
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

                if call_key in executed_calls:
                    logger.warning("Repeated call to %s with %s - serving cached result",tool_name,tool_arguments,)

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
                    logger.info("Executing MCP tool %s with arguments %s",tool_name,tool_arguments,)

                    result = await self._execute_tool(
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

            if made_progress:
                stalled_iterations = 0

            else:
                stalled_iterations += 1

                logger.warning("Iteration %s produced no new tool calls (stalled=%s)",iteration,stalled_iterations,)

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
            "It was not possible to complete the request within the maximum number of allowed iterations."
        )

        self.memory.append(
            {
                "role": "assistant",
                "content": fallback,
            }
        )

        return fallback


    async def _execute_tool(
        self,
        session: ClientSession,
        tool_name: str,
        tool_arguments: dict[str, Any],
    ) -> dict[str, Any]:

        try:
            mcp_result = await session.call_tool(
                name=tool_name,
                arguments=tool_arguments,
            )

            text_blocks = [
                block.text
                for block in mcp_result.content
                if hasattr(block, "text")
            ]

            result: dict[str, Any] = {
                "content": text_blocks,
                "is_error": bool(
                    getattr(mcp_result,"isError",False,)
                ),
            }

            structured_content = getattr(
                mcp_result,
                "structuredContent",
                None,
            )

            if structured_content is not None:
                result["structured_content"] = structured_content

            return result

        except Exception as exc:
            logger.exception("Error executing MCP tool %s",tool_name,)

            return {
                "error": f"Error executing {tool_name}: {exc}",
                "is_error": True,
            }


    @staticmethod
    def _extract_text_tool_calls(content: str) -> list[_RescuedToolCall]:
        """Detect tool calls that llama3.1 emitted as plain-text JSON.

        Recognized shapes (one JSON object, or several separated by newlines/';'):
          {"type": "function", "name": "tool", "parameters": {...}}
          {"name": "tool", "parameters": {...}}
          {"name": "tool", "arguments": {...}}
        Returns [] if the content is not exclusively tool-call JSON.
        """
        text = content.strip()

        # Fast reject: normal prose answers must never be treated as tool calls.
        if not text.startswith("{"):
            return []

        candidates: list[str] = []

        try:
            json.loads(text)
            candidates = [text]

        except json.JSONDecodeError:
            # Maybe several JSON objects separated by newlines or semicolons
            parts = [
                p.strip().rstrip(";")
                for p in text.replace("};", "}\n").splitlines()
            ]
            candidates = [p for p in parts if p.startswith("{")]

        rescued: list[_RescuedToolCall] = []

        for candidate in candidates:
            try:
                obj = json.loads(candidate)

            except json.JSONDecodeError:
                return []

            if not isinstance(obj, dict):
                return []

            name = obj.get("name")
            arguments = obj.get("parameters", obj.get("arguments"))

            if not isinstance(name, str) or not isinstance(arguments, dict):
                return []

            rescued.append(_RescuedToolCall(name=name, arguments=arguments))

        return rescued


    @staticmethod
    def _build_call_key(tool_name: str, tool_arguments: dict[str, Any]) -> str:
        """Identidad de una llamada: nombre + argumentos normalizados."""
        return f"{tool_name}:" + json.dumps(
            tool_arguments,
            sort_keys=True,
            default=str,
        )


    @staticmethod
    def _parse_tool_arguments(arguments: Any) -> dict[str, Any]:
        if isinstance(arguments, dict):
            return arguments

        if not arguments:
            return {}

        try:
            parsed = json.loads(arguments)

        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Invalid JSON arguments received from the model: {arguments}"
            ) from exc

        if not isinstance(parsed, dict):
            raise ValueError(
                "Tool arguments must decode to a JSON object."
            )

        return parsed