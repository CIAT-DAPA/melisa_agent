"""Spatial Analysis skill: climate over administrative areas.

The model-facing behaviour lives in SKILL.md. The server resolves the
polygon itself (``get_polygon_climate_stats`` / ``get_polygon_climate_map``
take ``layer`` + ``description`` and run the same search as
``find_admin_area``), so this skill:

1. resolves the area IN CODE (``resolve_area`` local tool): it lists
   the administrative layers, tries the country's layers level by
   level with ``find_admin_area`` and saves the match — the model never
   sees the raw layer catalogue (observed: llama3.3 dumped the 31
   layers to the user as if they were the answer and lost the turn);
2. keeps ``save_area_context`` as the manual save path; and
3. vetoes polygon calls whose area was not resolved first, whose
   layer/description do not match the saved area, or whose raster
   arguments violate the shared layer invariants (workspace/store from
   the country configuration, temporality match, date formats).
"""

import logging

from melisa.agent.memory import AgentMemory
from melisa.mcp_client.aclimate import execute_tool, read_countries_resource
from melisa.skills.base import Skill
from melisa.skills.point_data_guard import (
    DATE_PATTERN,
    MONTH_PATTERN,
    collect_layer_pairs,
    validate_layer_call,
)

logger = logging.getLogger(__name__)

# Hard cap of find_admin_area attempts per resolve_area call, so a name
# that exists nowhere cannot trigger one search per published layer.
MAX_FIND_ATTEMPTS = 8

# The variable aliases are shared with the other query wrappers.
from melisa.skills.raster_query import VARIABLE_ALIASES  # noqa: E402

# MCP tools that query raster data clipped to an administrative area;
# both take the same (layer, description, workspace, store, dates) shape.
POLYGON_TOOLS = (
    "get_polygon_climate_stats",
    "get_polygon_climate_map",
)


def _unwrap_result(tool_result):
    """Extract the payload of an ``execute_tool`` result.

    Args:
        tool_result: The dict ``execute_tool`` returned.

    Returns:
        The content under ``structured_content.result`` (the server's
        envelope), the ``structured_content`` itself when there is no
        envelope, or ``None`` on errors.
    """
    # Errors carry no usable payload.
    if not isinstance(tool_result, dict) or tool_result.get("is_error"):
        return None

    structured = tool_result.get("structured_content")

    # The server wraps list results as {"result": [...]}.
    if isinstance(structured, dict) and "result" in structured:
        return structured["result"]

    return structured


def _candidate_layers(entries, country, iso2=None) -> list:
    """Select and order the country's administrative layers.

    A layer belongs to the country when its ``prefix`` matches the
    country NAME ("guatemala" ~ GUATEMALA, "salvador" ~ EL SALVADOR) or
    its ISO2 code ("pe" ~ PERU, "ao" ~ ANGOLA). The selected layers are
    ordered by subdivision level, LOWEST FIRST (level 0, then 1, 2...).

    Args:
        entries: Rows returned by ``list_admin_area_layers``.
        country: Country name from the request.
        iso2: The country's ISO2 code from the catalogue, when known.

    Returns:
        Layer names to try, in order, capped at ``MAX_FIND_ATTEMPTS``.
    """
    country_key = str(country or "").strip().casefold()
    iso2_key = str(iso2 or "").strip().casefold()
    matching: list = []

    # Loop: keep only well-formed rows whose prefix names this country.
    for entry in entries or []:
        # Skip malformed rows defensively.
        if not isinstance(entry, dict) or not entry.get("layer"):
            continue

        prefix = str(entry.get("prefix") or "").casefold()

        if not prefix:
            continue

        # Match by name containment or by exact ISO2 code.
        by_name = country_key and (
            prefix in country_key or country_key in prefix
        )
        by_iso2 = iso2_key and prefix == iso2_key

        if by_name or by_iso2:
            matching.append(entry)

    def level_key(entry) -> int:
        """Sort key: lowest numeric level first, unknown levels last."""
        level = entry.get("level")
        return level if isinstance(level, int) else 99

    ordered = sorted(matching, key=level_key)

    return [entry["layer"] for entry in ordered][:MAX_FIND_ATTEMPTS]


def _match_name(row, fallback) -> str:
    """Extract the display name of one matched area row.

    The name is what the polygon tools search by (``description``), so
    the EXACT stored spelling matters. Real layers keep it under
    ``properties`` (geoBoundaries uses ``shapeName``).

    Args:
        row: One entry of the ``matches`` list (normally a dict).
        fallback: Name to return when the row carries none.

    Returns:
        The best name found, or ``fallback``.
    """
    # Non-dict rows (defensive) are rendered as-is.
    if not isinstance(row, dict):
        return str(row) if row else str(fallback)

    # The name fields live either at the top level or under properties.
    sources = [row, row.get("properties") or {}]

    # Loop: first name-like key wins, properties preferred last-to-first
    # order kept simple: top level first, then properties.
    for source in sources:
        for key in ("shapeName", "NAME", "name", "description", "title"):
            value = source.get(key)

            if isinstance(value, str) and value.strip():
                return value.strip()

    return str(fallback)


def _interpret_find_result(payload, area_name):
    """Read a ``find_admin_area`` payload into (matches, names).

    The payload shape is tolerated in three forms: the real summary
    dict ({"total_matches", "matches": [...]}), a bare list of area
    rows, or a text message (negative texts mean no match).

    Args:
        payload: Unwrapped result of one ``find_admin_area`` call.
        area_name: The requested area (fallback matched name).

    Returns:
        ``(count, names)`` — how many areas matched and their names
        (best effort). ``(0, [])`` means no match in that layer.
    """
    # Real summary form: {"layer", "description", "total_matches",
    # "matches": [{"properties": {"shapeName": ...}, ...}]}.
    if isinstance(payload, dict) and "matches" in payload:
        matches = payload.get("matches") or []
        count = payload.get("total_matches")

        if not isinstance(count, int):
            count = len(matches)

        names = [_match_name(row, area_name) for row in matches]

        return (count, names)

    # List form (tolerated): each row is one matched area.
    if isinstance(payload, list):
        names = [_match_name(row, area_name) for row in payload]

        return (len(payload), names)

    # Text form: a negative phrase (or empty text) means no match. The
    # server's own wording starts with "No ..." ("No administrative
    # area in layer ... matches ..."), so any text opening with "no "
    # counts as negative — the old narrow phrase list mis-read exactly
    # that message as a match and saved a bogus area.
    if isinstance(payload, str):
        lowered = payload.strip().casefold()

        if not lowered or lowered.startswith("no ") or (
            "no se encontr" in lowered or "not found" in lowered
        ):
            return (0, [])

        return (1, [area_name])

    # Any other non-empty payload counts as one opaque match.
    return (1, [area_name]) if payload else (0, [])


def _normalize(text) -> str:
    """Case/space-insensitive comparison key for area names and layers.

    Args:
        text: Any value the model sent (normally a string).

    Returns:
        The trimmed, casefolded string (empty for ``None``).
    """
    return str(text).strip().casefold() if text is not None else ""


class SpatialAnalysisSkill(Skill):
    """Serves climate requests over administrative areas (polygons).

    Memory contract:
        reads: location_type, area_name, area_layer, country,
            country_config, detail_level.
        writes: location_type, location_format, country, area_name,
            area_layer (via ``save_area_context``).
    """

    name = "spatial_analysis"
    package = "melisa.skills.spatial_analysis"
    reads = (
        "location_type",
        "area_name",
        "area_layer",
        "country",
        "country_config",
        "detail_level",
    )
    writes = (
        "location_type",
        "location_format",
        "country",
        "area_name",
        "area_layer",
    )

    def local_tools(self) -> list:
        """Declare the area local tools (resolve, query, manual save)."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "query_area_climate",
                    "description": (
                        "Query climate data over the administrative "
                        "area saved in the session memory (resolve_area "
                        "first). It picks the right raster layer by "
                        "itself. Use output='stats' for numbers and "
                        "output='map' ONLY when the user explicitly "
                        "asks for a map."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "area_name": {
                                "type": "string",
                                "description": (
                                    "Area name as the user wrote it "
                                    "(e.g. 'Putumayo'); the area is "
                                    "resolved and saved automatically. "
                                    "Omit it to reuse the saved one."
                                ),
                            },
                            "country": {
                                "type": "string",
                                "description": (
                                    "Country the area belongs to."
                                ),
                            },
                            "variable": {
                                "type": "string",
                                "description": (
                                    "Climate variable: prec, tmax, tmin, "
                                    "rad or et0."
                                ),
                            },
                            "temporality": {
                                "type": "string",
                                "enum": [
                                    "daily",
                                    "monthly",
                                    "annual",
                                    "climatology",
                                ],
                                "description": (
                                    "monthly by default; climatology for "
                                    "typical/no-period questions."
                                ),
                            },
                            "start_date": {
                                "type": "string",
                                "description": (
                                    "YYYY-MM-DD; for climatology a month "
                                    "in MM format ('01'..'12')."
                                ),
                            },
                            "end_date": {
                                "type": "string",
                                "description": (
                                    "Same format as start_date; optional."
                                ),
                            },
                            "output": {
                                "type": "string",
                                "enum": ["stats", "map"],
                                "description": (
                                    "stats (default) or map (only on "
                                    "explicit request)."
                                ),
                            },
                        },
                        "required": [
                            "variable",
                            "temporality",
                            "start_date",
                        ],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "resolve_area",
                    "description": (
                        "Resolve an administrative area (department, "
                        "municipality, region) and save it into the "
                        "session memory. It finds the right GeoServer "
                        "layer by itself. Call it once per area change, "
                        "BEFORE any polygon climate tool."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "area_name": {
                                "type": "string",
                                "description": (
                                    "Area name as the user wrote it, e.g. "
                                    "'Baja Verapaz'."
                                ),
                            },
                            "country": {
                                "type": "string",
                                "description": (
                                    "Country the area belongs to, e.g. "
                                    "'GUATEMALA'."
                                ),
                            },
                        },
                        "required": ["area_name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "save_area_context",
                    "description": (
                        "Persist the administrative area resolved with "
                        "find_admin_area into the session memory. Call it "
                        "once per area change, after confirming the area "
                        "exists in a layer. It replaces the previously "
                        "saved location."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "area_name": {
                                "type": "string",
                                "description": (
                                    "Area name exactly as matched by "
                                    "find_admin_area."
                                ),
                            },
                            "layer": {
                                "type": "string",
                                "description": (
                                    "GeoServer layer the area was found in "
                                    "(from list_admin_area_layers)."
                                ),
                            },
                            "country": {
                                "type": "string",
                                "description": "Country the area belongs to.",
                            },
                        },
                        "required": ["area_name", "layer"],
                    },
                },
            }
        ]

    def handle_tool(
        self,
        tool_name: str,
        arguments: dict,
        memory: AgentMemory,
        session=None,
    ) -> dict:
        """Validate and store the resolved administrative area.

        Args:
            tool_name: Must be ``save_area_context``.
            arguments: The model's arguments for the call.
            memory: Session memory to update.

        Returns:
            ``{"saved": True, ...}`` echoing the stored context, or an
            ``is_error`` result describing what was invalid.
        """
        # resolve_area and query_area_climate are asynchronous (they
        # call MCP tools themselves): the loop awaits the coroutine.
        if tool_name == "resolve_area":
            return self._resolve_area(arguments, memory, session)

        if tool_name == "query_area_climate":
            return self._query_area_climate(arguments, memory, session)

        # Wiring guard: the only other local tool is save_area_context.
        if tool_name != "save_area_context":
            return {
                "error": (
                    f"Unknown local tool '{tool_name}' for skill "
                    f"spatial_analysis."
                ),
                "is_error": True,
            }

        area_name = str(arguments.get("area_name") or "").strip()
        layer = str(arguments.get("layer") or "").strip()

        # Both identifiers are required: the polygon tools take exactly
        # this (layer, description) pair, so an empty one is unusable.
        if not area_name or not layer:
            return {
                "error": (
                    "save_area_context requires both 'area_name' and "
                    "'layer', exactly as resolved with "
                    "list_admin_area_layers + find_admin_area. Example: "
                    "save_area_context(area_name='Baja Verapaz', "
                    "layer='<layer from list_admin_area_layers>', "
                    "country='GUATEMALA')."
                ),
                "is_error": True,
            }

        # Validation passed: replace the previous location entirely
        # (same replacement semantics as save_location_context).
        memory.reset_location()
        memory.location_type = "area"
        memory.location_format = "spatial"
        memory.country = arguments.get("country")
        memory.area_name = area_name
        memory.area_layer = layer

        logger.info(
            "Area saved: name=%s layer=%s country=%s",
            area_name,
            layer,
            memory.country,
        )

        result = {
            "saved": True,
            "location_type": "area",
            "location_format": "spatial",
            "area_name": area_name,
            "area_layer": layer,
            "country": memory.country,
        }

        # Remind the model to resolve the country when it was omitted.
        if not memory.country:
            result["note"] = (
                "country was not provided; ask the user which country "
                "this area belongs to."
            )

        return result

    async def _resolve_area(
        self,
        arguments: dict,
        memory: AgentMemory,
        session,
    ) -> dict:
        """Resolve an administrative area in code and persist it.

        Lists the administrative layers, tries the country's candidate
        layers in order with ``find_admin_area`` and saves the first
        layer with matches. The model receives a compact result — the
        raw layer catalogue never enters the conversation.

        Args:
            arguments: ``area_name`` (required) and ``country``.
            memory: Session memory to update on success.
            session: Open MCP session used for the server calls.

        Returns:
            ``{"saved": True, ...}`` on a single match; a matches list
            (NOT saved) when the name is ambiguous; an ``is_error``
            result when the area is nowhere to be found.
        """
        area_name = str(arguments.get("area_name") or "").strip()
        country = arguments.get("country") or memory.country

        # Without a name there is nothing to resolve.
        if not area_name:
            return {
                "error": (
                    "resolve_area requires 'area_name', e.g. "
                    "resolve_area(area_name='Baja Verapaz', "
                    "country='GUATEMALA')."
                ),
                "is_error": True,
            }

        # STEP 1 of the flow: the country is mandatory. Without it the
        # layers cannot be filtered, so the model must ask the user.
        if not country or not str(country).strip():
            return {
                "error": (
                    "resolve_area requires the country and none is in "
                    "the session memory. Ask the user which country the "
                    "area belongs to and STOP; then call resolve_area "
                    "again with it."
                ),
                "is_error": True,
            }

        country = str(country).strip()

        # Without an MCP session the layers cannot be listed; this only
        # happens on a wiring bug, but it must not crash the turn.
        if session is None:
            return {
                "error": "No MCP session available to resolve the area.",
                "is_error": True,
            }

        # STEP 2: the country configuration (name, iso2, raster layers)
        # is loaded IN CODE when not already in memory, so the model
        # never needs a separate load_country_config call for areas.
        config = memory.country_config

        if not isinstance(config, dict) or not self._config_matches(
            config, country
        ):
            config = await self._load_country_entry(session, country)

            # Unknown country: report what the catalogue covers.
            if isinstance(config, dict) and config.get("is_error"):
                return config

            memory.country_config = config

        iso2 = self._entry_iso2(config)

        layers_result = await execute_tool(
            session=session,
            tool_name="list_admin_area_layers",
            tool_arguments={},
        )
        entries = _unwrap_result(layers_result)

        # The layer catalogue is the ground truth: without it the area
        # cannot be verified against any layer.
        if not isinstance(entries, list) or not entries:
            return {
                "error": (
                    "Could not list the administrative layers from the "
                    "server, so the area cannot be resolved right now."
                ),
                "is_error": True,
            }

        # STEP 3: the country's layers, matched by name or ISO2 and
        # ordered by level (0 first, then 1, 2...).
        candidates = _candidate_layers(entries, country, iso2)

        # A country with no administrative layers cannot serve areas.
        if not candidates:
            return {
                "error": (
                    f"No administrative layers are published for "
                    f"'{country}', so areas there cannot be resolved. "
                    f"Tell the user and offer the station flow "
                    f"(search_locations_by_name) instead."
                ),
                "is_error": True,
            }

        # Loop: first layer where the name matches wins; country-prefix
        # layers are tried before the generic fallback ones.
        for layer in candidates:
            find_result = await execute_tool(
                session=session,
                tool_name="find_admin_area",
                tool_arguments={"layer": layer, "description": area_name},
            )

            # A failing layer is skipped, not fatal: the next candidate
            # may still hold the area.
            if not isinstance(find_result, dict) or find_result.get(
                "is_error"
            ):
                continue

            payload = _unwrap_result(find_result)
            count, names = _interpret_find_result(payload, area_name)

            # Every attempt is logged: when the data tools later
            # disagree with this resolution, the raw payload says why.
            logger.debug(
                "resolve_area: layer=%s matches=%s payload=%.300s",
                layer,
                count,
                payload,
            )

            # No match in this layer: try the next candidate.
            if count == 0:
                continue

            # Ambiguous name: report the options WITHOUT saving, so the
            # model asks the user instead of picking silently.
            if count > 1:
                return {
                    "saved": False,
                    "matches": names[:10],
                    "note": (
                        f"{count} areas match '{area_name}' in layer "
                        f"'{layer}'. Ask the user which one they mean, "
                        f"then call resolve_area again with that exact "
                        f"name."
                    ),
                }

            matched_name = names[0] if names else area_name

            # Single match: persist it (same replacement semantics as
            # save_location_context — the old location is dropped).
            memory.reset_location()
            memory.location_type = "area"
            memory.location_format = "spatial"
            memory.country = country
            memory.area_name = matched_name
            memory.area_layer = layer

            logger.info(
                "Area resolved: name=%s layer=%s country=%s",
                matched_name,
                layer,
                country,
            )

            # The valid raster pairs travel WITH the result, so the
            # model copies real workspace/store values immediately.
            pairs = collect_layer_pairs(memory.country_config or {})
            pairs_text = "; ".join(
                f"{ws}/{st} ({temp})"
                for (ws, st), temp in sorted(pairs.items())
            )

            return {
                "saved": True,
                "location_type": "area",
                "area_name": matched_name,
                "area_layer": layer,
                "country": country,
                "note": (
                    "Area saved. Query the polygon tools with "
                    f"layer='{layer}' and description='{matched_name}' "
                    f"EXACTLY, copying workspace/store from these "
                    f"published pairs (temporality): {pairs_text}."
                ),
            }

        # No candidate layer held the area: tell the model plainly so
        # it reports it and offers the station flow.
        return {
            "error": (
                f"No administrative area matching '{area_name}' was "
                f"found in the available layers. Tell the user and "
                f"offer the station flow (search_locations_by_name) "
                f"instead. Do not invent areas or layers."
            ),
            "is_error": True,
        }

    async def _query_area_climate(
        self,
        arguments: dict,
        memory: AgentMemory,
        session,
    ) -> dict:
        """Query climate over the saved area, assembling the call in code.

        The model only provides WHAT it needs (variable, temporality,
        period, stats or map); layer/description come from the saved
        area and workspace/store from the country configuration.
        Observed: llama3.3 cannot assemble the 7-argument polygon call
        even with the exact values served in the veto messages.

        Args:
            arguments: variable, temporality, start_date, optional
                end_date and output ("stats" default, "map").
            memory: Session memory (area + country configuration).
            session: Open MCP session used for the server call.

        Returns:
            The polygon tool's result (images included for the loop to
            collect), or an ``is_error`` result with the correction.
        """
        # The area must be resolved; with 'area_name' in the call it is
        # resolved INLINE (same code path as resolve_area), so the
        # whole area flow is ONE model call. Observed without this:
        # told to call resolve_area first, the model asked the USER to
        # confirm the area it already had in front of it.
        area_name = str(arguments.get("area_name") or "").strip()

        if (not memory.area_name or not memory.area_layer) and area_name:
            resolved = await self._resolve_area(
                {
                    "area_name": area_name,
                    "country": arguments.get("country"),
                },
                memory,
                session,
            )

            # Ambiguity or failure is returned as is (ask the user /
            # offer stations); a save falls through to the query.
            if not resolved.get("saved"):
                return resolved

        if not memory.area_name or not memory.area_layer:
            return {
                "error": (
                    "Rejected: no administrative area is saved in the "
                    "session memory. Repeat this call adding area_name="
                    "'<the area the user named>' and country="
                    "'<COUNTRY>' — the area is resolved automatically. "
                    "Never ask the user to confirm an area they "
                    "already named."
                ),
                "is_error": True,
            }

        if not isinstance(memory.country_config, dict):
            return {
                "error": (
                    "The country configuration is not in memory. Call "
                    "resolve_area again (it loads the configuration), "
                    "then repeat this call."
                ),
                "is_error": True,
            }

        # Without an MCP session nothing can be queried; wiring bug.
        if session is None:
            return {
                "error": "No MCP session available to query the area.",
                "is_error": True,
            }

        temporality = str(arguments.get("temporality") or "monthly").strip()
        variable = str(arguments.get("variable") or "").strip().casefold()
        variable = VARIABLE_ALIASES.get(variable, variable)

        pairs = collect_layer_pairs(memory.country_config)

        # The layer for this request: matching temporality AND a store
        # that ends with the variable's short name (the server's naming
        # convention, e.g. climate_historical_monthly_co_prec).
        chosen = None

        # Loop: first pair satisfying both conditions wins.
        for (workspace, store), pair_temporality in sorted(pairs.items()):
            if pair_temporality != temporality:
                continue

            if store.casefold().endswith("_" + variable):
                chosen = (workspace, store)
                break

        # No layer for that variable/temporality: list what EXISTS so
        # the model offers real options instead of inventing.
        if chosen is None:
            available = sorted(
                {
                    f"{st.casefold().rsplit('_', 1)[-1]} ({temp})"
                    for (ws, st), temp in pairs.items()
                    if temp
                }
            )

            return {
                "error": (
                    f"No raster layer exists for variable="
                    f"'{arguments.get('variable')}' with temporality="
                    f"'{temporality}' in this country. Available "
                    f"variable (temporality) combinations: "
                    f"{', '.join(available)}. Pick one of those."
                ),
                "is_error": True,
            }

        start_date = str(arguments.get("start_date") or "").strip()
        end_raw = arguments.get("end_date")
        end_date = str(end_raw).strip() if end_raw else None

        # Date formats by temporality, validated BEFORE the server call
        # (same rules the shared guard enforces).
        if temporality == "climatology":
            if not MONTH_PATTERN.match(start_date) or (
                end_date and not MONTH_PATTERN.match(end_date)
            ):
                return {
                    "error": (
                        "With temporality='climatology' the dates are "
                        "months in MM format, e.g. start_date='01', "
                        "end_date='12' for the full year."
                    ),
                    "is_error": True,
                }

        elif not DATE_PATTERN.match(start_date) or (
            end_date and not DATE_PATTERN.match(end_date)
        ):
            return {
                "error": (
                    f"With temporality='{temporality}' the dates must "
                    f"be YYYY-MM-DD, e.g. start_date='2023-01-01', "
                    f"end_date='2023-12-31'."
                ),
                "is_error": True,
            }

        # Maps only when the model explicitly asked for them.
        tool_name = (
            "get_polygon_climate_map"
            if str(arguments.get("output") or "stats") == "map"
            else "get_polygon_climate_stats"
        )

        tool_arguments = {
            "layer": memory.area_layer,
            "description": memory.area_name,
            "workspace": chosen[0],
            "store": chosen[1],
            "start_date": start_date,
            "temporality": temporality,
        }

        # end_date is optional in the polygon tools' schema.
        if end_date:
            tool_arguments["end_date"] = end_date

        logger.info(
            "query_area_climate -> %s with %s", tool_name, tool_arguments
        )

        # The result is returned AS IS: the agent loop collects any
        # image paths and serializes the rest for the model.
        return await execute_tool(
            session=session,
            tool_name=tool_name,
            tool_arguments=tool_arguments,
        )

    @staticmethod
    def _config_matches(config: dict, country: str) -> bool:
        """Check whether a loaded configuration is for this country.

        Args:
            config: The country entry currently in memory.
            country: Country name requested now.

        Returns:
            ``True`` when the entry's name matches, case-insensitively.
        """
        # Loop: the catalogue has spelled the name under several keys.
        for key in ("name", "country", "country_name"):
            value = config.get(key)

            if isinstance(value, str) and value.strip():
                return value.strip().casefold() == country.strip().casefold()

        return False

    @staticmethod
    def _entry_iso2(config) -> str:
        """Extract the ISO2 code of a country entry, when present.

        Args:
            config: The country entry from the catalogue.

        Returns:
            The ISO2 code ("GT", "PE"...), or "" when the catalogue
            does not carry one (name matching still applies).
        """
        # Non-dict configs (defensive) carry no code.
        if not isinstance(config, dict):
            return ""

        # Loop: tolerate the known spellings of the ISO2 field.
        for key in ("iso2", "country_iso2", "iso2_code", "iso"):
            value = config.get(key)

            if isinstance(value, str) and value.strip():
                return value.strip()

        return ""

    @staticmethod
    async def _load_country_entry(session, country: str):
        """Load one country's catalogue entry from the MCP resource.

        Same source load_country_config uses, executed in code so the
        model does not need an extra tool call in the area flow.

        Args:
            session: Open MCP session.
            country: Country name to match, case-insensitively.

        Returns:
            The matching entry dict, or an ``is_error`` result naming
            the available countries when nothing matches.
        """
        try:
            countries = await read_countries_resource(session)

        except Exception as exc:
            # Resource missing or unparseable: report it to the model.
            logger.exception("Could not read the countries resource")

            return {
                "error": f"Could not read the countries catalogue: {exc}",
                "is_error": True,
            }

        requested = country.strip().casefold()
        available: list = []

        # Loop: first case-insensitive name match wins.
        for entry in countries:
            # Skip malformed entries defensively.
            if not isinstance(entry, dict):
                continue

            name = str(
                entry.get("name")
                or entry.get("country")
                or entry.get("country_name")
                or ""
            ).strip()
            available.append(name)

            if name and name.casefold() == requested:
                return entry

        return {
            "error": (
                f"Country '{country}' is not in the catalogue. "
                f"Available countries: "
                f"{', '.join(n for n in available if n)}."
            ),
            "is_error": True,
        }

    def validate_mcp_call(
        self,
        tool_name: str,
        arguments: dict,
        memory: AgentMemory,
    ):
        """Veto polygon climate calls whose area or layers are unverified.

        Args:
            tool_name: MCP tool about to be called.
            arguments: Parsed arguments from the model.
            memory: Session memory (read-only).

        Returns:
            ``None`` to allow, or an error-result dict with a corrective
            message.
        """
        # Only the polygon climate tools are guarded by this skill.
        if tool_name not in POLYGON_TOOLS:
            return None

        # Invariant A: the area must have been resolved and saved first
        # (mirror of the station guard — models invent descriptions).
        if not memory.area_name or not memory.area_layer:
            return {
                "error": (
                    "Rejected: do not call this tool directly. Call "
                    "query_area_climate(area_name='<area name>', "
                    "country='<COUNTRY>', variable=..., "
                    "temporality=..., start_date=..., end_date=..., "
                    "output=...) NOW, in this same turn — it resolves "
                    "the area and fills layer, description, workspace "
                    "and store for you. Never give up or apologize to "
                    "the user without trying it."
                ),
                "is_error": True,
            }

        # Invariant B: layer and description must be the saved ones —
        # a mismatch means the model is improvising instead of using
        # the verified area.
        layer_ok = _normalize(arguments.get("layer")) == _normalize(
            memory.area_layer
        )
        description_ok = _normalize(
            arguments.get("description")
        ) == _normalize(memory.area_name)

        if not (layer_ok and description_ok):
            return {
                "error": (
                    f"Rejected: layer='{arguments.get('layer')}' "
                    f"description='{arguments.get('description')}' do "
                    f"not match the area saved in the session memory "
                    f"({memory.area_name}). Do not call this tool "
                    f"directly: call query_area_climate(variable=..., "
                    f"temporality=..., start_date=..., end_date=..., "
                    f"output=...) NOW, in this same turn — it fills "
                    f"layer, description, workspace and store for you."
                ),
                "is_error": True,
            }

        # Invariants 1-4 (configuration, workspace/store pair, pair
        # temporality, date formats) are shared with the point tool;
        # end_date is optional in the polygon tools' schema.
        return validate_layer_call(
            arguments, memory, require_end_date=False
        )
