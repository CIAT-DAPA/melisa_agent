"""Offline tests for the Spatial Analysis skill.

Covers:
1. the SKILL.md fragment loads, is injected, and names only real tools;
2. save_area_context: valid saves, replacement semantics, rejected
   payloads, and the id-bearing prompt summary;
3. the polygon guard: unresolved area, mismatched layer/description,
   invented workspace/store (shared guard), date rules with an optional
   end_date, and correct calls passing;
4. the base prompt routes area requests to this skill.

Run with: uv run tests/skills/test_spatial_analysis.py
"""

import asyncio
import re

from melisa.agent.memory import AgentMemory
from melisa.agent.prompt_builder import BASE_PROMPT_TEMPLATE, build_system_prompt
from melisa.skills import get_active_skills
from melisa.skills.spatial_analysis.skill import SpatialAnalysisSkill

# Imported AFTER the packages above: importing this module first would
# trigger the melisa.skills -> base -> agent -> prompt_builder cycle.
import melisa.skills.spatial_analysis.skill as spatial_module  # noqa: E402

# The server's tool list as deployed plus the skills' local tools.
SERVER_TOOLS = {
    "search_locations_by_name",
    "get_daily_climate",
    "get_monthly_climate",
    "get_climatology",
    "get_available_climate_daily_date_ranges",
    "get_available_climate_monthly_date_ranges",
    "get_available_climate_climatology_date_ranges",
    "get_indicator_history",
    "get_available_indicator_date_ranges",
    "get_features_indicator",
    "list_raster_layers",
    "list_admin_area_layers",
    "find_admin_area",
    "get_point_data_from_coordinates",
    "get_polygon_climate_stats",
    "get_polygon_climate_map",
}
LOCAL_TOOLS = {
    "save_location_context",
    "save_detail_level",
    "load_country_config",
    "save_area_context",
    "resolve_area",
    "query_area_climate",
}

# Country configuration shaped like the real resource.
GT_CONFIG = {
    "id": 6,
    "name": "GUATEMALA",
    "climate_measures": [
        {
            "name": "Precipitation",
            "short_name": "prec",
            "spatial_climate": True,
            "spatial_climate_conf": [
                {
                    "temporality": "monthly",
                    "store": "climate_historical_monthly_gt_prec",
                    "workspace": "climate_historical_monthly",
                },
                {
                    "temporality": "climatology",
                    "store": "climate_historical_climatology_gt_prec",
                    "workspace": "climate_historical_climatology",
                },
            ],
        }
    ],
    "indicators": [],
}


def make_memory() -> AgentMemory:
    """Memory with a resolved area and the country config loaded."""
    memory = AgentMemory()
    memory.location_type = "area"
    memory.location_format = "spatial"
    memory.area_name = "Baja Verapaz"
    memory.area_layer = "administrative:gt_departments"
    memory.country = "GUATEMALA"
    memory.country_config = GT_CONFIG
    return memory


def stats_args() -> dict:
    """A correct monthly polygon-stats call for the configured layer."""
    return {
        "layer": "administrative:gt_departments",
        "description": "Baja Verapaz",
        "workspace": "climate_historical_monthly",
        "store": "climate_historical_monthly_gt_prec",
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "temporality": "monthly",
    }


# The real layer catalogue shape as returned by list_admin_area_layers.
LAYER_ENTRIES = [
    {"layer": "angola_adm1", "prefix": "angola", "level": 1},
    {"layer": "areas_drenaje", "prefix": None, "level": None},
    {"layer": "guatemala_adm1", "prefix": "guatemala", "level": 1},
    {"layer": "nicaragua_adm1", "prefix": "nicaragua", "level": 1},
    {"layer": "pe_adm1", "prefix": "pe", "level": 1},
    {"layer": "peru_adm0", "prefix": "peru", "level": 0},
    {"layer": "salvador_adm1", "prefix": "salvador", "level": 1},
    {"layer": "salvador_adm3", "prefix": "salvador", "level": 3},
]

# The countries catalogue as read_countries_resource returns it.
COUNTRY_ENTRIES = [
    GT_CONFIG | {"iso2": "GT"},
    {"name": "EL SALVADOR", "iso2": "SV", "climate_measures": []},
    {"name": "PERU", "iso2": "PE", "climate_measures": []},
]


def make_fake_execute(find_responses: dict, calls: list):
    """Build a fake ``execute_tool`` scripted per layer.

    Args:
        find_responses: Maps a layer name to the payload its
            find_admin_area call unwraps to (list or string).
        calls: Output list recording (tool_name, arguments).
    """

    async def fake_execute_tool(session, tool_name, tool_arguments):
        calls.append((tool_name, tool_arguments))

        if tool_name == "list_admin_area_layers":
            return {
                "is_error": False,
                "structured_content": {"result": LAYER_ENTRIES},
            }

        payload = find_responses.get(tool_arguments["layer"], [])
        return {
            "is_error": False,
            "structured_content": {"result": payload},
        }

    return fake_execute_tool


def run_resolve(arguments, memory, find_responses, calls):
    """Run resolve_area with the fake server, returning its result."""
    original_execute = spatial_module.execute_tool
    original_read = spatial_module.read_countries_resource

    async def fake_read_countries(session):
        calls.append(("read_countries_resource", {}))
        return COUNTRY_ENTRIES

    spatial_module.execute_tool = make_fake_execute(find_responses, calls)
    spatial_module.read_countries_resource = fake_read_countries

    try:
        skill = SpatialAnalysisSkill()
        return asyncio.run(
            skill.handle_tool("resolve_area", arguments, memory, session=object())
        )

    finally:
        spatial_module.execute_tool = original_execute
        spatial_module.read_countries_resource = original_read


def test_resolve_area_happy_path() -> None:
    """One match in the country's layer: saved, compact result."""
    memory = AgentMemory()
    calls: list = []

    result = run_resolve(
        {"area_name": "Baja Verapaz", "country": "GUATEMALA"},
        memory,
        {"guatemala_adm1": [{"description": "Baja Verapaz", "id": 15}]},
        calls,
    )

    assert result.get("saved") is True
    assert result["area_layer"] == "guatemala_adm1"
    assert memory.area_name == "Baja Verapaz"
    assert memory.area_layer == "guatemala_adm1"
    assert memory.location_type == "area"

    # The country configuration was loaded IN CODE (no extra
    # load_country_config call needed by the model)...
    assert memory.country_config is not None
    assert memory.country_config.get("name") == "GUATEMALA"
    assert ("read_countries_resource", {}) in calls

    # ...and the result hands the model the published raster pairs.
    assert "climate_historical_monthly/climate_historical_monthly_gt_prec" in result["note"]

    # Only the country's layer is tried (no scan of other countries).
    find_calls = [args for name, args in calls if name == "find_admin_area"]
    assert find_calls[0]["layer"] == "guatemala_adm1"
    assert len(find_calls) == 1
    print("PASS resolve_area happy path")


def test_resolve_area_requires_country() -> None:
    """Without a country (argument or memory) the model must ask."""
    memory = AgentMemory()
    result = run_resolve({"area_name": "Baja Verapaz"}, memory, {}, [])

    assert result["is_error"] is True
    assert "Ask the user" in result["error"]
    assert memory.area_name is None
    print("PASS resolve_area requires country")


def test_resolve_area_reuses_loaded_config() -> None:
    """A matching config already in memory skips the catalogue read."""
    memory = AgentMemory()
    memory.country = "GUATEMALA"
    memory.country_config = dict(GT_CONFIG)
    calls: list = []

    result = run_resolve(
        {"area_name": "Baja Verapaz", "country": "GUATEMALA"},
        memory,
        {"guatemala_adm1": [{"description": "Baja Verapaz"}]},
        calls,
    )

    assert result.get("saved") is True
    assert ("read_countries_resource", {}) not in calls
    print("PASS resolve_area reuses loaded config")


def test_candidate_layers_by_iso2_and_level_order() -> None:
    """Layers match by name OR iso2 and are tried lowest level first."""
    layers = spatial_module._candidate_layers(
        LAYER_ENTRIES, "PERU", iso2="PE"
    )

    # peru_adm0 (level 0) before pe_adm1 (level 1, matched via iso2);
    # no other country's layers are ever tried.
    assert layers == ["peru_adm0", "pe_adm1"]
    print("PASS candidate layers by iso2 + level order")


def test_resolve_area_real_summary_payload() -> None:
    """The server's REAL summary dict is parsed: count + shapeName.

    Shape observed live (colombia_adm1 / Putumayo): {"layer",
    "description", "total_matches", "matches": [{"properties":
    {"shapeName": ...}, "geometry_type", "vertices", "bbox"}]}.
    """
    real_payload = {
        "layer": "colombia_adm1",
        "description": "putumayo",
        "total_matches": 1,
        "matches": [
            {
                "properties": {
                    "shapeName": "Putumayo",
                    "shapeISO": "CO-PUT",
                    "shapeGroup": "COL",
                    "shapeType": "ADM1",
                },
                "geometry_type": "MultiPolygon",
                "vertices": 6713,
            }
        ],
    }

    # NOTE: the fake country catalogue has no COLOMBIA entry, so the
    # test runs under GUATEMALA with the payload planted on its layer;
    # what is under test is the payload interpretation.
    memory = AgentMemory()
    result = run_resolve(
        {"area_name": "putumayo", "country": "GUATEMALA"},
        memory,
        {"guatemala_adm1": real_payload},
        [],
    )

    # The EXACT stored spelling (shapeName) is what gets saved, not the
    # user's lowercase text: the polygon tools search by it again.
    assert result.get("saved") is True
    assert memory.area_name == "Putumayo"

    # Ambiguity via total_matches, names from properties.
    ambiguous = {
        "total_matches": 2,
        "matches": [
            {"properties": {"shapeName": "Salama Norte"}},
            {"properties": {"shapeName": "Salama Sur"}},
        ],
    }
    memory = AgentMemory()
    result = run_resolve(
        {"area_name": "Salama", "country": "GUATEMALA"},
        memory,
        {"guatemala_adm1": ambiguous},
        [],
    )

    assert result.get("saved") is False
    assert result["matches"] == ["Salama Norte", "Salama Sur"]
    assert memory.area_name is None
    print("PASS real summary payload parsed")


def test_resolve_area_rejects_server_negative_text() -> None:
    """The server's real negative wording counts as NO match.

    Regression: 'No administrative area in layer ... matches ...' was
    mis-read as a match, saving a bogus area that the data tools then
    rejected.
    """
    memory = AgentMemory()
    result = run_resolve(
        {"area_name": "Baja Verapaz", "country": "GUATEMALA"},
        memory,
        {
            "guatemala_adm1": (
                "No administrative area in layer 'guatemala_adm1' "
                "matches 'Baja Verapaz'. Check the layer name..."
            )
        },
        [],
    )

    assert result["is_error"] is True
    assert memory.area_name is None
    print("PASS server negative text rejected")


def test_resolve_area_ambiguous_and_not_found() -> None:
    """Several matches ask the user (not saved); none is a clear error."""
    # Ambiguous: two municipalities share the name.
    memory = AgentMemory()
    result = run_resolve(
        {"area_name": "Salama", "country": "EL SALVADOR"},
        memory,
        {
            "salvador_adm1": [],
            "salvador_adm3": [
                {"description": "Salama Norte"},
                {"description": "Salama Sur"},
            ],
        },
        [],
    )

    assert result.get("saved") is False
    assert result["matches"] == ["Salama Norte", "Salama Sur"]
    assert memory.area_name is None

    # Not found anywhere: clear error, memory untouched, attempts capped.
    memory = AgentMemory()
    calls: list = []
    result = run_resolve(
        {"area_name": "Narnia", "country": "GUATEMALA"}, memory, {}, calls
    )

    assert result["is_error"] is True
    assert "station flow" in result["error"]
    assert memory.area_name is None

    find_calls = [args for name, args in calls if name == "find_admin_area"]
    assert 0 < len(find_calls) <= spatial_module.MAX_FIND_ATTEMPTS
    print("PASS resolve_area ambiguous + not found")


def test_resolve_area_text_summary_payload() -> None:
    """A text summary payload counts as a match unless it is negative."""
    # Negative text -> keep searching / not found.
    memory = AgentMemory()
    result = run_resolve(
        {"area_name": "Baja Verapaz", "country": "GUATEMALA"},
        memory,
        {"guatemala_adm1": "No se encontraron areas para la busqueda."},
        [],
    )
    assert result["is_error"] is True

    # Positive text -> saved with the requested name.
    memory = AgentMemory()
    result = run_resolve(
        {"area_name": "Baja Verapaz", "country": "GUATEMALA"},
        memory,
        {"guatemala_adm1": "1 area: Baja Verapaz (departamento)."},
        [],
    )
    assert result.get("saved") is True
    assert memory.area_name == "Baja Verapaz"
    print("PASS resolve_area text summary payloads")


def run_query(arguments, memory, canned_result=None, calls=None):
    """Run query_area_climate with a fake server, returning its result."""
    calls = calls if calls is not None else []
    original = spatial_module.execute_tool

    async def fake_execute_tool(session, tool_name, tool_arguments):
        calls.append((tool_name, tool_arguments))
        return canned_result or {
            "is_error": False,
            "structured_content": {"result": "stats text"},
        }

    spatial_module.execute_tool = fake_execute_tool

    try:
        skill = SpatialAnalysisSkill()
        return asyncio.run(
            skill.handle_tool(
                "query_area_climate", arguments, memory, session=object()
            )
        )

    finally:
        spatial_module.execute_tool = original


def test_query_area_climate_assembles_the_call() -> None:
    """The wrapper builds the full polygon call from 4 simple args.

    Reproduces the observed failure the wrapper removes: llama3.3
    could not assemble the 7-argument polygon call even with the exact
    values served by the veto messages.
    """
    calls: list = []
    result = run_query(
        {
            # Alias: the model may say 'lluvia' instead of 'prec'.
            "variable": "lluvia",
            "temporality": "monthly",
            "start_date": "2023-01-01",
            "end_date": "2023-12-31",
        },
        make_memory(),
        calls=calls,
    )

    assert result["is_error"] is False
    assert calls == [
        (
            "get_polygon_climate_stats",
            {
                "layer": "administrative:gt_departments",
                "description": "Baja Verapaz",
                "workspace": "climate_historical_monthly",
                "store": "climate_historical_monthly_gt_prec",
                "start_date": "2023-01-01",
                "temporality": "monthly",
                "end_date": "2023-12-31",
            },
        )
    ]
    print("PASS query_area_climate assembles the call")


def test_query_area_climate_map_passthrough() -> None:
    """output='map' routes to the map tool; images pass through."""
    calls: list = []
    result = run_query(
        {
            "variable": "prec",
            "temporality": "monthly",
            "start_date": "2023-01-01",
            "output": "map",
        },
        make_memory(),
        canned_result={"is_error": False, "images": ["/tmp/map1.png"]},
        calls=calls,
    )

    # The map tool was chosen and the images key survives untouched
    # (the agent loop pops it for the UI).
    assert calls[0][0] == "get_polygon_climate_map"
    assert result["images"] == ["/tmp/map1.png"]
    # end_date was optional and omitted.
    assert "end_date" not in calls[0][1]
    print("PASS query_area_climate map passthrough")


def test_query_area_climate_resolves_inline() -> None:
    """With 'area_name' in the call, the WHOLE area flow is one call.

    Reproduces the observed failure: told to call resolve_area first,
    the model asked the USER to confirm the area it already had.
    """
    memory = AgentMemory()
    calls: list = []

    original_execute = spatial_module.execute_tool
    original_read = spatial_module.read_countries_resource

    async def fake_read_countries(session):
        calls.append(("read_countries_resource", {}))
        return COUNTRY_ENTRIES

    async def fake_execute_tool(session, tool_name, tool_arguments):
        calls.append((tool_name, tool_arguments))

        if tool_name == "list_admin_area_layers":
            payload = LAYER_ENTRIES
        elif tool_name == "find_admin_area":
            payload = {
                "total_matches": 1,
                "matches": [{"properties": {"shapeName": "Baja Verapaz"}}],
            }
        else:
            payload = {"ok": True}

        return {
            "is_error": False,
            "structured_content": {"result": payload},
        }

    spatial_module.execute_tool = fake_execute_tool
    spatial_module.read_countries_resource = fake_read_countries

    try:
        skill = SpatialAnalysisSkill()
        result = asyncio.run(
            skill.handle_tool(
                "query_area_climate",
                {
                    "area_name": "Baja Verapaz",
                    "country": "GUATEMALA",
                    "variable": "prec",
                    "temporality": "monthly",
                    "start_date": "2023-01-01",
                    "end_date": "2023-12-31",
                },
                memory,
                session=object(),
            )
        )

    finally:
        spatial_module.execute_tool = original_execute
        spatial_module.read_countries_resource = original_read

    # The area got resolved and saved, and the stats call went out,
    # all inside ONE model call.
    assert result["is_error"] is False
    assert memory.area_name == "Baja Verapaz"
    assert calls[-1][0] == "get_polygon_climate_stats"
    assert calls[-1][1]["description"] == "Baja Verapaz"
    assert calls[-1][1]["store"] == "climate_historical_monthly_gt_prec"

    # Without area in memory AND without area_name: ask for the name,
    # never for user confirmation.
    result = asyncio.run(
        skill.handle_tool(
            "query_area_climate",
            {
                "variable": "prec",
                "temporality": "monthly",
                "start_date": "2023-01-01",
            },
            AgentMemory(),
            session=object(),
        )
    )
    assert result["is_error"] is True
    assert "adding area_name=" in result["error"]
    assert "Never ask the user" in result["error"]
    print("PASS query_area_climate resolves inline")


def test_query_area_climate_corrective_errors() -> None:
    """Unknown variable, bad dates and missing area get clear errors."""
    memory = make_memory()

    # Unknown variable: the real combinations are listed.
    result = run_query(
        {"variable": "viento", "temporality": "monthly", "start_date": "2023-01-01"},
        memory,
    )
    assert result["is_error"] is True
    assert "prec (monthly)" in result["error"]

    # Climatology takes MM months, not calendar dates.
    result = run_query(
        {
            "variable": "prec",
            "temporality": "climatology",
            "start_date": "2023-01-01",
        },
        memory,
    )
    assert result["is_error"] is True
    assert "MM" in result["error"]

    # Monthly takes calendar dates, not MM months.
    result = run_query(
        {"variable": "prec", "temporality": "monthly", "start_date": "01"},
        memory,
    )
    assert result["is_error"] is True
    assert "YYYY-MM-DD" in result["error"]

    # Without a resolved area the correction asks for the area name.
    result = run_query(
        {"variable": "prec", "temporality": "monthly", "start_date": "2023-01-01"},
        AgentMemory(),
    )
    assert result["is_error"] is True
    assert "adding area_name=" in result["error"]
    print("PASS query_area_climate corrective errors")


def test_fragment_loads_and_names_only_real_tools() -> None:
    """The SKILL.md loads, is injected and has no phantom tools."""
    skill = SpatialAnalysisSkill()
    fragment = skill.prompt_fragment()

    assert "SKILL: Spatial Analysis" in fragment
    assert "get_polygon_climate_stats" in fragment
    # Maps only on explicit request, and never pasted into the text.
    assert "EXPLICITLY" in fragment

    mentioned = set(re.findall(r"\b(?:get|list|find|search|save|load)_\w+", fragment))
    phantoms = mentioned - SERVER_TOOLS - LOCAL_TOOLS
    assert not phantoms, f"phantom tools in SKILL.md: {phantoms}"

    tools = [{"function": {"name": "demo", "description": "d"}}]
    prompt = build_system_prompt(tools, get_active_skills(), AgentMemory())
    assert "SKILL: Spatial Analysis" in prompt["content"]
    print("PASS fragment loads, injected, no phantom tools")


def test_base_prompt_routes_area_to_skill() -> None:
    """The base prompt's area section points here, not to a dead end."""
    base = BASE_PROMPT_TEMPLATE

    assert "Spatial Analysis" in base
    # The old dead-end wording must be gone.
    assert "No hay extraccion espacial" not in base
    print("PASS base prompt routes area to the skill")


def test_save_area_context() -> None:
    """Valid saves persist the area; bad payloads are rejected."""
    skill = SpatialAnalysisSkill()
    memory = AgentMemory()

    result = skill.handle_tool(
        "save_area_context",
        {
            "area_name": "Baja Verapaz",
            "layer": "administrative:gt_departments",
            "country": "GUATEMALA",
        },
        memory,
    )

    assert result.get("saved") is True
    assert memory.location_type == "area"
    assert memory.location_format == "spatial"
    assert memory.area_name == "Baja Verapaz"
    assert memory.area_layer == "administrative:gt_departments"

    # The prompt summary exposes both values for direct polygon calls.
    summary = memory.to_prompt_summary()
    assert "area_name: Baja Verapaz" in summary
    assert "area_layer: administrative:gt_departments" in summary

    # A new save fully replaces the old location (including stations).
    memory.locations = [{"id": 188, "name": "Salama"}]
    skill.handle_tool(
        "save_area_context",
        {"area_name": "Peten", "layer": "administrative:gt_departments"},
        memory,
    )
    assert memory.area_name == "Peten"
    assert memory.locations == []

    # Missing layer or name -> corrective error, memory untouched.
    memory2 = AgentMemory()
    result = skill.handle_tool(
        "save_area_context", {"area_name": "Baja Verapaz"}, memory2
    )
    assert result["is_error"] is True
    assert "list_admin_area_layers" in result["error"]
    assert memory2.area_name is None
    print("PASS save_area_context")


def test_guard_requires_resolved_area() -> None:
    """Polygon calls without a saved area are vetoed with the steps."""
    skill = SpatialAnalysisSkill()

    veto = skill.validate_mcp_call(
        "get_polygon_climate_stats", stats_args(), AgentMemory()
    )

    assert veto is not None and veto["is_error"] is True
    # The correction routes to the wrapper, never to the raw tool.
    assert "query_area_climate" in veto["error"]
    assert "Never give up or apologize" in veto["error"]
    print("PASS guard requires resolved area")


def test_guard_vetoes_mismatched_area() -> None:
    """layer/description different from the saved area are vetoed."""
    skill = SpatialAnalysisSkill()
    arguments = stats_args()
    arguments["description"] = "Baja Verapaz y alrededores"

    veto = skill.validate_mcp_call(
        "get_polygon_climate_stats", arguments, make_memory()
    )

    assert veto is not None and veto["is_error"] is True
    # The correction routes to the wrapper, never to a raw retry.
    assert "Baja Verapaz" in veto["error"]
    assert "query_area_climate" in veto["error"]

    # Case/space differences are tolerated, not vetoed.
    arguments = stats_args()
    arguments["description"] = "  baja verapaz "
    assert skill.validate_mcp_call(
        "get_polygon_climate_stats", arguments, make_memory()
    ) is None
    print("PASS guard vetoes mismatched area")


def test_guard_delegates_layer_invariants() -> None:
    """Invented pairs and bad dates are vetoed via the shared guard."""
    skill = SpatialAnalysisSkill()

    # Invented workspace/store -> shared invariant 2.
    arguments = stats_args()
    arguments["workspace"] = "guatemala_climate"
    arguments["store"] = "precipitation"

    veto = skill.validate_mcp_call(
        "get_polygon_climate_stats", arguments, make_memory()
    )
    assert veto is not None and "do not invent them" in veto["error"]

    # Climatology months must be MM, also for the map tool.
    arguments = stats_args()
    arguments["workspace"] = "climate_historical_climatology"
    arguments["store"] = "climate_historical_climatology_gt_prec"
    arguments["temporality"] = "climatology"
    arguments["start_date"] = "2023-01-01"
    arguments["end_date"] = "2023-12-31"

    veto = skill.validate_mcp_call(
        "get_polygon_climate_map", arguments, make_memory()
    )
    assert veto is not None and "MM" in veto["error"]
    print("PASS guard delegates layer invariants")


def test_correct_polygon_calls_pass() -> None:
    """Config-backed calls pass, with or without the optional end_date."""
    skill = SpatialAnalysisSkill()
    memory = make_memory()

    # Full monthly stats call.
    assert skill.validate_mcp_call(
        "get_polygon_climate_stats", stats_args(), memory
    ) is None

    # end_date is optional in the polygon tools' schema.
    arguments = stats_args()
    del arguments["end_date"]
    assert skill.validate_mcp_call(
        "get_polygon_climate_stats", arguments, memory
    ) is None

    # Climatology map with MM months.
    arguments = stats_args()
    arguments["workspace"] = "climate_historical_climatology"
    arguments["store"] = "climate_historical_climatology_gt_prec"
    arguments["temporality"] = "climatology"
    arguments["start_date"] = "01"
    arguments["end_date"] = "12"
    assert skill.validate_mcp_call(
        "get_polygon_climate_map", arguments, memory
    ) is None

    # Unrelated tools are never vetoed by this skill.
    assert skill.validate_mcp_call(
        "get_point_data_from_coordinates", {"lat": 1}, AgentMemory()
    ) is None
    assert skill.validate_mcp_call(
        "find_admin_area", {"layer": "x", "description": "y"}, AgentMemory()
    ) is None
    print("PASS correct polygon calls pass")


if __name__ == "__main__":
    # Each test is independent; run them all and fail loudly on error.
    test_resolve_area_happy_path()
    test_resolve_area_requires_country()
    test_resolve_area_reuses_loaded_config()
    test_candidate_layers_by_iso2_and_level_order()
    test_resolve_area_real_summary_payload()
    test_resolve_area_rejects_server_negative_text()
    test_resolve_area_ambiguous_and_not_found()
    test_resolve_area_text_summary_payload()
    test_query_area_climate_assembles_the_call()
    test_query_area_climate_map_passthrough()
    test_query_area_climate_resolves_inline()
    test_query_area_climate_corrective_errors()
    test_fragment_loads_and_names_only_real_tools()
    test_base_prompt_routes_area_to_skill()
    test_save_area_context()
    test_guard_requires_resolved_area()
    test_guard_vetoes_mismatched_area()
    test_guard_delegates_layer_invariants()
    test_correct_polygon_calls_pass()
    print("\nAll spatial-analysis tests passed.")
