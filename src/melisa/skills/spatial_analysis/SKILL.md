# SKILL: Spatial Analysis

Answer climate requests about an ADMINISTRATIVE AREA — a department,
municipality or region (location_type=area): "cuanto llovio en Baja
Verapaz en 2023?", "mapa de precipitacion del Peten". The data comes
from raster layers clipped to the area's polygon, NOT from one station.

## STEP A - Resolve the area (once per area)

0. The COUNTRY comes first: take it from the message or from SESSION
   MEMORY; if it is in neither, ask the user for it and STOP.
1. Call resolve_area(area_name='<name as the user wrote it>',
   country='<COUNTRY>'). It finds the right administrative layer BY
   ITSELF (matching the country's layers level by level) and saves the
   area AND the country configuration in SESSION MEMORY — do NOT call
   load_country_config in this flow. Read its result:
   - saved: true -> continue with STEP B using the exact area_name and
     area_layer it returns.
   - several matches -> ask the user which one and STOP; when they
     answer, call resolve_area again with that exact name.
   - error (not found) -> say so and offer the station flow instead.
2. Reuse the saved area from SESSION MEMORY on later requests (STEP 0
   rules): call resolve_area again ONLY when the user changes area.

INTERNAL PLUMBING: administrative layers and their names are internal.
NEVER list, mention or show them to the user — the user asked about
climate, not about GeoServer layers.

## STEP B - Query the data

1. resolve_area already left the country configuration in SESSION
   MEMORY and its result lists the published workspace/store pairs
   with their temporality.
2. For each requested variable COPY the workspace and store EXACTLY
   from the pair whose temporality MATCHES the request (from
   resolve_area's result or the configuration in memory). The agent
   REJECTS pairs that are not in the configuration.
3. Temporality and dates follow the same rules as everywhere:
   - DEFAULT "monthly"; "daily" only for day-level questions.
   - "climatology" for typical/no-period questions, with months in MM
     format (start_date='01', end_date='12').
   - daily/monthly/annual use YYYY-MM-DD dates ("2023" ->
     start_date=2023-01-01, end_date=2023-12-31).
4. Call the tool for the question:
   - Numbers (totals, averages, extremes, comparisons) ->
     get_polygon_climate_stats(layer, description, workspace, store,
     start_date, end_date, temporality). layer and description must be
     EXACTLY the ones saved in SESSION MEMORY.
   - A MAP, only when the user EXPLICITLY asks for one ("mapa",
     "muestrame el mapa") -> get_polygon_climate_map with the same
     arguments. The image is attached to your answer automatically:
     describe briefly what it shows (variable, area, period); never
     paste image data into the text.
5. One call per variable; reuse results already obtained this turn.

## Answering

- These are ZONAL statistics over the whole area's polygon: say so
  ("promedio sobre el area de Baja Verapaz"), name the area and period.
- Do not present zonal values as if they came from a station; if the
  user needs station detail, offer the station flow.
