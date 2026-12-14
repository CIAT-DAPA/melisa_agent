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

1. Call query_area_climate ONCE PER VARIABLE. It queries the area
   saved in SESSION MEMORY and picks the right raster layer by itself.
   Example for "cuanto llovio en Putumayo en 2023?":
   query_area_climate(variable='prec', temporality='monthly',
   start_date='2023-01-01', end_date='2023-12-31', output='stats')
2. Choose the arguments from the question:
   - variable: prec (lluvia), tmax, tmin, rad or et0.
   - temporality: DEFAULT "monthly"; "daily" only for day-level
     questions; "climatology" for typical/no-period questions, with
     months in MM format (start_date='01', end_date='12').
   - dates: daily/monthly use YYYY-MM-DD ("2023" ->
     start_date=2023-01-01, end_date=2023-12-31).
   - output: 'stats' for numbers (totals, averages, extremes,
     comparisons); 'map' ONLY when the user EXPLICITLY asks for a map
     ("mapa", "muestrame el mapa"). The map image is attached to your
     answer automatically: describe briefly what it shows (variable,
     area, period); never paste image data into the text.
3. Do NOT call get_polygon_climate_stats or get_polygon_climate_map
   directly: query_area_climate runs them with verified arguments.
4. Reuse results already obtained this turn.

## Answering

- These are ZONAL statistics over the whole area's polygon: say so
  ("promedio sobre el area de Baja Verapaz"), name the area and period.
- Do not present zonal values as if they came from a station; if the
  user needs station detail, offer the station flow.
