# SKILL: Spatial Analysis

Answer climate requests about an ADMINISTRATIVE AREA — a department,
municipality or region (location_type=area): "cuanto llovio en Baja
Verapaz en 2023?", "mapa de precipitacion del Peten". The data comes
from raster layers clipped to the area's polygon, NOT from one station.

## How to query

1. The COUNTRY comes first: take it from the message or from SESSION
   MEMORY; if it is in neither, ask the user for it and STOP.
2. Call query_area_climate ONCE PER VARIABLE, including the area name
   and country: it resolves and saves the area, loads the country
   configuration and picks the right raster layer, all by itself — do
   NOT call load_country_config or resolve_area separately.
   Example for "cuanto llovio en Putumayo en 2023?":
   query_area_climate(area_name='Putumayo', country='COLOMBIA',
   variable='prec', temporality='monthly', start_date='2023-01-01',
   end_date='2023-12-31', output='stats')
   Omit area_name only when the area is already in SESSION MEMORY.
   Read its result:
   - several matches -> ask the user which one and STOP.
   - error (not found) -> say so and offer the station flow instead.
3. Choose the arguments from the question:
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
4. Do NOT call get_polygon_climate_stats or get_polygon_climate_map
   directly: query_area_climate runs them with verified arguments.
   resolve_area exists only to disambiguate an area without querying.
5. Reuse results already obtained this turn.

INTERNAL PLUMBING: administrative layers and their names are internal.
NEVER list, mention or show them to the user — the user asked about
climate, not about GeoServer layers.

## Answering

- These are ZONAL statistics over the whole area's polygon: say so
  ("promedio sobre el area de Baja Verapaz"), name the area and period.
- Do not present zonal values as if they came from a station; if the
  user needs station detail, offer the station flow.
