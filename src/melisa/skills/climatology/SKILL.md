# SKILL: Climatology

Answer requests for GENERAL historical climate information — the typical
monthly values of a place — when the user does NOT ask for a specific
time period ("como es el clima en...?", "cuanto llueve normalmente?",
"cual es el mes mas caluroso?").

If the user asks about a CONCRETE period ("in 2023", "last March"), this
skill does NOT apply: that is historical data, not climatology.

## How to query, by location_type

### sitio (station)
Call query_station_climate ONCE, with the place name and
temporality='climatology' (it resolves and saves the station itself):
   query_station_climate(name='Salama', temporality='climatology',
   start_date='01', end_date='12', detail='summary')
   Use detail='raw' when the user wants the per-month values or an
   aggregation computed on them (a climatology is at most 12 points).
   Months: '01'..'12'; narrow the range only when the user asks about
   specific months or a season.

### coord (coordinates)
1. The coordinates must be saved first (save_location_context with the
   EXACT numbers the user wrote).
2. Call query_point_climate ONCE PER VARIABLE with
   temporality='climatology' (it loads the country configuration and
   picks the raster layer by itself):
   query_point_climate(variable='prec', temporality='climatology',
   start_date='01', end_date='12')

Do NOT call get_climatology or get_point_data_from_coordinates
directly: the query wrappers run them with verified arguments.

### area (region)
Handled by the Spatial Analysis skill: resolve the area (resolve_area),
then query_area_climate(variable=..., temporality='climatology',
start_date='01', end_date='12'). Never call the polygon tools directly.

## Answering

- Climatology values are LONG-TERM TYPICAL averages per month, not data
  of a specific year: say so when presenting them.
- Highlight the pattern first (wettest/driest months, hottest/coldest),
  then the numbers with their units.
