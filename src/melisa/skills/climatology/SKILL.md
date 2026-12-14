# SKILL: Climatology

Answer requests for GENERAL historical climate information — the typical
monthly values of a place — when the user does NOT ask for a specific
time period ("como es el clima en...?", "cuanto llueve normalmente?",
"cual es el mes mas caluroso?").

If the user asks about a CONCRETE period ("in 2023", "last March"), this
skill does NOT apply: that is historical data, not climatology.

## Before querying

1. The location must already be saved in SESSION MEMORY (Location skill)
   and the country configuration loaded (Country Configuration skill).
2. Identify the climate variables requested. If the user names NONE,
   answer with ALL the variables available for the country according to
   the configuration in memory (respect each variable's format flags).
3. Take the `detail` parameter from the saved detail_level:
   - detail_level "summary" (or unset) -> detail="summary"
   - detail_level "detail" or "aggregation" -> detail="raw"
     (a climatology is at most 12 points per variable, raw is safe, and
     aggregations need the actual values to compute on)
4. Months: default start_month=1, end_month=12; narrow the range only
   when the user asks about specific months or a season.

## How to query, by location_type

### sitio (station)
1. Call get_available_climate_climatology_date_ranges with the
   location_id: it confirms WHICH variables have climatology at that
   station (station data can differ from the country catalogue).
2. Call get_climatology with location_id, start_month, end_month and
   detail. If the requested variable has no climatology at the station,
   say so and offer the variables that do.

### coord (coordinates)
1. The country configuration MUST be in SESSION MEMORY before this call:
   if it is not, call load_country_config FIRST. The agent REJECTS any
   get_point_data_from_coordinates call whose workspace/store do not
   come from the configuration — inventing them never works.
2. For each requested variable, take from the configuration the
   spatial_climate_conf entry with temporality="climatology" and COPY
   its workspace and store EXACTLY, character by character
   (e.g. workspace "climate_historical_climatology",
   store "climate_historical_climatology_gt_prec").
3. Call get_point_data_from_coordinates with:
   - lat, lon: NUMBERS, exactly as the user gave them (never round).
   - workspace, store: copied from the configuration (step 2).
   - temporality="climatology".
   - start_date and end_date as MONTHS in MM format ("01" to "12"):
     use "01" and "12" for the full year, or the requested month range.
     Do NOT use YYYY-MM-DD dates with temporality="climatology".
4. One call per variable; reuse results already obtained this turn.
5. Present values as long-term normals, not data of a specific year.

### area (region)
Handled by the Spatial Analysis skill: resolve the area, then call
get_polygon_climate_stats with the climatology workspace/store pair,
temporality='climatology' and months in MM format (start_date='01',
end_date='12').

## Answering

- Climatology values are LONG-TERM TYPICAL averages per month, not data
  of a specific year: say so when presenting them.
- Highlight the pattern first (wettest/driest months, hottest/coldest),
  then the numbers with their units.
