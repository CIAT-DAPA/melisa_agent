# SKILL: Historical Data

Answer requests for OBSERVED climate data of a CONCRETE past period —
the user names a year, month, season or date range ("cuanto llovio en
2023?", "la temperatura de marzo pasado", "entre 2019 y 2021").

If the user asks for the TYPICAL climate with no period, that is
climatology (see the Climatology skill), not historical data.

## Before querying

1. The location must already be saved in SESSION MEMORY (Location skill)
   and the country configuration loaded (Country Configuration skill).
2. Identify the climate variables requested. If the user names NONE,
   answer with ALL the variables available for the country according to
   the configuration in memory (respect each variable's format flags).
3. Temporality: DEFAULT is "monthly". Use "daily" ONLY when the answer
   needs day-level information. "Anual" has no tool of its own: use
   monthly and aggregate the months of each year.
4. Period: convert what the user asked to YYYY-MM-DD dates (e.g. "2023"
   -> start_date=2023-01-01, end_date=2023-12-31).
5. Choose temporality + detail from WHAT THE QUESTION NEEDS — the
   smallest payload that answers it:

   | Question                                   | Temporality | detail    |
   |--------------------------------------------|-------------|-----------|
   | Total/average of a year or period          | monthly     | "raw"     |
   | ("cuanto llovio en 2023?")                 | (12 pts/yr) |           |
   | Extreme DAY ("el dia mas lluvioso")        | daily       | "summary" |
   |   (the summary already reports max/min     |             |           |
   |    values WITH their dates)                |             |           |
   | Full day-by-day listing requested          | daily       | "raw", ONLY|
   |                                            |             | <=3 months|
   | General "how was the period"               | monthly     | "summary" |

   NEVER request daily raw for a full year or more: it exceeds the
   result size limit and gets truncated. For a longer daily listing,
   answer in parts (one quarter at a time) or offer the summary.

## How to query, by location_type

### sitio (station)
1. Call the range tool FIRST — it also tells which variables exist at
   the station:
   - daily   -> get_available_climate_daily_date_ranges
   - monthly -> get_available_climate_monthly_date_ranges
2. Clip the requested period to the available range. Fully outside ->
   do NOT call the data tool: report the real range and ask.
3. Call the data tool with location_id, start_date, end_date, detail:
   - daily   -> get_daily_climate
   - monthly -> get_monthly_climate
4. If the requested variable is not in the station's ranges, say so and
   offer the variables that do exist.

### coord (coordinates)
1. The country configuration MUST be in SESSION MEMORY: if not, call
   load_country_config(country='<NAME>') first. The agent REJECTS calls
   whose workspace/store are not in the configuration.
2. For each requested variable, take from the configuration the
   spatial_climate_conf entry whose temporality MATCHES the request
   ("daily" or "monthly") and COPY its workspace and store EXACTLY
   (e.g. for monthly precipitation in Guatemala:
   workspace "climate_historical_monthly",
   store "climate_historical_monthly_gt_prec").
3. Call get_point_data_from_coordinates with:
   - lat, lon: NUMBERS, exactly as saved in memory (never round).
   - workspace, store: copied from the configuration (step 2).
   - temporality: "daily" or "monthly" as identified.
   - start_date and end_date in YYYY-MM-DD format.
4. One call per variable; reuse results already obtained this turn.

### area (region)
Handled by the Spatial Analysis skill: resolve the area, then call
get_polygon_climate_stats with the matching workspace/store and the
period in YYYY-MM-DD dates (temporality monthly by default).

## Answering

- These are observed values of the requested period: name the period and
  the exact station or point.
- detail_level "aggregation": COMPUTE the requested statistic from the
  raw values (total, average, maximum day...) and lead with it.
- detail_level "detail": present the per-period values, compactly.
- Long series: summarise with totals, averages, maxima and minima.
