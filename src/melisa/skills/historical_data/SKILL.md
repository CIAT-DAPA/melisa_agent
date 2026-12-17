# SKILL: Historical Data

Answer requests for OBSERVED climate data of a CONCRETE past period —
the user names a year, month, season or date range ("cuanto llovio en
2023?", "la temperatura de marzo pasado", "entre 2019 y 2021").

If the user asks for the TYPICAL climate with no period, that is
climatology (see the Climatology skill), not historical data.

## How to query, by location_type

### sitio (station)

Call query_station_climate ONCE, including the place name: it
resolves and saves the station, checks the available ranges, clips
the period and queries the right tool, all by itself:
query_station_climate(name='Salama', temporality='monthly',
start_date='2023-01-01', end_date='2023-12-31', detail='summary')
Omit name only when the station is already in SESSION MEMORY. If the
result lists several matching stations, ask the user which one.

### coord (coordinates)

1. The coordinates must be saved first (save_location_context with the
   EXACT numbers the user wrote).
2. Call query_point_climate ONCE PER VARIABLE. It loads the country
   configuration and picks the raster layer by itself:
   query_point_climate(variable='prec', temporality='monthly',
   start_date='2023-01-01', end_date='2023-12-31')

### area (region)

Handled by the Spatial Analysis skill: resolve the area (resolve_area),
then query_area_climate(variable=..., temporality='monthly' by
default, dates in YYYY-MM-DD).

Do NOT call get_daily_climate, get_monthly_climate or
get_point_data_from_coordinates directly: the query wrappers run them
with verified arguments.

## Choosing temporality and detail

Pick the smallest payload that answers the question:

| Question                                   | Temporality | detail    |
|--------------------------------------------|-------------|-----------|
| Total/average of a year or period          | monthly     | "summary" |
| ("cuanto llovio en 2023?")                 |             |           |
| Extreme DAY ("el dia mas lluvioso")        | daily       | "summary" |
|   (the summary already reports max/min     |             |           |
|    values WITH their dates)                |             |           |
| Full day-by-day listing requested          | daily       | "raw", ONLY|
|                                            |             | <=3 months|
| Per-month values ("mes a mes")             | monthly     | "raw"     |

NEVER request daily raw for a full year or more: it exceeds the
result size limit. For a longer daily listing, answer in parts (one
quarter at a time) or offer the summary.

Dates: convert what the user asked to YYYY-MM-DD ("2023" ->
start_date=2023-01-01, end_date=2023-12-31). If the user names NO
variable, the station tools return ALL the station's variables.

## Answering

- These are observed values of the requested period: name the period
  (as served, if it was clipped) and the exact station or point.
- detail_level "aggregation": COMPUTE the requested statistic from the
  values (total, average, maximum day...) and lead with it; prefer the
  summary's exact extremes over recomputing from raw.
- detail_level "detail": present the per-period values, compactly.
- Long series: summarise with totals, averages, maxima and minima.
