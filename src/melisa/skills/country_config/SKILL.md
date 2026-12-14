# SKILL: Country Configuration

Load the configuration of the country the user asks about — the climate
variables available there, in which formats data exists ("location" =
station data, "spatial" = raster layers), and the technical layer
parameters (workspace/store) used by spatial queries — and persist it by
calling the local tool `load_country_config`.

## When to run this skill

- Right after the Location skill saved a `country`, and BEFORE querying
  any data for it.
- When the user switches to a location in a DIFFERENT country.
- When the user asks WHAT DATA IS AVAILABLE for a country ("que datos
  tienes para Guatemala?"): call load_country_config directly and answer
  from the returned summary (variables, formats, indicators, station
  count). Do NOT search stations for this kind of question.

## When NOT to run it

- SESSION MEMORY already shows the configuration for the same country:
  reuse it. Do NOT call load_country_config again.

## How to use the configuration

- Validate requests: if the user asks for a variable that is not in the
  country's configuration, say so and offer the variables that DO exist.
  (Remember variables can still vary per station; the station's own
  date-ranges tool remains the final word for station data.)
- Check availability by format: use it to tell whether the requested
  location_format ("location" or "spatial") has data in this country
  before attempting that flow.
- Spatial flows (coord/area) take their `workspace` and `store` values
  from this configuration, per requested layer. Never invent those
  values: if the configuration does not include them for a layer, that
  layer cannot be queried spatially.

## Rules

- Call load_country_config with the country exactly as saved in memory.
- If the tool reports the country is not in the catalogue, tell the user
  which countries ARE covered and stop; do not guess.
