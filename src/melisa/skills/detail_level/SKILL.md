# SKILL: Detail Level

Identify HOW MUCH detail the user is asking for and persist it by calling
the local tool `save_detail_level`. The data skills use this value to
decide how to query and how to present results.

## The three levels

- `detail`: the user wants the detailed data per time period — the
  values themselves, day by day or month by month (e.g. "dame los datos
  de cada dia", "muestrame la serie mensual completa").
- `aggregation`: the user wants a COMPUTATION over detailed data — a
  total, average, maximum, minimum, count or comparison (e.g. "cuanto
  llovio en total", "cual fue el dia mas lluvioso", "el promedio de
  temperatura").
- `summary`: the user wants an overview or general description (e.g.
  "como es el clima en...", "hablame de la lluvia alli", "un resumen").

## Rules

- When the request gives NO signal about the level, classify it as
  `summary` (it matches the server tools' default presentation).
- Call save_detail_level right after classifying, BEFORE requesting data.
- If SESSION MEMORY already shows the same detail_level the current
  request implies, do NOT call save_detail_level again.
- When the user changes what they ask for (e.g. from a series to "and
  the total?"), reclassify and save the new level.
- This tool writes ONLY the detail level; it never changes the location.
