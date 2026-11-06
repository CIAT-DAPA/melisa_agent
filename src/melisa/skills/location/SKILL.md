# SKILL: Location Identification

Identify WHERE the user is asking about BEFORE any data lookup, classify
the location, and persist it by calling the local tool
`save_location_context`. Every data skill depends on this context.

## When to run this skill

- The user names a place, station, region or coordinates for the FIRST time.
- The user mentions a DIFFERENT place than the one shown in SESSION MEMORY.

## When NOT to run it

- SESSION MEMORY already shows the same location the user refers to:
  reuse it. Do NOT search again and do NOT call save_location_context.
- The question has no location and SESSION MEMORY has one: keep using it.
- No location anywhere (message or memory): ask the user for one and stop.

## Classification rules

1. The user gave COORDINATES (a lat/lon number pair, e.g. "1.28, -76.58"):
   - Do NOT call any search tool.
   - Call save_location_context with:
     location_type="coord", location_format="spatial",
     coords=[lat, lon], country=<country, if the user said it or it is
     clear from the conversation; otherwise omit it and ask afterwards>.

2. The user gave a PLACE NAME (station, town, municipality, region):
   - ALWAYS call search_locations_by_name with that name first.
   - If it returns one or more matches: the location is a STATION SITE.
     Call save_location_context with:
     location_type="sitio", location_format="location",
     locations=<the matches: name, id and country of each>,
     country=<country of the matches>.
     If several matches look alike, ask the user which one AFTER saving.
   - If it returns NO matches: the location is an ADMINISTRATIVE AREA.
     Call save_location_context with:
     location_type="area", location_format="spatial",
     area_name=<the name as the user wrote it>,
     country=<country it belongs to, if known; otherwise omit and ask>.

3. ALWAYS try to identify the `country` the request refers to and include
   it in save_location_context. If you cannot determine it, ask the user
   in your next reply.

## Rules

- Call save_location_context EXACTLY ONCE per location change, right
  after classifying. It overwrites the previous location entirely.
- Never guess coordinates, station ids or countries: they come from the
  user's message or from search_locations_by_name results only.
- After saving, continue with the data flow that matches location_type
  (sitio -> station flow, area -> region flow, coord -> coordinates flow).
