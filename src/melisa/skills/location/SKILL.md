# SKILL: Location Identification

Identify WHERE the user is asking about BEFORE any data lookup, classify
the location, and persist it by calling the local tool
`save_location_context`. Every data skill depends on this context.

## STEP 0 - Resolve the location (ALWAYS FIRST, on EVERY request)

Before analysing ANYTHING else in the request (variables, detail level,
dates), resolve which location it refers to:

1. The request NAMES a location (a place name OR coordinates):
   - SESSION MEMORY is empty -> classify it (rules below) and save it.
   - SESSION MEMORY holds the SAME location -> reuse it: do NOT search
     and do NOT save again.
   - SESSION MEMORY holds a DIFFERENT location -> the user changed
     place: classify the new one and save it (it replaces the old one).

2. The request names NO location:
   - SESSION MEMORY has one -> keep using it; do NOT ask.
   - SESSION MEMORY is empty -> ask the user for a location and STOP.

Only after the location is resolved do you continue with the rest of
the request (detail level, country configuration, data queries).

## Classification rules

1. The user gave COORDINATES (a lat/lon number pair, e.g. "1.28, -76.58"):
   - Do NOT call any search tool.
   - The country is USUALLY IN THE SAME MESSAGE or earlier in the
     conversation (e.g. "15.1, -90.3 en Guatemala" -> country=GUATEMALA):
     READ IT FROM THERE. Never ask for something the user already said.
   - PRECISION IS MANDATORY: copy every decimal digit the user wrote.
     "15.86812, -90.34647" is saved as coords=[15.86812, -90.34647];
     saving [15, -90] queries a point ~90 km away and is rejected.
   - ORDER: the user may write "lat, lon" or "lon, lat". The component
     whose absolute value is GREATER THAN 90 is necessarily the
     LONGITUDE (latitudes only reach ±90). Example:
     "-90.34647, 15.86812" -> lat=15.86812, lon=-90.34647.
   - Call save_location_context with:
     location_type="coord", location_format="spatial",
     coords=[lat, lon] (numbers, exactly as given, never rounded),
     country=<from the message or conversation; only omit it, and ask
     afterwards, when it truly appears nowhere>.

2. The user gave a PLACE NAME (station, town, municipality, region):
   - If the request asks for station DATA, skip straight to
     query_station_climate(name='<name>', ...): it resolves and saves
     the station by itself.
   - To only resolve the place, call
     resolve_station(name='<name as the user wrote it>'). It searches
     the stations and SAVES the match by itself. Read its result:
     - saved: true -> the location is a STATION SITE; continue with
       the data flow using the saved id.
     - several matches -> ask the user which one and STOP.
     - error (no station found) -> the location is probably an
       ADMINISTRATIVE AREA: follow the Spatial Analysis skill
       (resolve_area) instead.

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
