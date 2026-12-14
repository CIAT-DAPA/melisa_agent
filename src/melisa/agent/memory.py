"""Structured per-session memory shared between skills.

``AgentMemory`` is the contract between skills: the Location skill WRITES
``location_type``/``location_format``/``country``/``coords``/``locations``,
the Country Configuration skill writes ``country_config``, the Detail
Level skill writes ``detail_level``, and the data skills (Climatology,
Historical Data) READ all of it to decide which MCP tool to call.

It intentionally holds no conversation text: the chat history lives in
Gradio's per-browser-session history and is rebuilt each turn by app.py.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

# Allowed values, kept as module constants so skills and tests share them.
LOCATION_TYPES = ("coord", "sitio", "area")
LOCATION_FORMATS = ("spatial", "location")
DETAIL_LEVELS = ("detail", "aggregation", "summary")


@dataclass
class AgentMemory:
    """Mutable, per-session state the skills read and write.

    Attributes:
        location_type: "coord", "sitio" or "area"; None until identified.
        location_format: "spatial" (coord/area) or "location" (sitio).
        country: Country the current request refers to.
        coords: (lat, lon) pair when ``location_type == "coord"``.
        locations: Station matches returned by search_locations_by_name
            when ``location_type == "sitio"``.
        area_name: Requested administrative area when ``location_type == "area"``.
        area_layer: GeoServer layer the area belongs to (Spatial Analysis
            skill); required by the polygon climate tools.
        area_geojson: Polygon of that area as a GeoJSON dict (reserved).
        detail_level: "detail", "aggregation" or "summary" (Detail Level skill).
        country_config: Available variables/formats/layers for ``country``
            (Country Configuration skill).
    """

    location_type: Optional[str] = None
    location_format: Optional[str] = None
    country: Optional[str] = None
    coords: Optional[tuple] = None
    locations: list = field(default_factory=list)
    area_name: Optional[str] = None
    area_layer: Optional[str] = None
    area_geojson: Optional[dict] = None
    detail_level: Optional[str] = None
    country_config: Optional[dict] = None

    def reset_location(self) -> None:
        """Clear every location-related field.

        Called when the user switches to a different place, so stale
        coordinates, station matches or polygons are never reused for
        the new location. ``detail_level`` is kept on purpose: the level
        of detail requested does not depend on the place.
        """
        self.location_type = None
        self.location_format = None
        self.country = None
        self.coords = None
        self.locations = []
        self.area_name = None
        self.area_layer = None
        self.area_geojson = None

    def to_prompt_summary(self) -> str:
        """Render the memory as a short block for the system prompt.

        Only fields that are set are included, so an empty memory adds
        nothing to the prompt. Data skills rely on this block to know the
        current location/detail context without re-asking the user.

        Returns:
            A plain-text block (possibly empty) describing the session state.
        """
        lines: list[str] = []

        # Each conditional below checks whether a skill already populated
        # the field; unset fields are omitted to keep the prompt small.
        if self.location_type is not None:
            lines.append(f"- location_type: {self.location_type}")
        if self.location_format is not None:
            lines.append(f"- location_format: {self.location_format}")
        if self.country is not None:
            lines.append(f"- country: {self.country}")
        if self.coords is not None:
            lines.append(f"- coords: {self.coords[0]}, {self.coords[1]}")
        if self.locations:
            # Loop: list name AND id of each stored station match. The id
            # is what the data tools take as location_id: without it in
            # the prompt the model invents placeholders ("ID de Salama")
            # on the first call of every new turn.
            stations = ", ".join(
                self._describe_station(loc) for loc in self.locations
            )
            lines.append(f"- locations: {stations}")
        if self.area_name is not None:
            lines.append(f"- area_name: {self.area_name}")
        if self.area_layer is not None:
            # The layer is what the polygon climate tools take: showing
            # it lets the model call them directly without re-resolving.
            lines.append(f"- area_layer: {self.area_layer}")
        if self.detail_level is not None:
            lines.append(f"- detail_level: {self.detail_level}")
        if self.country_config is not None:
            lines.append(
                "- country_config: " + self._describe_country_config()
            )

        # If nothing is set yet there is no session state worth injecting.
        if not lines:
            return ""

        return "## SESSION MEMORY (already identified)\n" + "\n".join(lines)

    @staticmethod
    def _describe_station(loc: Any) -> str:
        """Render one saved station match as "Name (id=N)".

        Args:
            loc: One entry of ``locations`` (normally a dict from
                search_locations_by_name).

        Returns:
            "Salama (id=188)" for a complete entry, the name alone when
            the id is missing, or ``str(loc)`` for non-dict entries.
        """
        # Non-dict entries (defensive) are rendered as-is.
        if not isinstance(loc, dict):
            return str(loc)

        name = loc.get("name", "?")

        # The id only appears when present: "Name (id=N)".
        if loc.get("id") is not None:
            return f"{name} (id={loc['id']})"

        return str(name)

    def _describe_country_config(self) -> str:
        """Render a compact description of the loaded country config.

        The real resource shape (aclimate://countries) carries the
        variables under ``climate_measures``, each with ``short_name``
        and the ``location_climate``/``spatial_climate`` availability
        flags. Keeping this line short matters: it goes into the system
        prompt on every turn.

        Returns:
            "loaded; variables: prec(location+spatial), tmax(...)" when
            measures are present, or just "loaded" otherwise.
        """
        # Loop: try the real key first, then older spellings defensively.
        for key in ("climate_measures", "climate_variables", "variables", "measures"):
            value = self.country_config.get(key)

            # Skip keys that are absent or empty.
            if not isinstance(value, list) or not value:
                continue

            parts: list = []

            # Loop: render each measure as short_name plus where it
            # exists (location = station data, spatial = raster layers).
            for item in value[:15]:
                # Plain strings (older shapes) are used as-is.
                if not isinstance(item, dict):
                    parts.append(str(item))
                    continue

                name = item.get("short_name") or item.get("name", "?")
                formats: list = []

                # Each flag marks one data format for the variable.
                if item.get("location_climate"):
                    formats.append("location")
                if item.get("spatial_climate"):
                    formats.append("spatial")

                parts.append(
                    f"{name}({'+'.join(formats)})" if formats else str(name)
                )

            return "loaded; variables: " + ", ".join(parts)

        return "loaded"
