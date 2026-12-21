"""Skill registry.

``ACTIVE_SKILLS`` lists the skill instances injected into the agent, in
the order their SKILL.md fragments are appended to the system prompt.

Each development step appends its skill here once it passes its tests.
"""

from melisa.skills.base import Skill
from melisa.skills.climatology.skill import ClimatologySkill
from melisa.skills.country_config.skill import CountryConfigSkill
from melisa.skills.detail_level.skill import DetailLevelSkill
from melisa.skills.help.skill import HelpSkill
from melisa.skills.historical_data.skill import HistoricalDataSkill
from melisa.skills.location.skill import LocationSkill
from melisa.skills.spatial_analysis.skill import SpatialAnalysisSkill

ACTIVE_SKILLS: list = [
    LocationSkill(),
    DetailLevelSkill(),
    CountryConfigSkill(),
    ClimatologySkill(),
    HistoricalDataSkill(),
    SpatialAnalysisSkill(),
    HelpSkill(),
]


def get_active_skills() -> list:
    """Return the active skills in registration order.

    Returns a copy so callers cannot mutate the registry by accident.
    """
    return list(ACTIVE_SKILLS)


__all__ = ["Skill", "ACTIVE_SKILLS", "get_active_skills"]
