"""Skill registry.

``ACTIVE_SKILLS`` lists the skill instances injected into the agent, in
the order their SKILL.md fragments are appended to the system prompt.

Module 1 ships only the scaffolding, so the registry is empty and the
agent behaves exactly like v1 (base prompt only). Each development step
appends its skill here once it passes its tests, e.g.::

    from melisa.skills.location.skill import LocationSkill
    ACTIVE_SKILLS: list[Skill] = [LocationSkill()]
"""

from melisa.skills.base import Skill

ACTIVE_SKILLS: list = []


def get_active_skills() -> list:
    """Return the active skills in registration order.

    Returns a copy so callers cannot mutate the registry by accident.
    """
    return list(ACTIVE_SKILLS)


__all__ = ["Skill", "ACTIVE_SKILLS", "get_active_skills"]
