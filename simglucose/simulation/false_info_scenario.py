"""Illness scenario in which the meal announced to the controller can differ
from the meal the patient eats (false information).

The patient eats the meals in ``meal_schedule``. The controller is only told
the announcements in ``announcement_schedule`` (passed on by T1DSimEnv as
info["meal"]). Build the announcements from the eaten meals and a list of
false information with ``build_announcements``.
"""
from collections import namedtuple

from .illness_scenario import IllnessScenario
from .scenario import parseTime

FalseInfoAction = namedtuple(
    "false_info_scenario_action",
    ["meal", "glucose_offset", "reduction_factor", "rat_multiplier", "announced"],
)


def build_announcements(meal_schedule, false_info=()):
    """Announcement schedule [(hour, g)] from the eaten meals and the false information.

    Hours are hours since the scenario start, as in meal_schedule. Entries of false_info:
      ("false_meal",  hour, g)        g announced at hour, nothing eaten
      ("unannounced", hour)           the meal eaten at hour is not announced
      ("scale",       hour, factor)   the meal eaten at hour is announced as factor * g
      ("late",        hour, delay_h)  the meal eaten at hour is announced delay_h hours later
    Without false_info every eaten meal is announced as eaten.
    """
    ann = {}
    for h, g in meal_schedule:
        ann[float(h)] = ann.get(float(h), 0.0) + float(g)
    eaten = dict(ann)
    for item in false_info:
        kind, hour = item[0], float(item[1])
        if kind == "false_meal":
            ann[hour] = ann.get(hour, 0.0) + float(item[2])
            continue
        if kind not in ("unannounced", "scale", "late"):
            raise ValueError(f"unknown false information type {kind!r}")
        if hour not in eaten:
            raise ValueError(f"{kind}: no meal is eaten at hour {hour}")
        ann[hour] = ann.get(hour, 0.0) - eaten[hour]     # remove the true announcement
        if kind == "scale":
            ann[hour] += eaten[hour] * float(item[2])
        elif kind == "late":
            later = hour + float(item[2])
            ann[later] = ann.get(later, 0.0) + eaten[hour]
    return sorted((h, g) for h, g in ann.items() if g > 1e-9)


class FalseInfoScenario(IllnessScenario):
    """IllnessScenario with a separate announcement schedule [(hour, g)].

    announcement_schedule=None announces exactly the eaten meals, so the
    scenario then behaves as IllnessScenario.
    """

    def __init__(self, *args, announcement_schedule=None, **kwargs):
        super().__init__(*args, **kwargs)
        if announcement_schedule is None:
            announcement_schedule = self.meal_schedule
        self.announcement_schedule = list(announcement_schedule)
        self._announced = {}
        for h, g in self.announcement_schedule:
            t = parseTime(h, self.start_time)
            self._announced[t] = self._announced.get(t, 0.0) + float(g)

    def announce(self, t, g):
        """Announce g carbs (not eaten) at time t; for false meals decided during the run."""
        t = parseTime(t, self.start_time)
        self._announced[t] = self._announced.get(t, 0.0) + float(g)
        self.announcement_schedule.append(((t - self.start_time).total_seconds() / 3600.0, float(g)))

    def get_action(self, t):
        a = super().get_action(t)
        return FalseInfoAction(*a, announced=self._announced.get(t, 0.0))