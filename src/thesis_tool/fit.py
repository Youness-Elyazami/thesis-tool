"""How one adapted text lands against its target, on the 11-step granular scale.

The base target is the level the researcher chose (none when STAT used the detected
level); the effective target is what the text was adapted to, the base plus one
half-step in the i+1 condition. Target Fit describes ONE text: two texts can both be
Close and still be equally hard, so it does not show that the two groups differ.
"""

from typing import Literal, NamedTuple

from thesis_tool.adapter import CONTROL
from thesis_tool.profiler import GRANULAR_LEVELS

# A pedagogical tolerance set a priori: one half-step either way still counts as Close.
CLOSE_HALF_STEPS = 1


class TargetFit(NamedTuple):
    label: Literal["Exact", "Close", "Off"]
    difference: int  # adapted minus effective target, in half-steps


def base_target(record: dict) -> str | None:
    """The researcher's chosen level; None for control or the detected level."""
    if record["condition_group"] == CONTROL:
        return None
    return record["selected_level"] or None


def effective_target(record: dict) -> str | None:
    """The level the text was adapted to (logged as target_level); None for control."""
    if record["condition_group"] == CONTROL:
        return None
    return record["target_level"] or None


def target_fit(record: dict) -> TargetFit | None:
    """Exact (0), Close (1 half-step either way) or Off (2 or more); None if unknown."""
    target, adapted = effective_target(record), record["adapted_level"]
    if target not in GRANULAR_LEVELS or adapted not in GRANULAR_LEVELS:
        return None
    difference = GRANULAR_LEVELS.index(adapted) - GRANULAR_LEVELS.index(target)
    if difference == 0:
        return TargetFit("Exact", 0)
    return TargetFit("Close" if abs(difference) <= CLOSE_HALF_STEPS else "Off", difference)
