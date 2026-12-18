"""The pair separation rule for the two experimental groups.

The groups differ by one half-step, so two texts can both be Close to their targets
and still be equally hard. A pair is the latest "without i+1" and the latest "i+1"
adaptation of the same source with the same base target, model, protected keywords
and measurement version. It passes only if the i+1 text measures at least one level
step higher AND at least MIN_PAIR_GAP composite points higher than its partner.
"""

import json
import math
from typing import Literal, NamedTuple

from thesis_tool.adapter import EXPERIMENTAL, EXPERIMENTAL_I_PLUS_1
from thesis_tool.profiler import GRANULAR_LEVELS

# Each level between A1 and C2 spans 0.50 composite points (level_from_score), so
# 0.25 is half a level: two texts on either side of one cut-off, a hair apart, do
# not count as different. A design heuristic, not a difference learners are known
# to notice. Never change the CEFR weights or cut-offs to make more pairs pass.
MIN_PAIR_GAP = 0.25
MIN_LEVEL_STEPS = 1
PARTNER = {EXPERIMENTAL: EXPERIMENTAL_I_PLUS_1, EXPERIMENTAL_I_PLUS_1: EXPERIMENTAL}
WILSON_Z = 1.959964  # two-sided 95%


class PairText(NamedTuple):
    level: str
    composite: float


class PairCheck(NamedTuple):
    status: Literal["Pass", "Fail", "No partner yet"]
    without: PairText | None  # the "without i+1" text
    with_: PairText | None  # the "i+1" text
    level_steps: int | None = None  # i+1 level minus partner level, in half-steps
    gap: float | None = None  # i+1 composite minus partner composite
    level_ok: bool | None = None
    gap_ok: bool | None = None


def pair_check(without: PairText | None, with_: PairText | None) -> PairCheck:
    """Pass only with at least one level step AND at least MIN_PAIR_GAP points."""
    if without is None or with_ is None:
        return PairCheck("No partner yet", without, with_)
    steps = GRANULAR_LEVELS.index(with_.level) - GRANULAR_LEVELS.index(without.level)
    gap = round(with_.composite - without.composite, 2)  # scores are logged to 0.01
    level_ok, gap_ok = steps >= MIN_LEVEL_STEPS, gap >= MIN_PAIR_GAP
    status = "Pass" if level_ok and gap_ok else "Fail"
    return PairCheck(status, without, with_, steps, gap, level_ok, gap_ok)


def pair_key(record: dict) -> tuple | None:
    """What two texts must share to form a pair; None if the row cannot pair."""
    if record["condition_group"] not in PARTNER or record.get("measurement_version") is None:
        return None
    keywords = sorted({k.casefold() for k in json.loads(record["target_vocabulary_lemmas"])})
    return (
        record["source_text_id"],
        record["selected_level"],
        record["slm_model_name"],
        tuple(keywords),
        record["measurement_version"],
    )


def _latest(records: list[dict]) -> dict[tuple, dict]:
    """The latest adaptation per experimental group and pair key."""
    latest: dict[tuple, dict] = {}
    for r in records:
        key = pair_key(r) if r["event_type"] == "adaptation" else None
        slot = (r["condition_group"], key)
        if key is not None and (slot not in latest or r["id"] > latest[slot]["id"]):
            latest[slot] = r
    return latest


def _partner(record: dict, latest: dict[tuple, dict]) -> dict | None:
    key = pair_key(record)
    return None if key is None else latest.get((PARTNER[record["condition_group"]], key))


def partner(record: dict, records: list[dict]) -> dict | None:
    """The latest adaptation of the other experimental group with the same key."""
    return _partner(record, _latest(records))


def _text(record: dict | None) -> PairText | None:
    if record is None or record["adapted_composite_score"] is None:
        return None
    return PairText(record["adapted_level"], record["adapted_composite_score"])


def _check(record: dict, latest: dict[tuple, dict]) -> PairCheck | None:
    if pair_key(record) is None:
        return None
    texts = {record["condition_group"]: _text(record)}
    texts[PARTNER[record["condition_group"]]] = _text(_partner(record, latest))
    return pair_check(texts[EXPERIMENTAL], texts[EXPERIMENTAL_I_PLUS_1])


def check_record(record: dict, records: list[dict]) -> PairCheck | None:
    """The pair check for one logged adaptation; None for control and old rows."""
    return _check(record, _latest(records))


def check_all(records: list[dict]) -> list[PairCheck | None]:
    """check_record for every record, reading the log once."""
    latest = _latest(records)
    return [_check(r, latest) for r in records]


def wilson_interval(passed: int, total: int) -> tuple[float, float] | None:
    """Two-sided 95% Wilson score interval for a pass rate."""
    if total == 0:
        return None
    share, z2 = passed / total, WILSON_Z**2
    centre = (share + z2 / (2 * total)) / (1 + z2 / total)
    half = WILSON_Z * math.sqrt(share * (1 - share) / total + z2 / (4 * total**2))
    return centre - half / (1 + z2 / total), centre + half / (1 + z2 / total)
