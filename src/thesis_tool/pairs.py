"""The pair separation rule for the two experimental groups.

The groups differ by one half-step, so two texts can both be Close to their targets
and still be equally hard. A pair is the latest "without i+1" and the latest "i+1"
adaptation of the same source with the same base target, model, protected keywords
and measurement version. It passes only if the i+1 text measures at least one level
step higher AND at least MIN_PAIR_GAP composite points higher than its partner.

Approved texts come first (Session 3): the partner is the latest adaptation that has
an approval, and only without one the latest unapproved adaptation, so an abandoned
draft cannot shadow an approved study text. A text with an approval is measured on
its latest approved version.

Input exposure (Session 4): the check also lists every protected keyword that readers
of the two texts meet a different number of times.
"""

import json
import math
from typing import Literal, NamedTuple

from thesis_tool.adapter import EXPERIMENTAL, EXPERIMENTAL_I_PLUS_1
from thesis_tool.descriptive import exposure_differences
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
    approved: bool = False  # measured on the latest approved text
    counts: dict[str, int] | None = None  # keyword -> occurrences; None in old rows


class PairCheck(NamedTuple):
    status: Literal["Pass", "Fail", "No partner yet"]
    without: PairText | None  # the "without i+1" text
    with_: PairText | None  # the "i+1" text
    level_steps: int | None = None  # i+1 level minus partner level, in half-steps
    gap: float | None = None  # i+1 composite minus partner composite
    level_ok: bool | None = None
    gap_ok: bool | None = None
    exposure: list[str] = []  # keywords whose count differs between the two texts


def pair_check(without: PairText | None, with_: PairText | None) -> PairCheck:
    """Pass only with at least one level step AND at least MIN_PAIR_GAP points."""
    if without is None or with_ is None:
        return PairCheck("No partner yet", without, with_)
    steps = GRANULAR_LEVELS.index(with_.level) - GRANULAR_LEVELS.index(without.level)
    gap = round(with_.composite - without.composite, 2)  # scores are logged to 0.01
    level_ok, gap_ok = steps >= MIN_LEVEL_STEPS, gap >= MIN_PAIR_GAP
    status = "Pass" if level_ok and gap_ok else "Fail"
    exposure = exposure_differences(without.counts, with_.counts)
    return PairCheck(status, without, with_, steps, gap, level_ok, gap_ok, exposure)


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


def _latest(records: list[dict], approvals: dict[int, dict]) -> dict[tuple, dict]:
    """Per experimental group and pair key, the latest approved adaptation, else the
    latest one."""
    latest: dict[tuple, dict] = {}

    def rank(r: dict) -> tuple[bool, int]:
        return r["id"] in approvals, r["id"]

    for r in records:
        key = pair_key(r) if r["event_type"] == "adaptation" else None
        slot = (r["condition_group"], key)
        if key is not None and (slot not in latest or rank(r) > rank(latest[slot])):
            latest[slot] = r
    return latest


def _partner(record: dict, latest: dict[tuple, dict]) -> dict | None:
    key = pair_key(record)
    return None if key is None else latest.get((PARTNER[record["condition_group"]], key))


def partner(
    record: dict, records: list[dict], approvals: dict[int, dict] | None = None
) -> dict | None:
    """The other experimental group's latest approved, else latest, adaptation with
    the same key."""
    return _partner(record, _latest(records, approvals or {}))


def _text(record: dict | None, approvals: dict[int, dict]) -> PairText | None:
    if record is None:
        return None
    approval = approvals.get(record["id"])
    row = approval or record
    if row["adapted_composite_score"] is None:
        return None
    counts = row.get("adapted_target_counts")
    return PairText(
        row["adapted_level"],
        row["adapted_composite_score"],
        bool(approval),
        None if counts is None else json.loads(counts),
    )


def _check(
    record: dict, latest: dict[tuple, dict], approvals: dict[int, dict]
) -> PairCheck | None:
    if pair_key(record) is None:
        return None
    texts = {record["condition_group"]: _text(record, approvals)}
    texts[PARTNER[record["condition_group"]]] = _text(_partner(record, latest), approvals)
    return pair_check(texts[EXPERIMENTAL], texts[EXPERIMENTAL_I_PLUS_1])


def check_record(
    record: dict, records: list[dict], approvals: dict[int, dict] | None = None
) -> PairCheck | None:
    """The pair check for one logged adaptation; None for control and old rows.

    `approvals` maps an adaptation id to its latest approval row.
    """
    approvals = approvals or {}
    return _check(record, _latest(records, approvals), approvals)


def check_all(
    records: list[dict], approvals: dict[int, dict] | None = None
) -> list[PairCheck | None]:
    """check_record for every record, reading the log once."""
    approvals = approvals or {}
    latest = _latest(records, approvals)
    return [_check(r, latest, approvals) for r in records]


def wilson_interval(passed: int, total: int) -> tuple[float, float] | None:
    """Two-sided 95% Wilson score interval for a pass rate."""
    if total == 0:
        return None
    share, z2 = passed / total, WILSON_Z**2
    centre = (share + z2 / (2 * total)) / (1 + z2 / total)
    half = WILSON_Z * math.sqrt(share * (1 - share) / total + z2 / (4 * total**2))
    return centre - half / (1 + z2 / total), centre + half / (1 + z2 / total)
