"""The pair separation rule: an i+1 text must measure clearly harder than its partner."""

import json

import pytest

from thesis_tool.pairs import (
    MIN_PAIR_GAP,
    PairText,
    check_record,
    pair_check,
    partner,
    wilson_interval,
)
from thesis_tool.profiler import GRANULAR_LEVELS, level_from_score

WITHOUT, WITH = "experimental_without_i_plus_1", "experimental_i_plus_1"


def test_min_gap_is_half_the_width_of_one_level():
    # Every level between A1 and C2 spans 0.50 composite points; the gap is half that.
    starts = [
        next(x / 1000 for x in range(1000, 6001) if level_from_score(x / 1000) == level)
        for level in GRANULAR_LEVELS
    ]
    widths = {round(b - a, 3) for a, b in zip(starts[1:-1], starts[2:])}
    assert widths == {0.5}
    assert MIN_PAIR_GAP == 0.25


@pytest.mark.parametrize(
    ("without", "with_", "status"),
    [
        (("A2+", 2.70), ("B1", 2.95), "Pass"),  # one step and exactly the gap
        (("A2+", 2.70), ("B1", 2.80), "Fail"),  # one step, gap too small (STRESS-031)
        (("B1", 2.76), ("B1", 3.22), "Fail"),  # gap, but the same level (STRESS-003)
        (("B1", 3.09), ("B1+", 3.33), "Fail"),  # 0.24 is under the gap (STRESS-010)
        (("B1", 3.00), ("A2+", 2.70), "Fail"),  # reversed
        (("A2", 2.00), ("B1", 2.90), "Pass"),
    ],
)
def test_pass_needs_one_level_step_and_the_composite_gap(without, with_, status):
    check = pair_check(PairText(*without), PairText(*with_))
    assert check.status == status


def test_check_reports_both_scores_the_gap_and_each_part():
    check = pair_check(PairText("A2+", 2.72), PairText("B1", 2.94))
    assert (check.level_steps, check.gap) == (1, 0.22)
    assert (check.level_ok, check.gap_ok) == (True, False)
    assert (check.without.composite, check.with_.composite) == (2.72, 2.94)


def test_no_partner_yet():
    assert pair_check(None, PairText("B1", 3.0)).status == "No partner yet"
    assert pair_check(PairText("B1", 3.0), None).status == "No partner yet"


def row(id_, condition, level, composite, **overrides):
    return {
        "id": id_,
        "event_type": "adaptation",
        "condition_group": condition,
        "source_text_id": "abc",
        "selected_level": "A2",
        "slm_model_name": "qwen3.5:9b",
        "target_vocabulary_lemmas": json.dumps(["input", "learner"]),
        "measurement_version": 2,
        "adapted_level": level,
        "adapted_composite_score": composite,
    } | overrides


def test_the_partner_is_the_latest_text_of_the_other_group_with_the_same_settings():
    records = [
        row(1, WITHOUT, "A2", 2.0),
        row(2, WITHOUT, "A2+", 2.4),
        row(3, WITH, "B1", 2.9),
        row(4, WITHOUT, "A2", 2.1, selected_level="A2+"),  # other base target
        row(5, WITHOUT, "A2", 2.1, slm_model_name="qwen3.5:4b"),  # other model
        row(6, WITHOUT, "A2", 2.1, target_vocabulary_lemmas='["input"]'),  # keywords
        row(7, WITHOUT, "A2", 2.1, measurement_version=None),  # measured before versions
        row(8, WITHOUT, "A2", 2.1, source_text_id="xyz"),  # other source
        row(9, "control", "B2", 3.9),
    ]
    assert partner(records[2], records)["id"] == 2
    assert partner(records[0], records)["id"] == 3
    check = check_record(records[2], records)
    assert (check.status, check.without.composite, check.gap) == ("Pass", 2.4, 0.5)


def test_keyword_order_and_case_do_not_matter():
    records = [
        row(1, WITHOUT, "A2", 2.0, target_vocabulary_lemmas='["Learner", "input"]'),
        row(2, WITH, "A2+", 2.3),
    ]
    assert partner(records[1], records)["id"] == 1


def test_different_measurement_versions_are_never_paired():
    records = [row(1, WITHOUT, "A2", 2.0, measurement_version=1), row(2, WITH, "B1", 2.9)]
    assert check_record(records[1], records).status == "No partner yet"


def test_control_and_unversioned_rows_get_no_pair_check():
    records = [row(1, "control", "B2", 3.9), row(2, WITH, "B1", 2.9, measurement_version=None)]
    assert check_record(records[0], records) is None
    assert check_record(records[1], records) is None


def test_wilson_interval():
    low, high = wilson_interval(58, 100)
    assert (round(low, 3), round(high, 3)) == (0.482, 0.672)
    assert wilson_interval(0, 0) is None


# --- approved texts (Session 3) ---


def approval(ref, level, composite, id_=100):
    return {"id": id_, "event_type": "approval", "ref_event_id": ref,
            "adapted_level": level, "adapted_composite_score": composite}


def test_the_pair_check_uses_the_approved_text_when_there_is_one():
    records = [row(1, WITHOUT, "A2+", 2.4), row(2, WITH, "A2+", 2.5)]
    approvals = {2: approval(2, "B1", 2.9)}

    check = check_record(records[1], records, approvals)

    assert (check.status, check.with_.composite, check.with_.approved) == ("Pass", 2.9, True)
    assert check.without.approved is False
    assert check_record(records[1], records).status == "Fail"  # raw texts


def test_an_approved_partner_beats_a_later_unapproved_draft():
    records = [
        row(1, WITHOUT, "A2+", 2.4),  # approved study text
        row(2, WITHOUT, "B1", 3.0),  # abandoned draft logged later
        row(3, WITH, "B1", 2.9),
    ]
    approvals = {1: approval(1, "A2", 2.2)}

    assert partner(records[2], records, approvals)["id"] == 1
    check = check_record(records[2], records, approvals)
    assert (check.status, check.without.composite) == ("Pass", 2.2)


def test_without_an_approved_partner_the_latest_draft_counts():
    records = [row(1, WITHOUT, "A2+", 2.4), row(2, WITHOUT, "A2", 2.1), row(3, WITH, "B1", 2.9)]
    assert partner(records[2], records, {3: approval(3, "B1", 2.9)})["id"] == 2


# --- input exposure (Session 4) ---


def test_a_pair_warns_when_readers_meet_a_keyword_a_different_number_of_times():
    records = [
        row(1, WITHOUT, "A2+", 2.4, adapted_target_counts='{"input": 2, "learner": 1}'),
        row(2, WITH, "B1", 2.9, adapted_target_counts='{"input": 3, "learner": 1}'),
    ]
    check = check_record(records[1], records)
    assert check.exposure == ["“input” 2× without i+1, 3× i+1"]


def test_exposure_follows_the_approved_text_and_old_rows_give_no_warning():
    records = [
        row(1, WITHOUT, "A2+", 2.4, adapted_target_counts='{"input": 2}'),
        row(2, WITH, "B1", 2.9, adapted_target_counts='{"input": 3}'),
    ]
    approvals = {2: approval(2, "B1", 2.9) | {"adapted_target_counts": '{"input": 2}'}}
    assert check_record(records[1], records, approvals).exposure == []
    old = [row(1, WITHOUT, "A2+", 2.4), row(2, WITH, "B1", 2.9)]
    assert check_record(old[1], old).exposure == []
