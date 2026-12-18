"""Base and effective targets, and how far one text lands from its target."""

import pytest

from thesis_tool.fit import base_target, effective_target, target_fit

CONTROL, WITHOUT, WITH = "control", "experimental_without_i_plus_1", "experimental_i_plus_1"


def record(condition, selected, target, adapted):
    return {
        "condition_group": condition,
        "selected_level": selected,
        "target_level": target,
        "adapted_level": adapted,
    }


# The researcher's test rows 1-7 (study_records.db, 16 December 2026), as logged.
ROWS = {
    1: record(WITHOUT, "B1+", "B1+", "B1+"),
    2: record(WITHOUT, None, "B2+", "B2"),
    3: record(WITHOUT, "A2+", "A2+", "A2+"),
    4: record(WITH, "A2+", "B1", "B2"),
    5: record(WITH, "A2+", "B1", "B1"),
    6: record(WITH, "A2+", "B1", "B2"),
    7: record(WITH, "A1+", "A2", "B1"),
}
EXPECTED = {
    1: ("B1+", "B1+", "Exact", 0),
    2: (None, "B2+", "Close", -1),
    3: ("A2+", "A2+", "Exact", 0),
    4: ("A2+", "B1", "Off", 2),
    5: ("A2+", "B1", "Exact", 0),
    6: ("A2+", "B1", "Off", 2),
    7: ("A1+", "A2", "Off", 2),
}


@pytest.mark.parametrize("row", ROWS)
def test_the_researchers_seven_rows(row):
    r = ROWS[row]
    fit = target_fit(r)
    assert (base_target(r), effective_target(r), fit.label, fit.difference) == EXPECTED[row]


@pytest.mark.parametrize(
    ("adapted", "label", "difference"),
    [("A2+", "Exact", 0), ("B1", "Close", 1), ("A2", "Close", -1),
     ("B1+", "Off", 2), ("A1+", "Off", -2), ("C2", "Off", 7)],
)  # fmt: skip
def test_one_half_step_either_way_is_close(adapted, label, difference):
    fit = target_fit(record(WITH, "A2", "A2+", adapted))
    assert (fit.label, fit.difference) == (label, difference)


def test_control_has_no_target_and_no_fit():
    r = record(CONTROL, None, None, "B2")
    assert base_target(r) is None and effective_target(r) is None
    assert target_fit(r) is None


def test_a_row_without_a_measured_level_has_no_fit():
    assert target_fit(record(WITHOUT, "A2", "A2", None)) is None
