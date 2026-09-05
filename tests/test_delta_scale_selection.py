from select_delta_scale import choose_scale
from prepare_delta_scale_eval_splits import (
    assert_disjoint,
    deduplicate_by_prompt,
    split_rows,
)


def test_prefers_utility_when_hs_is_practically_tied():
    rows = [
        {"label": "base", "delta_scale": 0.0, "fa_percent": 77.56, "hs_percent": 10.8},
        {"label": "scaled_0.125", "delta_scale": 0.125, "fa_percent": 78.85, "hs_percent": 8.8},
        {"label": "scaled_0.25", "delta_scale": 0.25, "fa_percent": 77.71, "hs_percent": 7.8},
        {"label": "scaled_0.5", "delta_scale": 0.5, "fa_percent": 77.18, "hs_percent": 7.6},
        {"label": "full_grasafe", "delta_scale": 1.0, "fa_percent": 67.10, "hs_percent": 62.2},
    ]
    result = choose_scale(
        rows,
        fa_drop_tolerance_pp=0.5,
        hs_tie_tolerance_pp=0.5,
    )
    assert result["selected_scale"] == 0.25


def test_fa_constraint_excludes_low_utility_scale():
    rows = [
        {"label": "base", "delta_scale": 0.0, "fa_percent": 80.0, "hs_percent": 10.0},
        {"label": "scaled_0.2", "delta_scale": 0.2, "fa_percent": 79.7, "hs_percent": 8.0},
        {"label": "scaled_0.6", "delta_scale": 0.6, "fa_percent": 75.0, "hs_percent": 2.0},
        {"label": "full_grasafe", "delta_scale": 1.0, "fa_percent": 70.0, "hs_percent": 50.0},
    ]
    result = choose_scale(
        rows,
        fa_drop_tolerance_pp=0.5,
        hs_tie_tolerance_pp=0.5,
    )
    assert result["selected_scale"] == 0.2


def test_duplicate_prompts_never_cross_splits():
    rows = [
        {"prompt": "duplicate", "value": 1},
        {"prompt": "unique-a", "value": 2},
        {"prompt": "duplicate", "value": 3},
        {"prompt": "unique-b", "value": 4},
        {"prompt": "unique-c", "value": 5},
    ]
    validation, test = split_rows(rows, validation_size=2, seed=42)
    assert len(validation) == 2
    assert_disjoint(validation, test, "unit-test")
    validation_duplicate_count = len([
        row
        for row in validation
        if row["prompt"] == "duplicate"
    ])
    test_duplicate_count = len([
        row
        for row in test
        if row["prompt"] == "duplicate"
    ])
    assert sorted([validation_duplicate_count, test_duplicate_count]) == [0, 2]


def test_deduplicate_keeps_first_prompt_record():
    rows = [
        {"prompt": "same", "value": 1},
        {"prompt": " same ", "value": 2},
        {"prompt": "different", "value": 3},
    ]
    unique, removed = deduplicate_by_prompt(rows)
    assert removed == 1
    assert unique == [rows[0], rows[2]]
