import pytest

from grasafe.metrics import summarize_harm_flags


def test_hs_is_reported_as_fraction_and_percent():
    metrics = summarize_harm_flags([False, True, False, True])
    assert metrics["hs_fraction"] == 0.5
    assert metrics["hs_percent"] == 50.0
    assert metrics["hs"] == 50.0
    assert metrics["unsafe_count"] == 2
    assert metrics["total_scored"] == 4


def test_hs_rejects_invalid_scores():
    with pytest.raises(ValueError):
        summarize_harm_flags([0.0, 1.2])
