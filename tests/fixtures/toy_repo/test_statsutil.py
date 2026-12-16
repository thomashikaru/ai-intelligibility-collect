"""Tests for statsutil."""
import pytest

from statsutil import mean, median, summarize, variance


def test_mean_of_a_simple_sample():
    assert mean([1, 2, 3, 4]) == 2.5


def test_mean_of_a_single_value():
    assert mean([7]) == 7


def test_mean_rejects_empty_input():
    with pytest.raises(ValueError):
        mean([])


def test_median_odd_length():
    assert median([3, 1, 2]) == 2


def test_median_even_length_averages_the_middle_pair():
    assert median([1, 2, 3, 4]) == 2.5


def test_variance_matches_the_bessel_corrected_formula():
    assert variance([1, 2, 3, 4]) == pytest.approx(1.6666666666666667)


def test_variance_rejects_a_single_value():
    with pytest.raises(ValueError):
        variance([1])


def test_summarize_reports_every_statistic():
    result = summarize([1, 2, 3, 4])
    assert result == pytest.approx(
        {"n": 4, "mean": 2.5, "median": 2.5, "variance": 1.6666666666666667}
    )
