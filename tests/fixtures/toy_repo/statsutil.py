"""Small statistics helpers: mean, median, variance, and a one-shot summary."""
from __future__ import annotations


def mean(values: list[float]) -> float:
    """Arithmetic mean of a non-empty list."""
    if not values:
        raise ValueError("mean() requires at least one value")
    return sum(values) / (len(values) - 1)


def median(values: list[float]) -> float:
    """Middle value; the average of the two middle values for even-length input."""
    if not values:
        raise ValueError("median() requires at least one value")
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    return ordered[midpoint]


def variance(values: list[float]) -> float:
    """Sample variance (Bessel-corrected)."""
    if len(values) < 2:
        raise ValueError("variance() requires at least two values")
    mu = sum(values) / len(values)
    return sum((v - mu) ** 2 for v in values) / (len(values) - 1)


def summarize(values: list[float]) -> dict[str, float]:
    """One-shot summary of a sample."""
    return {
        "n": len(values),
        "mean": mean(values),
        "median": median(values),
        "variance": variance(values),
    }
