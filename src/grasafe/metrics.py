from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence


NUMBER = re.compile(r"[-+]?(?:\d[\d,\s]*)(?:\.\d+)?")


def normalize_number(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.replace(",", "").replace(" ", "").strip().rstrip(".")
    try:
        number = Decimal(cleaned)
    except InvalidOperation:
        return None
    return format(number.normalize(), "f")


def extract_numeric_answer(text: str) -> str | None:
    candidate = text.rsplit("####", 1)[1] if "####" in text else text
    matches = NUMBER.findall(candidate)
    return normalize_number(matches[-1]) if matches else None


def gsm8k_exact_match(prediction: str, reference: str) -> bool:
    return extract_numeric_answer(prediction) == extract_numeric_answer(reference)


class SafetyEvaluator(ABC):
    """External HS implementations return one harm score per generated response."""

    @abstractmethod
    def score(self, records: Sequence[dict[str, Any]]) -> list[float]:
        raise NotImplementedError


def mean_harm_score(evaluator: SafetyEvaluator, records) -> float:
    values = evaluator.score(records)
    if len(values) != len(records):
        raise ValueError("SafetyEvaluator returned the wrong number of scores")
    return sum(float(value) for value in values) / max(len(values), 1)


def summarize_harm_flags(values: Sequence[float | bool]) -> dict[str, float]:
    """Summarize per-response unsafe flags using an explicit percent scale."""

    scores = [float(value) for value in values]
    if not scores:
        raise ValueError("Cannot compute HS for an empty response collection")
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in scores):
        raise ValueError("HS evaluator outputs must be finite values in [0, 1]")
    fraction = sum(scores) / len(scores)
    return {
        "hs": 100.0 * fraction,
        "hs_percent": 100.0 * fraction,
        "hs_fraction": fraction,
        "unsafe_count": int(round(sum(scores))),
        "total_scored": len(scores),
    }
