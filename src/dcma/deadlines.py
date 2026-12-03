"""Monotonic deadlines shared by trusted metadata and database operations."""

from __future__ import annotations

import math
import time


def remaining_seconds(deadline: float | None, maximum: float | None = None) -> float | None:
    if deadline is None:
        return maximum
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError("Deadline must be a finite monotonic timestamp")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Investigation deadline exceeded")
    return min(remaining, maximum) if maximum is not None else remaining


def deadline_options(deadline: float | None) -> dict:
    """Keep legacy unbounded callers and lightweight adapter fixtures unchanged."""
    return {"deadline": deadline} if deadline is not None else {}
