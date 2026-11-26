"""Shared non-deadlocking `t_decision`-ordered delayed-feedback maturation queue
and packet-scoped decision snapshot container used by both `prod` and `research` branches.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DecisionSnapshot:
    """Immutable decision-time snapshot paired with delayed outcomes upon maturation.

    Storing all decision-time predictions and covariate-shift scores directly on the
    packet prevents delayed-feedback temporal misalignment (e.g., pairing step `t`
    covariate shift with step `t - tau` residuals).
    """

    t_decision: int
    X: np.ndarray
    actions: np.ndarray
    pred_base: np.ndarray
    pred_fast: np.ndarray
    pred_full: np.ndarray
    pred_std: np.ndarray
    beta_used: float
    cov_shift_t: float
    pred_seasonal: np.ndarray | None = None
    propensities: np.ndarray | None = None
    hot_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class NonDeadlockingDelayQueue[T]:
    """Min-heap maturation queue keyed strictly by `t_decision` ascending.

    Unlike contiguous-ID barriers that stall permanently if a decision ID is dropped
    or abandoned (e.g., abandoned carts or expired invoices that never report feedback),
    this queue drains all arrived items in strict ascending `t_decision` order at each
    maturation tick while preserving deterministic FIFO tie-breaking for equal timestamps.
    """

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, T, np.ndarray]] = []
        self._seq: int = 0
        self.total_pushed: int = 0
        self.total_popped: int = 0
        self.last_popped_t: int | None = None
        self.out_of_order_arrivals: int = 0

    def __len__(self) -> int:
        return len(self._heap)

    def push(self, t_decision: int, item: T, feedback: np.ndarray) -> None:
        """Queue a matured `(item, feedback)` pair keyed by its original `t_decision`."""
        t_int = int(t_decision)
        if self.last_popped_t is not None and t_int < self.last_popped_t:
            self.out_of_order_arrivals += 1
        self._seq += 1
        self.total_pushed += 1
        fb_arr = np.array(feedback, dtype=np.float64, copy=True)
        heapq.heappush(self._heap, (t_int, self._seq, item, fb_arr))

    def pop_ready(self, max_t: int | None = None) -> list[tuple[int, T, np.ndarray]]:
        """Drain all queued packets (optionally with `t_decision <= max_t`) in ascending
        `t_decision` order. Never deadlocks on skipped or missing `t_decision` IDs.
        """
        out: list[tuple[int, T, np.ndarray]] = []
        while self._heap:
            if max_t is not None and self._heap[0][0] > max_t:
                break
            t_dec, _, item, fb = heapq.heappop(self._heap)
            self.total_popped += 1
            if self.last_popped_t is None or t_dec > self.last_popped_t:
                self.last_popped_t = t_dec
            out.append((t_dec, item, fb))
        return out

    def flush(self) -> list[tuple[int, T, np.ndarray]]:
        """Drain every remaining packet in strict ascending `t_decision` order."""
        return self.pop_ready(max_t=None)
