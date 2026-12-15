"""Bounded history stores, non-deadlocking delayed-feedback queue, and dynamic RegimeBank."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from theseus.core.math import ContextualArmModel, LinearGLMModel
from theseus.core.types import FloatArray, IntArray, TaskSpec

class NonDeadlockingDelayQueue[T]:
    """Min-heap maturation queue keyed strictly by `t_decision` ascending."""

    total_pushed: int
    total_popped: int
    last_popped_t: int | None
    out_of_order_arrivals: int

    def __init__(self) -> None: ...
    def __len__(self) -> int: ...
    def push(self, t_decision: int, item: T, feedback: FloatArray) -> None: ...
    def pop_ready(self, max_t: int | None = None) -> list[tuple[int, T, FloatArray]]: ...
    def flush(self) -> list[tuple[int, T, FloatArray]]: ...

class HistoricalStore:
    """Bounded contiguous data store partitioning history into immutable coarse eras."""

    min_era_size: int
    max_rows: int

    def __init__(self, min_era_size: int = 200, max_rows: int = 12000) -> None: ...
    @property
    def total_rows(self) -> int: ...
    @property
    def total_seen(self) -> int: ...
    @property
    def num_finalized_eras(self) -> int: ...
    def append(self, X: FloatArray, y: np.ndarray, timestamps: FloatArray) -> None: ...
    def get_all(self) -> tuple[FloatArray, np.ndarray, FloatArray]: ...
    def get_recent(self, n_rows: int) -> tuple[FloatArray, np.ndarray]: ...
    def maybe_finalize_era(self) -> bool: ...
    def get_finalized_eras(
        self,
        tail_guard: int = 100,
        include_unfinalized_tail: bool = False,
    ) -> tuple[list[tuple[int, FloatArray, np.ndarray]], bool]: ...

@dataclass
class RegimeEntry:
    """Single supervised regime specialist stored in `RegimeBank`."""

    regime_id: int
    X_raw: FloatArray
    y_raw: np.ndarray
    model: LinearGLMModel
    created_step: int
    last_active_step: int
    is_mature: bool = True
    incubation_remaining: int = 0
    incubation_losses: list[float] = field(default_factory=list)
    last_eval_loss: float = 1.0
    ema_eval_loss: float | None = None
    dispatch_count: int = 0

class RegimeBank:
    """Dynamic pool of supervised regime specialists with shadow incubation and hysteresis."""

    task_spec: TaskSpec
    max_regimes: int
    slice_cap: int
    entries: dict[int, RegimeEntry]
    active_regime_id: int | None
    total_spawns: int
    total_switches: int
    total_culls: int

    def __init__(
        self,
        task_spec: TaskSpec,
        max_regimes: int = 12,
        slice_cap: int = 600,
        l2: float = 0.5,
        fisher_prior_strength: float = 6.0,
        fisher_damping: float = 0.25,
        fisher_temp: float = 0.5,
        hysteresis_eps: float = 0.05,
        incubation_batches: int = 1,
        dormancy_batches: int = 80,
        use_fisher_prior: bool = True,
        use_hysteresis: bool = True,
    ) -> None: ...
    @property
    def mature_entries(self) -> list[RegimeEntry]: ...
    @property
    def incubating_entries(self) -> list[RegimeEntry]: ...
    def get_active_entry(self) -> RegimeEntry | None: ...
    def compute_invariant_map_prior(
        self,
        target_mean: FloatArray,
        target_scale: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray] | None: ...
    def spawn_regime(
        self,
        X_raw: FloatArray,
        X_feat: FloatArray,
        y: np.ndarray,
        step: int,
        immediate_mature: bool = False,
    ) -> RegimeEntry: ...
    def append_to_active(
        self,
        X_raw: FloatArray,
        X_feat_fn: Callable[[FloatArray], FloatArray],
        y: np.ndarray,
        step: int,
    ) -> None: ...
    def step_incubation(
        self,
        X_raw: FloatArray,
        X_feat: FloatArray,
        y: np.ndarray,
        step: int,
        X_feat_fn: Callable[[FloatArray], FloatArray],
    ) -> list[int]: ...
    def select_active_regime(
        self,
        X_feat: FloatArray,
        y: np.ndarray,
        step: int,
    ) -> tuple[int | None, float]: ...
    def cull_dormant(self, step: int) -> list[int]: ...
    def recompile_all(self, feature_fn: Callable[[FloatArray], FloatArray]) -> None: ...

class BanditHistoricalStore:
    """Bounded store of `(X, actions, rewards, propensities)` partitioned into coarse eras."""

    min_era_size: int
    max_rows: int

    def __init__(self, min_era_size: int = 200, max_rows: int = 12000) -> None: ...
    @property
    def total_rows(self) -> int: ...
    @property
    def total_seen(self) -> int: ...
    def append(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def get_recent(
        self, n_rows: int
    ) -> tuple[FloatArray, IntArray, FloatArray, FloatArray]: ...
    def maybe_finalize_era(self) -> bool: ...
    def get_anchor_data(
        self,
        tail_guard: int = 80,
        include_unfinalized_tail: bool = False,
        max_rows: int = 4000,
    ) -> tuple[FloatArray, IntArray, FloatArray]: ...

@dataclass
class BanditRegimeEntry:
    """Single contextual bandit regime specialist stored in `BanditRegimeBank`."""

    regime_id: int
    X_raw: FloatArray
    a_raw: IntArray
    r_raw: FloatArray
    model: ContextualArmModel
    created_step: int
    last_active_step: int
    is_mature: bool = True
    incubation_remaining: int = 0
    incubation_losses: list[float] = field(default_factory=list)
    last_eval_loss: float = 0.25
    ema_eval_loss: float | None = None

class BanditRegimeBank:
    """Dynamic pool of contextual bandit regime specialists."""

    num_arms: int
    max_regimes: int
    slice_cap: int
    l2: float
    entries: dict[int, BanditRegimeEntry]
    active_regime_id: int | None
    total_spawns: int
    total_switches: int
    total_culls: int

    def __init__(
        self,
        num_arms: int,
        max_regimes: int = 12,
        slice_cap: int = 800,
        l2: float = 1.0,
        hysteresis_eps: float = 0.015,
        incubation_batches: int = 1,
        dormancy_batches: int = 80,
        use_hysteresis: bool = True,
    ) -> None: ...
    @property
    def mature_entries(self) -> list[BanditRegimeEntry]: ...
    @property
    def incubating_entries(self) -> list[BanditRegimeEntry]: ...
    def get_active_entry(self) -> BanditRegimeEntry | None: ...
    def spawn_regime(
        self,
        X: FloatArray,
        a: IntArray,
        r: FloatArray,
        step: int,
        immediate_mature: bool = False,
    ) -> BanditRegimeEntry: ...
    def append_to_active(
        self, X: FloatArray, a: IntArray, r: FloatArray, step: int
    ) -> None: ...
    def step_incubation(
        self, X: FloatArray, a: IntArray, r: FloatArray, step: int
    ) -> list[int]: ...
    def select_active_regime(
        self, X: FloatArray, a: IntArray, r: FloatArray, step: int
    ) -> tuple[int | None, float]: ...
    def cull_dormant(self, step: int) -> list[int]: ...
