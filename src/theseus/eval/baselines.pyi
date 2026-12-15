"""Supervised, classic bandit, 2020-2025 SOTA, commerce, and MDP RL baselines."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from theseus.core.types import BoolArray, DataBatch, FloatArray, IntArray, TaskSpec
from theseus.engine.config import CrossMerchantPrior
from theseus.eval.benchmarks import BanditBatch

FeatureMapFn = Callable[[FloatArray], FloatArray]

class OnlineBaseline(Protocol):
    """Protocol for supervised streaming baselines."""

    def predict_proba(self, X: FloatArray) -> FloatArray: ...
    def update(self, X: FloatArray, y: np.ndarray) -> None: ...

class OnlineBanditBaseline(Protocol):
    """Protocol for contextual bandit baselines (respecting `valid_mask`)."""

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...

# Supervised baselines
class StationaryBaseline:
    def __init__(
        self, task_spec: TaskSpec, seed: int = 0, refit_every: int = 4
    ) -> None: ...
    def predict_proba(self, X: FloatArray) -> FloatArray: ...
    def update(self, X: FloatArray, y: np.ndarray) -> None: ...
    def run_stream(
        self, batches: list[DataBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class LastLabelBaseline:
    def __init__(
        self, task_spec: TaskSpec, seed: int = 0, smoothing: float = 0.15
    ) -> None: ...
    def predict_proba(self, X: FloatArray) -> FloatArray: ...
    def update(self, X: FloatArray, y: np.ndarray) -> None: ...
    def run_stream(
        self, batches: list[DataBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class ARFBaseline:
    def __init__(
        self, task_spec: TaskSpec, seed: int = 0, n_models: int = 10
    ) -> None: ...
    def predict_proba(self, X: FloatArray) -> FloatArray: ...
    def update(self, X: FloatArray, y: np.ndarray) -> None: ...
    def run_stream(
        self, batches: list[DataBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class HATBaseline:
    def __init__(self, task_spec: TaskSpec, seed: int = 0) -> None: ...
    def predict_proba(self, X: FloatArray) -> FloatArray: ...
    def update(self, X: FloatArray, y: np.ndarray) -> None: ...
    def run_stream(
        self, batches: list[DataBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class LearnPPNSEBaseline:
    def __init__(
        self,
        task_spec: TaskSpec,
        seed: int = 0,
        a: float = 0.5,
        b: float = 5.0,
        max_models: int = 20,
    ) -> None: ...
    def predict_proba(self, X: FloatArray) -> FloatArray: ...
    def update(self, X: FloatArray, y: np.ndarray) -> None: ...
    def run_stream(
        self, batches: list[DataBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class RCDBaseline:
    def __init__(
        self,
        task_spec: TaskSpec,
        seed: int = 0,
        max_pool: int = 12,
        ks_alpha: float = 0.01,
        adwin_delta: float = 0.002,
    ) -> None: ...
    def predict_proba(self, X: FloatArray) -> FloatArray: ...
    def update(self, X: FloatArray, y: np.ndarray) -> None: ...
    def run_stream(
        self, batches: list[DataBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class MultiTimescaleGBDTBaseline:
    def __init__(
        self,
        task_spec: TaskSpec,
        seed: int = 0,
        window_size: int = 1200,
        decay_rate: float = 0.004,
        refit_every: int = 2,
        n_estimators: int = 40,
        max_depth: int = 4,
    ) -> None: ...
    def predict_proba(self, X: FloatArray) -> FloatArray: ...
    def update(self, X: FloatArray, y: np.ndarray) -> None: ...
    def run_stream(
        self, batches: list[DataBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

# Classic non-stationary bandit baselines
class LinUCBBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        alpha: float = 0.6,
        l2: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class DLinUCBBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma: float = 0.992,
        alpha: float = 0.6,
        l2: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class SWLinUCBBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        window_size: int = 200,
        alpha: float = 0.6,
        l2: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class EXP3SBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma: float = 0.08,
        alpha_share: float = 0.02,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class CorralMultiWindowBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        windows: tuple[int, ...] = (60, 200, 600, 5000),
        eta: float = 1.5,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class MASTERBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        alpha: float = 0.5,
        c1: float = 1.4,
        c2: float = 1.4,
        base_unit: int = 25,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class LatentBanditBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        num_latents: int = 4,
        switch_eps: float = 0.04,
        reward_sigma: float = 0.25,
        alpha: float = 0.5,
        l2: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

# 2020-2025 SOTA & Commerce bandit baselines
class VWSquareCBBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma_scale: float = 10.0,
        learning_rate: float = 0.2,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
        valid_mask: BoolArray | None = None,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class DiscountedLinTSBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma: float = 0.985,
        v_scale: float = 0.25,
        lam: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class DelayAdjustedDLinUCBBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma: float = 0.985,
        alpha: float = 0.25,
        lam: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def replace_last_pending(self, X: FloatArray, logged_actions: IntArray) -> None: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class NeuralLinearTSBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        hidden_dim: int = 32,
        gamma: float = 0.992,
        v_scale: float = 0.25,
        lr: float = 0.015,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class GuardedCatBoostBanditBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        rolling_window: int | None = 2400,
        refit_every: int = 12,
        warmup_rows: int = 320,
        ucb_alpha: float = 0.12,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class RiverARFOnlineBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        n_models: int = 5,
        epsilon: float = 0.05,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class DRLearnerUpliftBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        rolling_window: int = 3000,
        refit_every: int = 12,
        warmup_rows: int = 320,
        explore_eps: float = 0.05,
        feature_map: FeatureMapFn | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class SharedCandidateLinearBaseline:
    def __init__(
        self,
        num_arms: int,
        cand_dim: int,
        shared_dim: int = 0,
        mode: str = "dlints",
        seed: int = 0,
        gamma: float = 0.992,
        param: float = 0.2,
        lam: float = 1.0,
    ) -> None: ...
    def select_candidate_actions(
        self,
        X_shared: FloatArray | None,
        Z_candidates: FloatArray,
        valid_mask: BoolArray | None = None,
    ) -> tuple[IntArray, FloatArray]: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update_from_pairs(
        self,
        X_shared: FloatArray | None,
        Z_candidates: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
    ) -> None: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class SharedCandidateVWSquareCBBaseline:
    def __init__(
        self,
        num_arms: int,
        cand_dim: int,
        shared_dim: int = 0,
        seed: int = 0,
        gamma_scale: float = 12.0,
        learning_rate: float = 0.25,
    ) -> None: ...
    def select_candidate_actions(
        self,
        X_shared: FloatArray | None,
        Z_candidates: FloatArray,
        valid_mask: BoolArray | None = None,
    ) -> tuple[IntArray, FloatArray]: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
        valid_mask: BoolArray | None = None,
    ) -> None: ...
    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]: ...

class GuardedOfflineLGBMBaseline:
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        rolling_window: int | None = None,
        refit_every: int = 12,
        warmup_rows: int = 320,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...

class GuardedDLinUCBBaseline(DLinUCBBaseline):
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma: float = 0.992,
        alpha: float = 0.12,
        prior: CrossMerchantPrior | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...

# Multi-step RL baselines
class FittedQBaseline:
    def __init__(
        self,
        num_actions: int,
        state_dim: int,
        gamma: float = 0.90,
        eps: float = 0.08,
        l2: float = 1.0,
        seed: int = 0,
    ) -> None: ...
    def select_action(self, state: FloatArray) -> int: ...
    def observe_transition(
        self,
        state: FloatArray,
        action: int,
        reward: float,
        next_state: FloatArray,
    ) -> None: ...

class RollingQBaseline:
    def __init__(
        self,
        num_actions: int,
        state_dim: int,
        gamma: float = 0.90,
        window_size: int = 256,
        eps: float = 0.08,
        l2: float = 1.0,
        seed: int = 0,
    ) -> None: ...
    def select_action(self, state: FloatArray) -> int: ...
    def observe_transition(
        self,
        state: FloatArray,
        action: int,
        reward: float,
        next_state: FloatArray,
    ) -> None: ...

class DiscountedSARSABaseline:
    def __init__(
        self,
        num_actions: int,
        state_dim: int,
        gamma: float = 0.90,
        lr: float = 0.04,
        eps: float = 0.08,
        seed: int = 0,
    ) -> None: ...
    def select_action(self, state: FloatArray) -> int: ...
    def observe_transition(
        self,
        state: FloatArray,
        action: int,
        reward: float,
        next_state: FloatArray,
        next_action: int,
    ) -> None: ...
