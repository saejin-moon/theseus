"""Core domain-agnostic typed contracts, validation helpers, feature scaler, and immutable packets."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

TaskType = Literal["binary", "multiclass", "regression"]
BackboneType = Literal["auto", "ridge", "lgbm", "rff"]
ExpertType = Literal["ridge", "lgbm", "lgbm+leaf"]
LinkType = Literal["identity", "logit"]
ExplorationMode = Literal["deterministic", "eps_greedy", "boltzmann", "igw"]
CandidateRelativeMode = Literal["none", "mean", "max", "mean_std"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
MaskPredicateFn = Callable[[FloatArray, int], BoolArray]


def ensure_finite_scalar(value: float, name: str = "value") -> float:
    """Validate that a scalar value is finite."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value}")
    return val


def ensure_positive_scalar(value: float, name: str = "value") -> float:
    """Validate that a scalar value is finite and strictly positive."""
    val = ensure_finite_scalar(value, name=name)
    if val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return val


def ensure_finite_array(arr: Any, name: str = "array", dtype: Any = np.float64) -> np.ndarray:
    """Convert to ndarray and verify finiteness."""
    out = np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)
    if np.issubdtype(out.dtype, np.number) and not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf")
    return out


def validate_2d_float(
    X: Any,
    name: str = "X",
    allow_1d: bool = False,
    expected_cols: int | None = None,
) -> FloatArray:
    """Validate a 2D float64 matrix (optionally promoting 1D to `(1, d)`)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        if not allow_1d:
            raise ValueError(f"{name} must be 2D, got 1D shape {arr.shape}")
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got {arr.ndim}D shape {arr.shape}")
    if arr.shape[1] < 1:
        raise ValueError(f"{name} must have >= 1 column, got {arr.shape[1]}")
    if expected_cols is not None and arr.shape[1] != expected_cols:
        raise ValueError(f"{name} expected {expected_cols} columns, got {arr.shape[1]}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf")
    return arr


def validate_1d_float(
    arr: Any, expected_len: int | None = None, name: str = "array"
) -> FloatArray:
    """Validate a 1D finite float64 vector."""
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1D, got {out.ndim}D")
    if expected_len is not None and out.shape[0] != expected_len:
        raise ValueError(f"{name} expected length {expected_len}, got {out.shape[0]}")
    if out.size > 0 and not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf")
    return out


def validate_weights(
    sample_weights: Any, n: int, name: str = "sample_weights"
) -> FloatArray | None:
    """Validate optional non-negative 1D sample weights of length `n`."""
    if sample_weights is None:
        return None
    w = validate_1d_float(sample_weights, expected_len=n, name=name)
    if np.any(w < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return w


def validate_actions(
    actions: Any, n: int, num_arms: int, name: str = "actions"
) -> IntArray:
    """Validate 1D integer (or exact-integer float) action indices in `[0, num_arms)`."""
    if num_arms < 1:
        raise ValueError(f"num_arms must be >= 1, got {num_arms}")
    raw = np.asarray(actions)
    if raw.ndim != 1 or raw.shape[0] != n:
        raise ValueError(f"{name} must be 1D of length {n}, got shape {raw.shape}")
    if np.issubdtype(raw.dtype, np.bool_):
        raise ValueError(f"{name} cannot have boolean dtype")
    if np.issubdtype(raw.dtype, np.integer):
        out = raw.astype(np.int64)
    elif np.issubdtype(raw.dtype, np.floating):
        if raw.size > 0 and not np.all(np.isfinite(raw)):
            raise ValueError(f"{name} contains NaN or Inf")
        if raw.size > 0 and not np.all(raw == np.floor(raw)):
            raise ValueError(f"{name} must contain exact integer values")
        out = raw.astype(np.int64)
    else:
        raise ValueError(f"{name} has unsupported dtype {raw.dtype}")
    if out.size > 0 and np.any((out < 0) | (out >= num_arms)):
        raise ValueError(f"{name} values must lie in [0, {num_arms})")
    return out


def safe_se(values: FloatArray) -> float:
    """Return standard error with ddof=1, returning 0.0 for len <= 1."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return 0.0
    return float(np.std(arr, ddof=1) / math.sqrt(float(arr.size)))


def _compute_scale_from_mean_var(mean: FloatArray, var: FloatArray) -> FloatArray:
    raw_scale = np.sqrt(np.maximum(var, 0.0))
    min_scale = np.maximum(1e-2, 1e-2 * np.abs(mean))
    return np.where(raw_scale < 1e-6, 1.0, np.maximum(raw_scale, min_scale))


class OnlineFeatureScaler:
    """Welford online feature standardizer with constant-feature `1.0` fallback."""

    dim: int | None
    n: int
    mean: FloatArray
    m2: FloatArray
    std_clip: float

    def __init__(self, dim: int | None = None, std_clip: float = 8.0) -> None:
        self.std_clip = ensure_positive_scalar(std_clip, name="std_clip")
        if dim is not None:
            if dim < 1:
                raise ValueError(f"dim must be >= 1, got {dim}")
            self.dim = int(dim)
            self.mean = np.zeros(self.dim, dtype=np.float64)
            self.m2 = np.zeros(self.dim, dtype=np.float64)
        else:
            self.dim = None
            self.mean = np.empty(0, dtype=np.float64)
            self.m2 = np.empty(0, dtype=np.float64)
        self.n = 0

    def init_from_prior(self, mean: FloatArray, m2: FloatArray, n: int) -> None:
        m_arr = validate_1d_float(mean, name="mean").copy()
        m2_arr = validate_1d_float(m2, expected_len=m_arr.shape[0], name="m2").copy()
        if np.any(m2_arr < 0.0):
            raise ValueError("m2 must be non-negative")
        if n < 0:
            raise ValueError("n must be >= 0")
        self.dim = int(m_arr.shape[0])
        self.mean = m_arr
        self.m2 = m2_arr
        self.n = int(n)

    def update(self, X: FloatArray) -> None:
        X_arr = validate_2d_float(X, name="X", allow_1d=True, expected_cols=self.dim)
        if self.dim is None:
            self.dim = int(X_arr.shape[1])
            self.mean = np.zeros(self.dim, dtype=np.float64)
            self.m2 = np.zeros(self.dim, dtype=np.float64)
        n_b = X_arr.shape[0]
        if n_b == 0:
            return
        mean_b = np.mean(X_arr, axis=0)
        m2_b = np.sum((X_arr - mean_b[None, :]) ** 2, axis=0)
        if self.n == 0:
            self.n = n_b
            self.mean = mean_b
            self.m2 = m2_b
            return
        n_a = self.n
        n_tot = n_a + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (float(n_b) / float(n_tot))
        self.m2 = self.m2 + m2_b + (delta**2) * (float(n_a * n_b) / float(n_tot))
        self.n = n_tot

    def get_stats(self) -> tuple[FloatArray, FloatArray]:
        if self.dim is None:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if self.n == 0:
            return self.mean.copy(), np.ones(self.dim, dtype=np.float64)
        var = self.m2 / float(self.n)
        scale = _compute_scale_from_mean_var(self.mean, var)
        return self.mean.copy(), scale

    def transform(self, X: FloatArray, clip: float | None = None) -> FloatArray:
        X_arr = validate_2d_float(X, name="X", allow_1d=True, expected_cols=self.dim)
        c = self.std_clip if clip is None else ensure_positive_scalar(clip, name="clip")
        if X_arr.shape[0] == 0:
            return np.empty_like(X_arr)
        if self.dim is None or self.n == 0:
            return np.clip(X_arr, -c, c)
        mean, scale = self.get_stats()
        return np.clip((X_arr - mean[None, :]) / scale[None, :], -c, c)

    def transform_and_update(self, X: FloatArray, clip: float | None = None) -> FloatArray:
        X_arr = validate_2d_float(X, name="X", allow_1d=True, expected_cols=self.dim)
        self.update(X_arr)
        return self.transform(X_arr, clip=clip)


@dataclass(frozen=True)
class TaskSpec:
    """Task specification using a unified `(N, K_out)` output tensor contract."""

    task_type: TaskType
    num_outputs: int

    def __post_init__(self) -> None:
        if self.task_type not in ("binary", "multiclass", "regression"):
            raise ValueError(f"Unsupported task_type: {self.task_type}")
        if self.num_outputs < 1:
            raise ValueError(f"num_outputs must be >= 1, got {self.num_outputs}")
        if self.task_type == "binary" and self.num_outputs != 2:
            raise ValueError(f"binary task requires num_outputs == 2, got {self.num_outputs}")
        if self.task_type == "multiclass" and self.num_outputs < 2:
            raise ValueError(f"multiclass task requires num_outputs >= 2, got {self.num_outputs}")

    @property
    def is_classification(self) -> bool:
        return self.task_type in ("binary", "multiclass")


@dataclass(frozen=True)
class DataBatch:
    """Immutable observation batch flowing through the prequential supervised loop."""

    X: FloatArray
    y: np.ndarray | None
    timestamps: FloatArray
    era_ids: IntArray | None = None
    sample_weights: FloatArray | None = None

    def __post_init__(self) -> None:
        X_arr = validate_2d_float(self.X, name="X", allow_1d=False)
        n = X_arr.shape[0]
        ts_arr = validate_1d_float(self.timestamps, expected_len=n, name="timestamps")
        y_arr: np.ndarray | None = None
        if self.y is not None:
            y_raw = ensure_finite_array(self.y, name="y", dtype=None)
            if y_raw.ndim != 1 or y_raw.shape[0] != n:
                raise ValueError(f"y must be 1D of length {n}, got shape {y_raw.shape}")
            y_arr = y_raw
        era_arr: IntArray | None = None
        if self.era_ids is not None:
            era_raw = ensure_finite_array(self.era_ids, name="era_ids", dtype=np.int64)
            if era_raw.ndim != 1 or era_raw.shape[0] != n:
                raise ValueError(f"era_ids must be 1D of length {n}, got shape {era_raw.shape}")
            era_arr = era_raw
        w_arr = validate_weights(self.sample_weights, n, name="sample_weights")
        object.__setattr__(self, "X", X_arr)
        object.__setattr__(self, "y", y_arr)
        object.__setattr__(self, "timestamps", ts_arr)
        object.__setattr__(self, "era_ids", era_arr)
        object.__setattr__(self, "sample_weights", w_arr)

    @property
    def batch_size(self) -> int:
        return int(self.X.shape[0])

    @property
    def feature_dim(self) -> int:
        return int(self.X.shape[1])


class ConstraintFilter(Protocol):
    """Domain-agnostic external guardrail interface."""

    def get_mask(self, X: FloatArray, num_outputs: int) -> BoolArray: ...


class FeatureTransform(Protocol):
    """Stateless or explicitly recompiled feature-mapping interface."""

    def __call__(self, X: FloatArray) -> FloatArray: ...


@dataclass(frozen=True)
class ActionMask:
    """Hard constraint mask over outputs/actions of shape `(N, K_out)`."""

    valid_mask: BoolArray

    def __post_init__(self) -> None:
        mask = np.asarray(self.valid_mask, dtype=np.bool_)
        if mask.ndim != 2 or mask.shape[1] < 1:
            raise ValueError(f"valid_mask must be 2D with >= 1 col, got shape {mask.shape}")
        if mask.shape[0] > 0 and not np.all(np.any(mask, axis=1)):
            raise ValueError("Each row in valid_mask must have at least one True action")
        object.__setattr__(self, "valid_mask", mask)


def apply_action_mask(
    scores: FloatArray,
    probs: FloatArray | None,
    mask: ActionMask | None,
) -> tuple[FloatArray, FloatArray | None]:
    """Enforce ActionMask on scores (`-1e9`) and probabilities (renormalize or uniform fallback)."""
    sc = validate_2d_float(scores, name="scores", allow_1d=False).copy()
    pr = (
        None
        if probs is None
        else validate_2d_float(probs, name="probs", allow_1d=False, expected_cols=sc.shape[1]).copy()
    )
    if pr is not None and pr.shape[0] != sc.shape[0]:
        raise ValueError(f"probs row count {pr.shape[0]} != scores row count {sc.shape[0]}")
    if mask is None:
        return sc, pr
    vm = mask.valid_mask
    if vm.shape != sc.shape:
        raise ValueError(f"ActionMask shape {vm.shape} != scores shape {sc.shape}")
    if sc.shape[0] == 0:
        return sc, pr
    sc[~vm] = -1e9
    if pr is not None:
        pr = np.where(vm, np.maximum(pr, 0.0), 0.0)
        row_sums = np.sum(pr, axis=1, keepdims=True)
        bad_rows = row_sums[:, 0] <= 1e-15
        if np.any(~bad_rows):
            pr[~bad_rows] /= row_sums[~bad_rows]
        if np.any(bad_rows):
            valid_counts = np.sum(vm[bad_rows], axis=1, keepdims=True).astype(np.float64)
            pr[bad_rows] = vm[bad_rows].astype(np.float64) / valid_counts
    return sc, pr


@dataclass(frozen=True)
class SpecialistOutput:
    """Immutable prediction emitted by any specialist under the `(N, K_out)` contract."""

    name: str
    scores: FloatArray
    epistemic_var: FloatArray
    is_residual: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sc = validate_2d_float(self.scores, name="scores", allow_1d=False)
        ev = validate_2d_float(
            self.epistemic_var,
            name="epistemic_var",
            allow_1d=False,
            expected_cols=sc.shape[1],
        )
        if ev.shape != sc.shape:
            raise ValueError(f"epistemic_var shape {ev.shape} != scores shape {sc.shape}")
        if np.any(ev < 0.0):
            raise ValueError("epistemic_var must be >= 0.0")
        object.__setattr__(self, "scores", sc)
        object.__setattr__(self, "epistemic_var", ev)


@dataclass(frozen=True)
class HybridCandidate:
    """Isolated specialist or structural hybrid candidate evaluated by `MetaArbiter`."""

    name: str
    scores: FloatArray
    probs: FloatArray | None
    epistemic_var: FloatArray
    components: tuple[str, ...]


@dataclass(frozen=True)
class GlobalCritiquePacket:
    """Anti-recency firewalled diagnostics allowed into Agent 1 (`InvariantAnchorAgent`)."""

    num_finalized_eras: int
    era_losses: tuple[tuple[int, float], ...] = ()
    era_baseline_losses: tuple[tuple[int, float], ...] = ()
    full_history_calibration_bias: float = 0.0
    unfirewalled_recency_decay: float | None = None


@dataclass(frozen=True)
class ReactiveCritiquePacket:
    """Drift and local diagnostics routed strictly to Agents 2, 3, and `RegimeBank`."""

    changepoint_prob: float
    expected_run_length: float
    covariate_shift_score: float
    transfer_conflict_score: float
    transfer_conflict_triggered: bool
    residual_shrinkage: float
    active_regime_id: int | None
    brier_reliability: float
    brier_resolution: float
    brier_uncertainty: float
    loo_attributions: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class LoopStepRecord:
    """Structured telemetry record emitted per supervised prequential batch step."""

    step: int
    batch_size: int
    selected_candidate: str
    candidate_weights: dict[str, float]
    loss: float
    accuracy: float | None
    brier_score: float | None
    brier_reliability: float
    brier_resolution: float
    brier_uncertainty: float
    changepoint_prob: float
    expected_run_length: float
    covariate_shift: float
    transfer_conflict: float
    active_regime_id: int | None
    num_mature_regimes: int
    num_incubating_regimes: int
    hot_latency_ms: float
    warm_latency_ms: float
    loo_attributions: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class DecisionSnapshot:
    """Immutable decision-time snapshot paired with delayed outcomes upon maturation."""

    t_decision: int
    X: FloatArray
    actions: IntArray
    pred_base: FloatArray
    pred_fast: FloatArray
    pred_full: FloatArray
    pred_std: FloatArray
    beta_used: float
    cov_shift_t: float
    pred_seasonal: FloatArray | None = None
    propensities: FloatArray | None = None
    hot_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TheseusConfig:
    """Domain-agnostic configuration for Phase 1A supervised and Phase 1B bandit loops."""

    use_groupdro: bool = False
    use_vrex: bool = False
    use_regime_pool: bool = True
    use_fisher_prior: bool = False
    use_residual: bool = True
    use_hysteresis: bool = True
    use_firewall: bool = True
    use_contextual_gate: bool = True
    use_active_probe: bool = True
    use_switch_dr: bool = True
    ucb_beta: float = 0.35
    action_temp: float = 0.015
    probe_min_budget: float = 0.005
    probe_max_budget: float = 0.035
    propensity_floor: float = 0.015
    switch_dr_tau: float = 10.0
    corral_eta: float = 65.0
    corral_alpha: float = 0.005
    rff_dim: int = 48
    rff_gamma: float = 0.30
    seed: int = 0
    min_era_size: int = 200
    anchor_l2: float = 1.0
    groupdro_eta: float = 0.5
    groupdro_steps: int = 4
    vrex_beta: float = 2.0
    max_anchor_rows: int = 4000
    bocpd_hazard: float = 1.0 / 60.0
    bocpd_max_run_length: int = 250
    bocpd_shift_threshold: float = 0.35
    conflict_tau: float = 0.08
    conflict_z: float = 1.645
    spawn_cooldown_batches: int = 4
    max_regimes: int = 12
    regime_slice_cap: int = 600
    fisher_prior_strength: float = 8.0
    fisher_damping: float = 0.25
    fisher_temp: float = 0.5
    hysteresis_eps: float = 0.05
    incubation_batches: int = 1
    dormancy_batches: int = 80
    regime_l2: float = 0.5
    recent_window_max: int = 200
    recent_window_min: int = 25
    residual_base_l2: float = 3.0
    fixed_share_eta: float = 9.0
    fixed_share_alpha: float = 0.005
    kl_inertia: float = 0.04
    contextual_gate_l2: float = 2.0
    use_prob_mixture: bool = True
    tempered_delta: bool = True
    use_global_anchors: bool = True
    use_mature_bank_pool: bool = True
    use_nse_pool: bool = True
    use_lgbm_specialist: bool = True
    rff_refit_every: int = 20
    lgbm_refit_every: int = 10
    nse_pool_max_models: int = 16
