"""Core domain-agnostic typed contracts, validation helpers, feature scaler, and immutable packets."""

from __future__ import annotations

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

def ensure_finite_scalar(value: float, name: str = "value") -> float: ...
def ensure_positive_scalar(value: float, name: str = "value") -> float: ...
def ensure_finite_array(arr: Any, name: str = "array", dtype: Any = ...) -> np.ndarray: ...
def validate_2d_float(
    X: Any,
    name: str = "X",
    allow_1d: bool = False,
    expected_cols: int | None = None,
) -> FloatArray: ...
def validate_1d_float(
    arr: Any, expected_len: int | None = None, name: str = "array"
) -> FloatArray: ...
def validate_weights(
    sample_weights: Any, n: int, name: str = "sample_weights"
) -> FloatArray | None: ...
def validate_actions(
    actions: Any, n: int, num_arms: int, name: str = "actions"
) -> IntArray: ...
def safe_se(values: FloatArray) -> float: ...

class OnlineFeatureScaler:
    """Welford online feature standardizer with constant-feature `1.0` fallback."""

    dim: int | None
    n: int
    mean: FloatArray
    m2: FloatArray
    std_clip: float

    def __init__(self, dim: int | None = None, std_clip: float = 8.0) -> None: ...
    def init_from_prior(self, mean: FloatArray, m2: FloatArray, n: int) -> None: ...
    def update(self, X: FloatArray) -> None: ...
    def get_stats(self) -> tuple[FloatArray, FloatArray]: ...
    def transform(self, X: FloatArray, clip: float | None = None) -> FloatArray: ...
    def transform_and_update(self, X: FloatArray, clip: float | None = None) -> FloatArray: ...

@dataclass(frozen=True)
class TaskSpec:
    """Task specification using a unified `(N, K_out)` output tensor contract."""

    task_type: TaskType
    num_outputs: int

    def __post_init__(self) -> None: ...
    @property
    def is_classification(self) -> bool: ...

@dataclass(frozen=True)
class DataBatch:
    """Immutable observation batch flowing through the prequential supervised loop."""

    X: FloatArray
    y: np.ndarray | None
    timestamps: FloatArray
    era_ids: IntArray | None = None
    sample_weights: FloatArray | None = None

    def __post_init__(self) -> None: ...
    @property
    def batch_size(self) -> int: ...
    @property
    def feature_dim(self) -> int: ...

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

    def __post_init__(self) -> None: ...

def apply_action_mask(
    scores: FloatArray,
    probs: FloatArray | None,
    mask: ActionMask | None,
) -> tuple[FloatArray, FloatArray | None]: ...

@dataclass(frozen=True)
class SpecialistOutput:
    """Immutable prediction emitted by any specialist under the `(N, K_out)` contract."""

    name: str
    scores: FloatArray
    epistemic_var: FloatArray
    is_residual: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None: ...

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
    bocpd_hazard: float = ...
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
