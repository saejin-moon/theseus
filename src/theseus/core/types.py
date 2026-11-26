"""Typed immutable contracts enforcing stateless specialists, unified (N, K_out) tensors,
the Anti-Recency Firewall, and external domain-agnostic ActionMask guardrails.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np

TaskType = Literal["binary", "multiclass", "regression"]


@dataclass(frozen=True)
class TaskSpec:
    """Task specification using a unified (N, K_out) output contract.

    - binary: num_outputs = 2 (class logits [logit_0, logit_1])
    - multiclass: num_outputs = C >= 3 (class logits)
    - regression: num_outputs = D >= 1 (continuous targets)
    """

    task_type: TaskType
    num_outputs: int

    def __post_init__(self) -> None:
        if self.task_type == "binary" and self.num_outputs != 2:
            raise ValueError("binary task requires num_outputs=2 for unified logit contract")
        if self.task_type == "multiclass" and self.num_outputs < 3:
            raise ValueError("multiclass task requires num_outputs >= 3")
        if self.task_type == "regression" and self.num_outputs < 1:
            raise ValueError("regression task requires num_outputs >= 1")

    @property
    def is_classification(self) -> bool:
        return self.task_type in ("binary", "multiclass")


@dataclass(frozen=True)
class DataBatch:
    """Immutable batch of observations flowing through the prequential loop."""

    X: np.ndarray  # shape (N, d)
    y: np.ndarray | None  # shape (N,) for classification, (N,) or (N, K_out) for regression
    timestamps: np.ndarray  # shape (N,)
    era_ids: np.ndarray | None = None
    sample_weights: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.X.ndim != 2:
            raise ValueError(f"X must be 2D (N, d), got shape {self.X.shape}")
        n = self.X.shape[0]
        if self.timestamps.shape != (n,):
            raise ValueError(f"timestamps must have shape ({n},), got {self.timestamps.shape}")
        if self.y is not None and self.y.shape[0] != n:
            raise ValueError(f"y leading dim {self.y.shape[0]} != X leading dim {n}")
        if self.sample_weights is not None and self.sample_weights.shape != (n,):
            raise ValueError(f"sample_weights must have shape ({n},)")

    @property
    def batch_size(self) -> int:
        return int(self.X.shape[0])

    @property
    def feature_dim(self) -> int:
        return int(self.X.shape[1])


class ConstraintFilter(Protocol):
    """Domain-agnostic external guardrail interface (Hard Code Nothing invariant)."""

    def get_mask(self, X: np.ndarray, num_outputs: int) -> np.ndarray:
        """Return boolean mask of shape (N, num_outputs) where True indicates valid output."""
        ...


@dataclass(frozen=True)
class ActionMask:
    """Hard constraint mask over outputs/actions of shape (N, K_out)."""

    valid_mask: np.ndarray

    def __post_init__(self) -> None:
        if self.valid_mask.ndim != 2 or self.valid_mask.dtype != np.bool_:
            raise ValueError("valid_mask must be a 2D boolean array (N, K_out)")
        if not np.all(np.any(self.valid_mask, axis=1)):
            raise ValueError("Every row in ActionMask must allow at least one valid output")


def apply_action_mask(
    scores: np.ndarray,
    probs: np.ndarray | None,
    mask: ActionMask | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Enforce hard ActionMask on logits/scores and probabilities without domain logic."""
    if mask is None:
        return scores, probs
    if mask.valid_mask.shape != scores.shape:
        raise ValueError(
            f"ActionMask shape {mask.valid_mask.shape} != scores shape {scores.shape}"
        )
    masked_scores = np.where(mask.valid_mask, scores, -1e9)
    if probs is None:
        return masked_scores, None
    masked_probs = np.where(mask.valid_mask, np.maximum(probs, 0.0), 0.0)
    row_sums = masked_probs.sum(axis=1, keepdims=True)
    # Fallback to uniform over valid actions if all valid probabilities underflowed to 0
    zero_rows = row_sums <= 1e-15
    if np.any(zero_rows):
        valid_counts = mask.valid_mask.sum(axis=1, keepdims=True).astype(np.float64)
        uniform_valid = mask.valid_mask.astype(np.float64) / np.maximum(valid_counts, 1.0)
        masked_probs = np.where(zero_rows, uniform_valid, masked_probs)
        row_sums = masked_probs.sum(axis=1, keepdims=True)
    masked_probs = masked_probs / row_sums
    return masked_scores, masked_probs


@dataclass(frozen=True)
class SpecialistOutput:
    """Immutable prediction emitted by any specialist under the unified (N, K_out) contract."""

    name: str
    scores: np.ndarray  # shape (N, K_out): logits for classification, predictions for regression
    epistemic_var: np.ndarray  # shape (N, K_out): >= 0 predictive epistemic variance
    is_residual: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.scores.ndim != 2:
            raise ValueError(f"{self.name}: scores must be 2D (N, K_out), got {self.scores.shape}")
        if self.epistemic_var.shape != self.scores.shape:
            raise ValueError(
                f"{self.name}: epistemic_var shape {self.epistemic_var.shape} != {self.scores.shape}"
            )
        if not np.all(np.isfinite(self.scores)):
            raise ValueError(f"{self.name}: scores contain non-finite values")
        if not np.all(np.isfinite(self.epistemic_var)) or np.any(self.epistemic_var < -1e-12):
            raise ValueError(f"{self.name}: epistemic_var must be finite and non-negative")


@dataclass(frozen=True)
class HybridCandidate:
    """Isolated specialist or structural hybrid candidate evaluated by the Meta-Arbiter."""

    name: str
    scores: np.ndarray  # shape (N, K_out)
    probs: np.ndarray | None  # shape (N, K_out) for classification, None for regression
    epistemic_var: np.ndarray  # shape (N, K_out)
    components: tuple[str, ...]


@dataclass(frozen=True)
class GlobalCritiquePacket:
    """Anti-Recency Firewalled diagnostics allowed into Agent 1 (Invariant Anchor).

    Structurally restricted to finalized coarse eras; contains NO recent-slice
    or BOCPD shift signals.
    """

    num_finalized_eras: int
    era_losses: tuple[tuple[int, float], ...] = ()
    era_baseline_losses: tuple[tuple[int, float], ...] = ()
    full_history_calibration_bias: float = 0.0
    # Populated ONLY when use_firewall=False ablation is explicitly enabled
    unfirewalled_recency_decay: float | None = None


@dataclass(frozen=True)
class ReactiveCritiquePacket:
    """Drift and local diagnostics routed ONLY to Agents 2, 3, and RegimeBank."""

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
    """Structured telemetry record emitted per batch step."""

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


@dataclass
class TheseusConfig:
    """Domain-agnostic configuration and Phase 1A ablation toggles."""

    # Core architectural ablation toggles (Occam's Razor pruned: GroupDRO/V-REx/FisherPrior opt-in only)
    use_groupdro: bool = False
    use_vrex: bool = False
    use_regime_pool: bool = True
    use_fisher_prior: bool = False
    use_residual: bool = True
    use_hysteresis: bool = True
    use_firewall: bool = True
    use_contextual_gate: bool = True

    # Phase 1B interactive bandit parameters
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

    # Nonlinear basis (domain-agnostic Random Fourier Features when > 0)
    rff_dim: int = 0
    rff_gamma: float = 0.5
    seed: int = 0

    # Agent 1 (Invariant Anchor) parameters
    min_era_size: int = 200
    anchor_l2: float = 1.0
    groupdro_eta: float = 0.5
    groupdro_steps: int = 4
    vrex_beta: float = 2.0
    max_anchor_rows: int = 4000

    # Drift monitor parameters
    bocpd_hazard: float = 1.0 / 60.0
    bocpd_max_run_length: int = 250
    bocpd_shift_threshold: float = 0.35
    conflict_tau: float = 0.08
    conflict_z: float = 1.645
    spawn_cooldown_batches: int = 4

    # Agent 2 (RegimeBank) parameters
    max_regimes: int = 12
    regime_slice_cap: int = 600
    fisher_prior_strength: float = 8.0
    fisher_damping: float = 0.25
    fisher_temp: float = 0.5
    hysteresis_eps: float = 0.05
    incubation_batches: int = 1
    dormancy_batches: int = 80
    regime_l2: float = 0.5

    # Agent 3 (Fast Residual Scout) parameters
    recent_window_max: int = 200
    recent_window_min: int = 25
    residual_base_l2: float = 3.0

    # Meta-Arbiter parameters
    fixed_share_eta: float = 5.0
    fixed_share_alpha: float = 0.03
    kl_inertia: float = 0.15
    contextual_gate_l2: float = 2.0
