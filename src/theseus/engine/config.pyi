"""Unified configuration, cohort priors, and immutable decision packets for `theseus.engine`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from theseus.core.types import (
    BackboneType,
    BoolArray,
    CandidateRelativeMode,
    DecisionSnapshot,
    ExplorationMode,
    FloatArray,
    IntArray,
    LinkType,
)

@dataclass(frozen=True)
class CrossMerchantPrior:
    """Privacy-safe Empirical-Bayes vertical prior distilled from disjoint peer cohorts.

    Supports both 3D `(num_arms, p, p)` symmetric PSD precision matrices and
    2D `(num_arms, p)` (or `(num_arms, p - 1)`) diagonal precision vectors.
    """

    num_arms: int
    feature_dim: int
    prior_theta: FloatArray
    prior_precision: FloatArray
    feature_mean: FloatArray
    feature_m2: FloatArray
    feature_n: int
    residual_sigma2: float = 1.0
    cohort_size: int = 0
    excluded_merchant_id: str | int | None = None

    def __post_init__(self) -> None: ...

@dataclass
class AdaptiveConfig:
    """Unified configuration for `TheseusEngine` (combining `prod` and `research` v5)."""

    num_arms: int
    feature_names: tuple[str, ...] = ()
    arm_names: tuple[str, ...] = ()
    seed: int = 0

    # Slow backbone & prequential auto-CV
    backbone_type: BackboneType = "auto"
    use_offline_backbone: bool = True
    use_firewall: bool = True
    firewall_lag_batches: int = 2
    backbone_l2: float = 1.0
    backbone_refit_every: int = 12
    backbone_min_rows: int = 320
    backbone_min_arm_rows: int = 40
    backbone_max_rows: int = 20000
    backbone_n_estimators: int = 60
    backbone_num_leaves: int = 15
    backbone_lr: float = 0.06
    rff_dim: int = 64
    rff_gamma: float = 0.25

    auto_allow_leaf_embeddings: bool = True
    cv_halflife_rows: float = 240.0
    cv_min_rows: int = 240
    cv_hysteresis: float = 0.015
    use_fast_auto: bool = True
    store_logged_shadows: bool = False
    auto_min_dwell_batches: int = 2
    adaptive_refit_backoff: bool = True
    use_leaf_embeddings: bool = False
    leaf_embed_dim: int = 8

    # Permutation-equivariant candidate-feature scoring (`> 0` enables variable-K slate mode)
    candidate_feature_dim: int = 0
    candidate_shared_dim: int = 0
    candidate_feature_names: tuple[str, ...] = ()
    candidate_relative_mode: CandidateRelativeMode = "mean"

    # Hierarchical cross-merchant cohort prior
    prior: CrossMerchantPrior | None = None
    prior_strength: float = 1.0
    prior_skip_round_robin: bool = True

    # Online residual, BOCPD-gated WoLF, and sparse-binary protections (promoted v5 defaults)
    use_online_residual: bool = True
    residual_l2: float = 1.0
    residual_halflife_rows: float = 80.0
    shift_halflife_rows: float = 20.0
    use_wolf: bool = True
    wolf_c: float = 3.5
    clamp_sigma_mult: float = 4.0
    use_dof_halflife: bool = True
    dof_ref: float = 64.0
    guard_sparse_binary_wolf: bool = True
    sparse_binary_hl_cap: float = 8.0
    auto_binary_cv_deviance: bool = True
    bandit_sparse_binary_logit: bool = True

    # Delayed feedback & out-of-support exploration (promoted v5 defaults)
    use_pending_hallucination: bool = True
    use_oos_lev_ucb: bool = True
    oos_beta: float = 1.5
    oos_tau: float = 2.0
    oos_ratio_min: float = 3.0
    oos_idle_min_rows: float = 400.0

    # Dimensionless Lag-tau James-Stein shrinkage gate
    use_lag_gate: bool = True
    gate_halflife_rows: float = 120.0
    gate_prior_weight: float = 10.0
    gate_init: float = 0.7

    # Deterministic UCB (`propensity == 1.0`) & opt-in stochastic/IGW exploration
    ucb_beta: float = 0.15
    anneal_ucb: bool = False
    exploration_mode: ExplorationMode = "deterministic"
    exploration_eps: float = 0.05
    exploration_temp: float = 0.1
    igw_gamma_mult: float = 4.0
    backbone_gamma: float = 1.0
    backbone_cp_forget: bool = False
    tree_residual_only: bool = False
    bocpd_hazard: float = ...
    bocpd_max_run_length: int = 250

    # Supervised 1-step IRLS logit link for classification (promoted v5 default)
    link_type: LinkType = "logit"

    # Opt-in multi-timescale & dormant immune memory specialists
    use_imm_bank: bool = False
    use_immune_memory: bool = False
    immune_bf_threshold: float = 20.0

    # Built-in ghost holdout for live Welch incrementality proof
    holdout_frac: float = 0.0
    holdout_salt: str = "theseus-prod-holdout"

    def __post_init__(self) -> None: ...

    @classmethod
    def for_bounded_margin(cls, num_arms: int, **kwargs: Any) -> AdaptiveConfig:
        """Preset for hard-bounded-loss decision spaces guarded by external `ConstraintFilter`."""
        ...

    @classmethod
    def for_research(cls, num_arms: int, **kwargs: Any) -> AdaptiveConfig:
        """Preset matching v5 research benchmark defaults (`use_firewall=False`, `bocpd_hazard=1/50`)."""
        ...

    @classmethod
    def for_sparse_ctr(cls, num_arms: int, **kwargs: Any) -> AdaptiveConfig:
        """Preset tuned for `<2%` sparse-binary click/conversion routing with delayed attribution."""
        ...

@dataclass(frozen=True)
class DecisionExplanation:
    """Exact additive per-decision explanation (`base_score + recent_shift_delta == predicted_value`)."""

    t_decision: int
    chosen_arm: int
    chosen_arm_name: str
    base_score: float
    recent_shift_delta: float
    predicted_value: float
    delay_confidence: float
    top_shift_drivers: tuple[tuple[str, float], ...]
    all_shift_drivers: tuple[tuple[str, float], ...]
    guardrail_applied: bool
    guardrail_reason: str | None = None
    is_holdout: bool = False

    def to_dict(self) -> dict[str, Any]: ...

@dataclass(frozen=True)
class DecisionPacket:
    """Immutable decision packet emitted by `TheseusEngine.select_actions` / `select_candidate_actions`."""

    t_decision: int
    actions: IntArray
    propensities: FloatArray
    pred_base: FloatArray
    pred_fast_raw: FloatArray
    pred_shift_delta: FloatArray
    pred_full: FloatArray
    pred_std: FloatArray
    g_lag: float
    beta_used: float
    guardrail_interventions: int
    hot_ms: float
    snapshot: DecisionSnapshot
    explanations: tuple[DecisionExplanation, ...] = ()
    is_holdout: BoolArray | None = None

@dataclass(frozen=True)
class SupervisedPacket:
    """Immutable supervised stream prediction emitted by `TheseusEngine.predict_supervised`."""

    t_decision: int
    pred_base: FloatArray
    pred_fast: FloatArray
    pred_full: FloatArray
    probs: FloatArray
    g_lag: float
    hot_ms: float
    X_raw: FloatArray
    backbone_gen: int
    pred_expert_ridge: FloatArray | None = None
    pred_expert_nl: FloatArray | None = None
    pred_expert_leaf: FloatArray | None = None
    has_nl_expert: bool = False
    expert_used: str = "ridge"
