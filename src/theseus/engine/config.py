"""Unified configuration, cohort priors, and immutable decision packets for `theseus.engine`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from theseus.core.types import (
    BackboneType,
    BoolArray,
    CandidateRelativeMode,
    DecisionSnapshot,
    ExplorationMode,
    FloatArray,
    IntArray,
    LinkType,
    ensure_finite_array,
    ensure_finite_scalar,
    ensure_positive_scalar,
    validate_1d_float,
    validate_2d_float,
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

    def __post_init__(self) -> None:
        if self.num_arms < 1:
            raise ValueError(f"num_arms must be >= 1, got {self.num_arms}")
        if self.feature_dim < 1:
            raise ValueError(f"feature_dim must be >= 1, got {self.feature_dim}")
        if self.feature_n < 0:
            raise ValueError(f"feature_n must be >= 0, got {self.feature_n}")
        sigma2 = ensure_positive_scalar(self.residual_sigma2, name="residual_sigma2")

        p = self.feature_dim + 1
        theta = validate_2d_float(self.prior_theta, name="prior_theta", expected_cols=p).copy()
        if theta.shape[0] != self.num_arms:
            raise ValueError(f"prior_theta rows {theta.shape[0]} != {self.num_arms}")

        prec = ensure_finite_array(self.prior_precision, name="prior_precision", dtype=np.float64).copy()
        if prec.ndim == 2:
            if prec.shape not in ((self.num_arms, p), (self.num_arms, self.feature_dim)):
                raise ValueError(
                    f"2D prior_precision shape {prec.shape} invalid for num_arms={self.num_arms}, p={p}"
                )
            if np.any(prec <= 0.0):
                raise ValueError("2D prior_precision entries must be > 0")
        elif prec.ndim == 3:
            if prec.shape != (self.num_arms, p, p):
                raise ValueError(
                    f"3D prior_precision shape {prec.shape} != ({self.num_arms}, {p}, {p})"
                )
            if not np.allclose(prec, prec.swapaxes(1, 2), atol=1e-8):
                raise ValueError("3D prior_precision matrices must be symmetric")
            for a in range(self.num_arms):
                if np.any(np.diag(prec[a]) <= 0.0):
                    raise ValueError("3D prior_precision diagonal entries must be > 0")
                if float(np.min(np.linalg.eigvalsh(prec[a]))) < -1e-8:
                    raise ValueError("3D prior_precision matrices must be positive semidefinite")
        else:
            raise ValueError(f"prior_precision must be 2D or 3D, got {prec.ndim}D")

        f_mean = validate_1d_float(self.feature_mean, expected_len=self.feature_dim, name="feature_mean").copy()
        f_m2 = validate_1d_float(self.feature_m2, expected_len=self.feature_dim, name="feature_m2").copy()
        if np.any(f_m2 < 0.0):
            raise ValueError("feature_m2 must be >= 0")

        object.__setattr__(self, "residual_sigma2", sigma2)
        object.__setattr__(self, "prior_theta", theta)
        object.__setattr__(self, "prior_precision", prec)
        object.__setattr__(self, "feature_mean", f_mean)
        object.__setattr__(self, "feature_m2", f_m2)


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
    bocpd_hazard: float = 1.0 / 60.0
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

    def __post_init__(self) -> None:
        if self.num_arms < 1:
            raise ValueError(f"num_arms must be >= 1, got {self.num_arms}")
        if self.backbone_type not in ("auto", "ridge", "lgbm", "rff"):
            raise ValueError(f"Invalid backbone_type: {self.backbone_type}")
        if self.candidate_relative_mode not in ("none", "mean", "max", "mean_std"):
            raise ValueError(f"Invalid candidate_relative_mode: {self.candidate_relative_mode}")
        if self.exploration_mode not in ("deterministic", "eps_greedy", "boltzmann", "igw"):
            raise ValueError(f"Invalid exploration_mode: {self.exploration_mode}")
        if self.link_type not in ("identity", "logit"):
            raise ValueError(f"Invalid link_type: {self.link_type}")
        ensure_positive_scalar(self.backbone_l2, name="backbone_l2")
        ensure_positive_scalar(self.residual_l2, name="residual_l2")
        ensure_positive_scalar(self.igw_gamma_mult, name="igw_gamma_mult")
        bg = ensure_positive_scalar(self.backbone_gamma, name="backbone_gamma")
        if bg > 1.0:
            raise ValueError(f"backbone_gamma must be in (0, 1.0], got {bg}")
        ensure_positive_scalar(self.bocpd_hazard, name="bocpd_hazard")
        if self.bocpd_hazard >= 1.0:
            raise ValueError(f"bocpd_hazard must be < 1.0, got {self.bocpd_hazard}")
        if self.bocpd_max_run_length < 1:
            raise ValueError("bocpd_max_run_length must be >= 1")
        hfrac = ensure_finite_scalar(self.holdout_frac, name="holdout_frac")
        if hfrac < 0.0 or hfrac > 0.5:
            raise ValueError(f"holdout_frac must be in [0.0, 0.5], got {hfrac}")
        if self.candidate_feature_dim < 0 or self.candidate_shared_dim < 0:
            raise ValueError("candidate dims must be >= 0")

    @classmethod
    def for_bounded_margin(cls, num_arms: int, **kwargs: Any) -> AdaptiveConfig:
        """Preset for hard-bounded-loss decision spaces guarded by external `ConstraintFilter`."""
        defaults: dict[str, Any] = {
            "backbone_type": "ridge",
            "residual_l2": 2.0,
            "residual_halflife_rows": 240.0,
            "ucb_beta": 0.12,
            "anneal_ucb": True,
            "exploration_mode": "igw",
            "igw_gamma_mult": 4.0,
        }
        defaults.update(kwargs)
        return cls(num_arms=num_arms, **defaults)

    @classmethod
    def for_research(cls, num_arms: int, **kwargs: Any) -> AdaptiveConfig:
        """Preset tuned for rapidly shifting non-stationary bandit research benchmarks."""
        defaults: dict[str, Any] = {
            "backbone_type": "ridge",
            "use_firewall": False,
            "bocpd_hazard": 1.0 / 50.0,
            "link_type": "logit",
            "backbone_gamma": 0.996,
            "backbone_cp_forget": True,
            "anneal_ucb": True,
            "exploration_mode": "igw",
            "igw_gamma_mult": 2.5,
        }
        defaults.update(kwargs)
        return cls(num_arms=num_arms, **defaults)

    @classmethod
    def for_sparse_ctr(cls, num_arms: int, **kwargs: Any) -> AdaptiveConfig:
        """Preset tuned for `<2%` sparse-binary click/conversion routing with delayed attribution."""
        defaults: dict[str, Any] = {
            "backbone_type": "ridge",
            "tree_residual_only": True,
            "bandit_sparse_binary_logit": True,
            "guard_sparse_binary_wolf": True,
            "auto_binary_cv_deviance": True,
            "gate_init": 0.5,
            "ucb_beta": 0.10,
            "anneal_ucb": True,
            "exploration_mode": "deterministic",
        }
        defaults.update(kwargs)
        return cls(num_arms=num_arms, **defaults)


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_decision": int(self.t_decision),
            "chosen_arm": int(self.chosen_arm),
            "chosen_arm_name": str(self.chosen_arm_name),
            "base_score": float(self.base_score),
            "recent_shift_delta": float(self.recent_shift_delta),
            "predicted_value": float(self.predicted_value),
            "delay_confidence": float(self.delay_confidence),
            "top_shift_drivers": [[str(k), float(v)] for k, v in self.top_shift_drivers],
            "all_shift_drivers": [[str(k), float(v)] for k, v in self.all_shift_drivers],
            "guardrail_applied": bool(self.guardrail_applied),
            "guardrail_reason": self.guardrail_reason,
            "is_holdout": bool(self.is_holdout),
        }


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
