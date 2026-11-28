"""Theseus `prod` Engine:
- Firewall-Protected Periodic Offline Nonlinear Backbone (`LightGBM` with blocked 2-fold OOS
  promotion over unpenalized-intercept Ridge)
- Re-Anchored, Scale-Invariant, BOCPD-Gated WoLF Online Linear Residual with
  Row-Count-Normalized Lag-tau Shrinkage Gate
- Hard `ActionMask` / `ConstraintFilter` Business Guardrails
- Exact Additive Decision Explanations (`base_score + recent_shift_delta == predicted_value`
  and `sum(all_shift_drivers) == recent_shift_delta`, even under heavy-tail clamping!)
- Deterministic Action Selection (`propensity == 1.0`, zero live randomization tax)
- Non-Deadlocking `t_decision`-Ordered Delayed Maturation Queue.

Strictly obeys "Hard Code Nothing": zero commerce-specific rules or hardcoded reward scales
inside the engine — all business rules enter via external `ConstraintFilter`.
"""

from __future__ import annotations

import copy
import hashlib
import time
import warnings
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from lightgbm import LGBMRegressor
from scipy import stats

from theseus.core.delay_queue import DecisionSnapshot, NonDeadlockingDelayQueue
from theseus.core.types import ActionMask, ConstraintFilter
from theseus.drift.monitor import BOCPDMonitor
from theseus.prod.leaf import ProdGBDTLeafProjector

MaskPredicateFn = Callable[[np.ndarray, int], np.ndarray]
ProdBackboneType = Literal["auto", "ridge", "lgbm"]
ProdExpertType = Literal["ridge", "lgbm", "lgbm+leaf"]


@dataclass(frozen=True)
class CrossMerchantPrior:
    """Privacy-safe Empirical-Bayes vertical prior distilled from disjoint peer cohorts.

    Carries only aggregated sufficient statistics and cohort innovation scale — zero raw
    peer customer or order records — and must strictly exclude the target store's stream.
    """

    num_arms: int
    feature_dim: int
    prior_theta: np.ndarray        # (A, p) where p = feature_dim + 1
    prior_precision: np.ndarray    # (A, p, p)
    feature_mean: np.ndarray       # (d,)
    feature_m2: np.ndarray         # (d,)
    feature_n: int
    residual_sigma2: float = 1.0
    cohort_size: int = 0
    excluded_merchant_id: str | int | None = None


@dataclass
class ProdConfig:
    """Lean, fully-wired configuration for `TheseusProdEngine` (zero unused flags)."""

    num_arms: int
    feature_names: tuple[str, ...] = ()
    arm_names: tuple[str, ...] = ()
    seed: int = 0

    # Adaptive backbone (`"auto"` switches prequentially across ridge / lgbm / lgbm+leaf)
    backbone_type: ProdBackboneType = "auto"
    use_offline_backbone: bool = True
    use_firewall: bool = True
    firewall_lag_batches: int = 2
    backbone_refit_every: int = 12
    backbone_min_rows: int = 320
    backbone_min_arm_rows: int = 40
    backbone_max_rows: int = 20000
    backbone_n_estimators: int = 50
    backbone_num_leaves: int = 7
    backbone_lr: float = 0.06
    backbone_l2: float = 1.0
    cv_halflife_rows: float = 240.0
    cv_min_rows: int = 240
    cv_hysteresis: float = 0.015
    use_fast_auto: bool = True
    store_logged_shadows: bool = False
    auto_min_dwell_batches: int = 2
    auto_allow_leaf_embeddings: bool = True
    use_leaf_embeddings: bool = False
    leaf_embed_dim: int = 8

    # Optional permutation-equivariant candidate-feature scoring (`> 0` activates shared scorer)
    candidate_feature_dim: int = 0
    candidate_shared_dim: int = 0
    candidate_feature_names: tuple[str, ...] = ()
    candidate_relative_mode: Literal["none", "mean", "max"] = "mean"

    # Optional disjoint peer-cohort Empirical-Bayes prior
    prior: CrossMerchantPrior | None = None
    prior_strength: float = 1.0
    prior_skip_round_robin: bool = True

    # Online delay-calibrated linear residual (all half-lives in rows -> batch-size invariant!)
    use_online_residual: bool = True
    use_delay_gate: bool = True
    use_wolf: bool = True
    residual_l2: float = 2.0
    residual_halflife_rows: float = 240.0
    shift_halflife_rows: float = 60.0
    wolf_c: float = 3.5
    use_dof_halflife: bool = True
    dof_ref: float = 64.0
    guard_sparse_binary_wolf: bool = True
    sparse_binary_hl_cap: float = 8.0
    auto_binary_cv_deviance: bool = True
    gate_halflife_rows: float = 300.0
    gate_prior_weight: float = 25.0
    gate_init: float = 0.5

    # Delayed-feedback & out-of-support exploration (research v4 promoted winners)
    use_pending_hallucination: bool = True
    use_oos_lev_ucb: bool = True
    oos_beta: float = 1.5
    oos_tau: float = 2.0
    oos_ratio_min: float = 3.0
    oos_idle_min_rows: float = 400.0

    # Deterministic UCB (scaled by actual residual innovation std) & BOCPD monitor
    ucb_beta: float = 0.12
    bocpd_hazard: float = 1.0 / 60.0
    bocpd_max_run_length: int = 250

    # Built-in merchant incrementality proof (deterministic entity-hashed ghost holdout; 0.0 = off)
    holdout_frac: float = 0.0
    holdout_salt: str = "theseus-prod-holdout-v3"

    @classmethod
    def for_bounded_margin(cls, num_arms: int, **kwargs: Any) -> ProdConfig:
        """Low-risk preset for hard-bounded-loss decision spaces (e.g., masked offer floors).

        Uses an external `ConstraintFilter` for hard downside bounds so the adaptive loop
        can use lighter firewall lag (1 batch) and less conservative Lag-gate shrinkage
        while preserving full variance stability (`residual_halflife_rows=200`).
        """
        defaults: dict[str, Any] = {
            "backbone_type": "auto",
            "use_firewall": True,
            "firewall_lag_batches": 1,
            "residual_halflife_rows": 200.0,
            "shift_halflife_rows": 48.0,
            "gate_halflife_rows": 180.0,
            "gate_prior_weight": 10.0,
            "gate_init": 0.72,
            "ucb_beta": 0.14,
        }
        defaults.update(kwargs)
        return cls(num_arms=num_arms, **defaults)


@dataclass(frozen=True)
class IncrementalityProof:
    """Live ghost-holdout incrementality ledger proving incremental lift over merchant baseline."""

    holdout_frac: float
    treat_n: int
    holdout_n: int
    treat_mean: float
    holdout_mean: float
    lift_abs: float
    lift_pct: float
    ci95_lo: float
    ci95_hi: float
    p_value: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "holdout_frac": round(self.holdout_frac, 4),
            "treat_n": self.treat_n,
            "holdout_n": self.holdout_n,
            "treat_mean": round(self.treat_mean, 4),
            "holdout_mean": round(self.holdout_mean, 4),
            "lift_abs": round(self.lift_abs, 4),
            "lift_pct": round(self.lift_pct, 2),
            "ci95_lo": round(self.ci95_lo, 4),
            "ci95_hi": round(self.ci95_hi, 4),
            "p_value": round(self.p_value, 6),
        }


@dataclass(frozen=True)
class DecisionExplanation:
    """Plain-English, exact additive explanation emitted per decision for merchant dashboards.

    Guarantees two exact algebraic identities:
      1. `base_score + recent_shift_delta == predicted_value`
      2. `sum(c for _, c in all_shift_drivers) == recent_shift_delta` (even when clamped!)
    """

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
            "t_decision": self.t_decision,
            "chosen_arm": self.chosen_arm,
            "chosen_arm_name": self.chosen_arm_name,
            "base_score": round(self.base_score, 4),
            "recent_shift_delta": round(self.recent_shift_delta, 4),
            "predicted_value": round(self.predicted_value, 4),
            "delay_confidence": round(self.delay_confidence, 4),
            "top_shift_drivers": [
                {"feature": f, "contribution": round(c, 4)} for f, c in self.top_shift_drivers
            ],
            "guardrail_applied": self.guardrail_applied,
            "guardrail_reason": self.guardrail_reason,
            "is_holdout": self.is_holdout,
        }


@dataclass(frozen=True)
class ProdDecisionBatch:
    """Decision packet returned by `TheseusProdEngine.select_actions`."""

    t_decision: int
    actions: np.ndarray
    propensities: np.ndarray
    pred_base: np.ndarray
    pred_shift_delta: np.ndarray
    pred_full: np.ndarray
    pred_std: np.ndarray  # reward-unit predictive standard deviation (N, A)
    delay_confidence: float
    guardrail_interventions: int
    hot_ms: float
    snapshot: DecisionSnapshot
    explanations: tuple[DecisionExplanation, ...] = ()
    is_holdout: np.ndarray | None = None
    pred_fast_raw: np.ndarray | None = None


class BusinessGuardrailFilter:
    """Domain-agnostic external `ConstraintFilter` wrapping merchant-defined business rules
    (e.g., gross-margin floors, VIP no-block lists, max retry caps).
    """

    def __init__(self, mask_fn: MaskPredicateFn, reason: str = "business_guardrail") -> None:
        self._mask_fn = mask_fn
        self.reason = str(reason)

    def get_mask(self, X: np.ndarray, num_outputs: int) -> np.ndarray:
        mask = np.asarray(self._mask_fn(X, num_outputs), dtype=np.bool_)
        if mask.shape != (X.shape[0], num_outputs):
            raise ValueError(
                f"Guardrail mask shape {mask.shape} does not match expected {(X.shape[0], num_outputs)}"
            )
        if X.shape[0] > 0 and not np.all(np.any(mask, axis=1)):
            raise ValueError("Guardrail mask forbids every arm for at least one context row")
        return mask


class _OnlineFeatureScaler:
    """Leakage-free Welford online feature standardizer shared across Anchor & Residual."""

    def __init__(
        self,
        feature_dim: int,
        std_clip: float = 8.0,
        prior: CrossMerchantPrior | None = None,
        prior_strength: float = 1.0,
    ) -> None:
        self.feature_dim = int(feature_dim)
        self.std_clip = float(std_clip)
        if prior is not None and prior.feature_n > 0 and prior_strength > 0.0:
            if int(prior.feature_dim) != self.feature_dim:
                raise ValueError(
                    f"CrossMerchantPrior feature_dim={prior.feature_dim} != expected {self.feature_dim}"
                )
            n0 = min(int(prior.feature_n), max(10, int(round(50.0 * float(prior_strength)))))
            peer_var = np.maximum(np.asarray(prior.feature_m2, dtype=np.float64) / max(int(prior.feature_n), 1), 1e-8)
            self._n = n0
            self._mean = np.asarray(prior.feature_mean, dtype=np.float64).copy()
            self._m2 = np.maximum(peer_var * n0, 1e-4)
        else:
            self._n = 0
            self._mean = np.zeros(self.feature_dim, dtype=np.float64)
            self._m2 = np.ones(self.feature_dim, dtype=np.float64)

    def transform(self, X: np.ndarray, update_stats: bool = False) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected 2D array with feature_dim={self.feature_dim}, got shape {X_arr.shape}"
            )
        if X_arr.shape[0] == 0:
            return np.empty((0, self.feature_dim), dtype=np.float64)
        if update_stats:
            m = X_arr.shape[0]
            batch_mean = np.mean(X_arr, axis=0)
            batch_m2 = np.sum((X_arr - batch_mean[None, :]) ** 2, axis=0)
            if self._n == 0:
                self._mean = batch_mean
                self._m2 = np.maximum(batch_m2, 1e-4)
                self._n = m
            else:
                new_n = self._n + m
                delta = batch_mean - self._mean
                self._mean = self._mean + delta * (m / new_n)
                self._m2 = self._m2 + batch_m2 + (delta**2) * (self._n * m / new_n)
                self._n = new_n
        var = self._m2 / max(self._n, 1)
        min_scale = np.maximum(1e-2, 1e-2 * np.abs(self._mean))
        scale = np.maximum(np.sqrt(np.maximum(var, 0.0)), min_scale)
        return np.clip((X_arr - self._mean) / scale, -self.std_clip, self.std_clip)


class OfflineLightGBMBackbone:
    """Adaptive Firewalled Nonlinear Backbone (`LGBMRegressor` per arm) with Empirical-Bayes
    peer prior anchoring, unpenalized-intercept Ridge normal equations, and blocked 2-fold OOS
    promotion gating.
    """

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        config: ProdConfig,
        prior: CrossMerchantPrior | None = None,
    ) -> None:
        self.num_arms = int(num_arms)
        self.feature_dim = int(feature_dim)
        self.config = config
        p = self.feature_dim + 1
        self._eye_p = np.eye(p, dtype=np.float64)
        self._reg_eye = np.eye(p, dtype=np.float64) * config.backbone_l2
        # Unpenalized intercept for point estimate so constant-target arms fit without shrinkage bias,
        # while leverage uses full `backbone_l2` diagonal so unpulled arms never explode to 1e6 std!
        self._reg_eye[-1, -1] = 1e-6
        self._lev_eye = np.eye(p, dtype=np.float64) * config.backbone_l2
        self._lev_pad = self._lev_eye - self._reg_eye

        self._prior_lam = np.array([self._reg_eye.copy() for _ in range(num_arms)])
        self._prior_b = np.zeros((num_arms, p), dtype=np.float64)
        self._ridge_inv = np.array([np.linalg.inv(self._lev_eye) for _ in range(num_arms)])
        self._ridge_theta = np.zeros((num_arms, p), dtype=np.float64)

        w_p = max(float(config.prior_strength), 0.0)
        if prior is not None and w_p > 0.0:
            if int(prior.num_arms) != self.num_arms or int(prior.feature_dim) != self.feature_dim:
                raise ValueError(
                    f"CrossMerchantPrior shape {(prior.num_arms, prior.feature_dim)} "
                    f"!= engine {(self.num_arms, self.feature_dim)}"
                )
            th_all = np.asarray(prior.prior_theta, dtype=np.float64)
            prec_all = np.asarray(prior.prior_precision, dtype=np.float64)
            if th_all.shape != (self.num_arms, p) or prec_all.shape != (self.num_arms, p, p):
                raise ValueError(
                    f"CrossMerchantPrior array shapes {th_all.shape}/{prec_all.shape} "
                    f"do not match expected {(self.num_arms, p)}/{(self.num_arms, p, p)}"
                )
            if not (np.all(np.isfinite(th_all)) and np.all(np.isfinite(prec_all))):
                raise ValueError("CrossMerchantPrior contains non-finite weights or precision values")
            eye_p = np.eye(p, dtype=np.float64)
            for a in range(self.num_arms):
                p_mat = 0.5 * (prec_all[a] + prec_all[a].T)
                eigvals, eigvecs = np.linalg.eigh(p_mat)
                if float(np.min(eigvals)) < 0.0:
                    p_mat = (eigvecs * np.maximum(eigvals, 1e-6)) @ eigvecs.T
                th_p = th_all[a]
                self._prior_lam[a] = self._reg_eye + w_p * p_mat
                self._prior_b[a] = w_p * (p_mat @ th_p)
                self._ridge_theta[a] = np.linalg.solve(self._prior_lam[a], self._prior_b[a])
                self._ridge_inv[a] = np.linalg.solve(self._prior_lam[a] + self._lev_pad, eye_p)

        self._ridge_lam = self._prior_lam.copy()
        self._ridge_b = self._prior_b.copy()

        self._lgbm_boosters: list[Any | None] = [None] * num_arms
        self._leaf_values: list[np.ndarray | None] = [None] * num_arms
        self.refit_count = 0

    @staticmethod
    def _extract_leaf_values(booster: Any) -> np.ndarray | None:
        dm = booster.dump_model()
        if dm.get("average_output", False):
            return None
        trees = dm.get("tree_info", [])
        if not trees:
            return None
        n_t = len(trees)
        max_l = max(int(t["num_leaves"]) for t in trees)
        lv = np.zeros((n_t, max_l), dtype=np.float64)
        for ti, tr in enumerate(trees):
            stack = [tr["tree_structure"]]
            while stack:
                node = stack.pop()
                if "leaf_index" in node:
                    lv[ti, int(node["leaf_index"])] = float(node["leaf_value"])
                else:
                    stack.append(node["left_child"])
                    stack.append(node["right_child"])
        return lv

    @property
    def lgbm_boosters(self) -> list[Any | None]:
        return self._lgbm_boosters

    def has_any_lgbm(self) -> bool:
        return any(b is not None for b in self._lgbm_boosters)

    def update_ridge(
        self,
        phi: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> None:
        """Exact incremental sufficient-statistic update on confirmed firewalled data."""
        p = self.feature_dim + 1
        eye_p = np.eye(p, dtype=np.float64)
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                pa = phi[m]
                if sample_weights is None:
                    self._ridge_lam[a] += pa.T @ pa
                    self._ridge_b[a] += pa.T @ rewards[m]
                else:
                    wa = np.asarray(sample_weights[m], dtype=np.float64)
                    self._ridge_lam[a] += (pa.T * wa[None, :]) @ pa
                    self._ridge_b[a] += (pa.T * (wa * rewards[m])[None, :]).sum(axis=1)
                self._ridge_theta[a] = np.linalg.solve(self._ridge_lam[a], self._ridge_b[a])
                self._ridge_inv[a] = np.linalg.solve(self._ridge_lam[a] + self._lev_pad, eye_p)

    def rebuild_ridge(self, phi_all: np.ndarray, actions: np.ndarray, rewards: np.ndarray) -> None:
        """Re-synchronize Ridge normal equations with current scaler frame on periodic refit."""
        p = self.feature_dim + 1
        eye_p = np.eye(p, dtype=np.float64)
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                pa = phi_all[m]
                lam = pa.T @ pa + self._prior_lam[a]
                b = pa.T @ rewards[m] + self._prior_b[a]
                self._ridge_lam[a] = lam
                self._ridge_b[a] = b
                self._ridge_theta[a] = np.linalg.solve(lam, b)
                self._ridge_inv[a] = np.linalg.solve(lam + self._lev_pad, eye_p)
            else:
                self._ridge_lam[a] = self._prior_lam[a].copy()
                self._ridge_b[a] = self._prior_b[a].copy()
                self._ridge_inv[a] = np.linalg.solve(self._prior_lam[a] + self._lev_pad, eye_p)
                self._ridge_theta[a] = np.linalg.solve(self._prior_lam[a], self._prior_b[a])

    def refit_nonlinear(
        self,
        X_raw: np.ndarray,
        phi_all: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        update_live_ridge: bool = True,
    ) -> list[int]:
        """Refit Ridge in current scaler coordinates and promote regularized per-arm
        `LGBMRegressor` ONLY when it beats unpenalized-intercept Ridge on blocked 2-fold OOS MSE.

        Returns the list of arm indices whose backbone prediction function changed.
        """
        if update_live_ridge:
            self.rebuild_ridge(phi_all, actions, rewards)
        changed_arms: list[int] = []
        if (
            not self.config.use_offline_backbone
            or self.config.backbone_type == "ridge"
            or X_raw.shape[0] < self.config.backbone_min_rows
        ):
            return changed_arms

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for a in range(self.num_arms):
                m = actions == a
                n_a = int(np.sum(m))
                had_booster = self._lgbm_boosters[a] is not None
                if n_a < self.config.backbone_min_arm_rows:
                    if had_booster:
                        self._lgbm_boosters[a] = None
                        self._leaf_values[a] = None
                        changed_arms.append(a)
                    continue

                Xa = X_raw[m]
                pa = phi_all[m]
                ra = rewards[m]
                # Skip tree promotion on near-constant targets (unpenalized Ridge is already exact!)
                if float(np.std(ra)) < 1e-8:
                    if had_booster:
                        self._lgbm_boosters[a] = None
                        self._leaf_values[a] = None
                        changed_arms.append(a)
                    continue

                # Chronologically blocked 2-fold CV (avoids adjacent-row autocorrelation leakage!)
                mid = n_a // 2
                if mid < 15 or (n_a - mid) < 15:
                    if had_booster:
                        self._lgbm_boosters[a] = None
                        self._leaf_values[a] = None
                        changed_arms.append(a)
                    continue
                f0 = np.arange(0, mid)
                f1 = np.arange(mid, n_a)
                lgbm_oos = np.empty(n_a, dtype=np.float64)
                ridge_oos = np.empty(n_a, dtype=np.float64)
                for tr, va in ((f0, f1), (f1, f0)):
                    th_tr = np.linalg.solve(
                        pa[tr].T @ pa[tr] + self._prior_lam[a],
                        pa[tr].T @ ra[tr] + self._prior_b[a],
                    )
                    ridge_oos[va] = pa[va] @ th_tr
                    cv_m = LGBMRegressor(
                        n_estimators=self.config.backbone_n_estimators,
                        num_leaves=self.config.backbone_num_leaves,
                        max_depth=4,
                        learning_rate=self.config.backbone_lr,
                        min_child_samples=max(12, min(25, len(tr) // 6)),
                        subsample=0.85,
                        colsample_bytree=0.9,
                        reg_lambda=5.0,
                        random_state=self.config.seed + a,
                        n_jobs=1,
                        verbose=-1,
                    )
                    cv_m.fit(Xa[tr], ra[tr])
                    lgbm_oos[va] = np.asarray(cv_m.booster_.predict(Xa[va]), dtype=np.float64)

                mse_lgbm = float(np.mean((ra - lgbm_oos) ** 2))
                mse_ridge = float(np.mean((ra - ridge_oos) ** 2))
                if mse_lgbm < mse_ridge * 0.985:
                    model = LGBMRegressor(
                        n_estimators=self.config.backbone_n_estimators,
                        num_leaves=self.config.backbone_num_leaves,
                        max_depth=4,
                        learning_rate=self.config.backbone_lr,
                        min_child_samples=max(15, min(30, n_a // 8)),
                        subsample=0.85,
                        colsample_bytree=0.9,
                        reg_lambda=5.0,
                        random_state=self.config.seed + a,
                        n_jobs=1,
                        verbose=-1,
                    )
                    model.fit(Xa, ra)
                    self._lgbm_boosters[a] = model.booster_
                    self._leaf_values[a] = self._extract_leaf_values(model.booster_)
                    changed_arms.append(a)
                else:
                    if had_booster:
                        changed_arms.append(a)
                    self._lgbm_boosters[a] = None
                    self._leaf_values[a] = None
        self.refit_count += 1
        return changed_arms

    def predict_ridge_only(self, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return strictly linear Ridge anchor `(base_scores, base_leverage)` of shape `(N, A)`."""
        n = phi.shape[0]
        if n == 0:
            empty = np.empty((0, self.num_arms), dtype=np.float64)
            return empty, empty
        scores = phi @ self._ridge_theta.T
        proj = np.matmul(phi[None, :, :], self._ridge_inv)  # (A, N, p)
        leverage = np.maximum(np.sum(proj * phi[None, :, :], axis=2).T, 1e-8)
        return scores.reshape(n, self.num_arms), leverage

    def predict_ridge_with_pending(
        self,
        phi: np.ndarray,
        pend_gram: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return Ridge `(base_scores, base_leverage)` with pending-Gram hallucination leverage."""
        p = self.feature_dim + 1
        if pend_gram is None or pend_gram.shape != (self.num_arms, p, p):
            return self.predict_ridge_only(phi)
        n = phi.shape[0]
        if n == 0:
            empty = np.empty((0, self.num_arms), dtype=np.float64)
            return empty, empty
        scores = (phi @ self._ridge_theta.T).reshape(n, self.num_arms)
        inv_eff = self._ridge_inv.copy()
        nz = np.flatnonzero(np.any(pend_gram != 0.0, axis=(1, 2)))
        if nz.size > 0:
            lam_eff = self._ridge_lam[nz] + self._lev_pad + pend_gram[nz]
            lam_sym = 0.5 * (lam_eff + lam_eff.swapaxes(-1, -2))
            eye_b = np.broadcast_to(self._eye_p, (nz.size, p, p))
            inv_eff[nz] = np.linalg.solve(lam_sym, eye_b)
        proj = np.matmul(phi[None, :, :], inv_eff)
        leverage = np.maximum(np.sum(proj * phi[None, :, :], axis=2).T, 1e-8)
        return scores, leverage

    def predict_ridge_chosen(self, phi: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Fast O(N*p) Ridge anchor prediction strictly on specified actions (no leverage)."""
        if phi.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        return np.sum(phi * self._ridge_theta[actions], axis=1)

    def predict_chosen_lgbm(
        self,
        X_raw: np.ndarray,
        actions: np.ndarray,
        fallback: np.ndarray,
        precomputed_leaves: dict[int, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Evaluate LGBM boosters ONLY on the rows assigned to each arm (K*x faster)."""
        out = fallback.copy()
        n = X_raw.shape[0]
        if n == 0 or not self.config.use_offline_backbone:
            return out
        X_c: np.ndarray | None = None
        for a, booster in enumerate(self._lgbm_boosters):
            if booster is None:
                continue
            m = actions == a
            if not np.any(m):
                continue
            if precomputed_leaves is not None and a in precomputed_leaves and self._leaf_values[a] is not None:
                lv = self._leaf_values[a]
                assert lv is not None
                leaves_m = precomputed_leaves[a][m]
                if leaves_m.ndim == 1:
                    leaves_m = leaves_m.reshape(-1, 1)
                n_t = lv.shape[0]
                out[m] = lv[np.arange(n_t)[None, :], leaves_m[:, :n_t]].sum(axis=1)
            else:
                if X_c is None:
                    X_c = (
                        X_raw
                        if (X_raw.dtype == np.float64 and X_raw.flags.c_contiguous)
                        else np.ascontiguousarray(X_raw, dtype=np.float64)
                    )
                out[m] = np.asarray(
                    booster.predict(X_c[m], validate_features=False), dtype=np.float64
                )
        return out

    def predict(
        self,
        X_raw: np.ndarray,
        phi: np.ndarray,
        pend_gram: np.ndarray | None = None,
        leaf_out: dict[int, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(base_scores, base_leverage)` both of shape `(N, A)`."""
        scores, leverage = self.predict_ridge_with_pending(phi, pend_gram)
        n = phi.shape[0]
        if n == 0:
            return scores, leverage
        if self.config.use_offline_backbone and self.config.backbone_type in ("lgbm", "auto"):
            X_c: np.ndarray | None = None
            for a, booster in enumerate(self._lgbm_boosters):
                if booster is None:
                    continue
                if X_c is None:
                    X_c = (
                        X_raw
                        if (X_raw.dtype == np.float64 and X_raw.flags.c_contiguous)
                        else np.ascontiguousarray(X_raw, dtype=np.float64)
                    )
                lv = self._leaf_values[a] if leaf_out is not None else None
                if leaf_out is not None and lv is not None:
                    leaves = np.asarray(
                        booster.predict(X_c, pred_leaf=True, validate_features=False),
                        dtype=np.int64,
                    )
                    if leaves.ndim == 1:
                        leaves = leaves.reshape(n, 1)
                    leaf_out[a] = leaves
                    n_t = lv.shape[0]
                    scores[:, a] = lv[np.arange(n_t)[None, :], leaves[:, :n_t]].sum(axis=1)
                else:
                    scores[:, a] = np.asarray(
                        booster.predict(X_c, validate_features=False), dtype=np.float64
                    )
        return scores, leverage


class DelayCalibratedLinearResidual:
    """Fast online linear residual fitted on dynamic-base errors `e = r - f_base(x, a)`:
    1. Row-half-life parameterized discounted Ridge (batch-size invariant!)
    2. Dimensionally exact BOCPD-gated WoLF: `pred_var = sigma2 * (1 + leverage)`
    3. Scale-invariant (dimensionless) Lag-tau Empirical-Bayes shrinkage scalar `g_lag in [0, 1]`
    4. Exact re-anchoring when the offline backbone refreshes (zero double-counting!).
    """

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        config: ProdConfig,
        prior: CrossMerchantPrior | None = None,
    ) -> None:
        self.num_arms = int(num_arms)
        self.feature_dim = int(feature_dim)
        self.config = config
        p = self.feature_dim + 1
        self._eye_p = np.eye(p, dtype=np.float64)
        self._eye = np.eye(p, dtype=np.float64) * config.residual_l2
        self._eye[-1, -1] = max(config.residual_l2 * 0.25, 1e-4)
        self._eye_inv = np.linalg.inv(self._eye)

        self._lam = np.array([self._eye.copy() for _ in range(num_arms)])
        self._b = np.zeros((num_arms, p), dtype=np.float64)
        self._inv = np.array([self._eye_inv.copy() for _ in range(num_arms)])
        self._delta = np.zeros((num_arms, p), dtype=np.float64)

        # Running innovation variance (scale-invariant normalizer across CTR, [0,1], USD, GBP!)
        if (
            prior is not None
            and config.prior_strength > 0.0
            and np.isfinite(prior.residual_sigma2)
            and prior.residual_sigma2 > 0.0
        ):
            self._sigma2_ema = max(float(prior.residual_sigma2), 1e-10)
            self._sigma2_init = True
        else:
            self._sigma2_ema = 1.0
            self._sigma2_init = False

        # Dimensionless Lag-tau James-Stein shrinkage state (normalized by sqrt(sigma2_ema))
        prior_w = float(config.gate_prior_weight)
        init_g = float(np.clip(config.gate_init, 0.0, 1.0))
        self._gate_cov_ema: float = init_g * 0.25 * prior_w
        self._gate_var_ema: float = 0.25 * prior_w
        self._gate_weight: float = prior_w
        self.g_lag: float = init_g if config.use_delay_gate else 1.0

    @property
    def delta_weights(self) -> np.ndarray:
        return self._delta

    @property
    def innovation_std(self) -> float:
        return float(np.sqrt(max(self._sigma2_ema, 1e-12)))

    def reset_arms(self, arms: Sequence[int]) -> None:
        """Reset residual normal equations for arms whose offline backbone just refreshed."""
        p = self.feature_dim + 1
        for a in arms:
            self._lam[a] = self._eye.copy()
            self._b[a] = np.zeros(p, dtype=np.float64)
            self._inv[a] = self._eye_inv.copy()
            self._delta[a] = np.zeros(p, dtype=np.float64)

    def predict(self, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(clamped_res_scores, unclamped_res_scores, res_leverage)` of shape `(N, A)`."""
        n = phi.shape[0]
        if n == 0:
            empty = np.empty((0, self.num_arms), dtype=np.float64)
            return empty, empty, empty
        unclamped = phi @ self._delta.T
        if self._sigma2_init:
            bound = 3.5 * self.innovation_std
            clamped = np.clip(unclamped, -bound, bound)
        else:
            clamped = unclamped
        proj = np.matmul(phi[None, :, :], self._inv)
        leverage = np.maximum(np.sum(proj * phi[None, :, :], axis=2).T, 1e-8)
        return clamped, unclamped, leverage

    def predict_with_pending(
        self,
        phi: np.ndarray,
        pend_gram: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(clamped, unclamped, leverage)` with pending-Gram hallucination inflation."""
        p = self.feature_dim + 1
        if pend_gram is None or pend_gram.shape != (self.num_arms, p, p):
            return self.predict(phi)
        n = phi.shape[0]
        if n == 0:
            empty = np.empty((0, self.num_arms), dtype=np.float64)
            return empty, empty, empty
        unclamped = phi @ self._delta.T
        if self._sigma2_init:
            bound = 3.5 * self.innovation_std
            clamped = np.clip(unclamped, -bound, bound)
        else:
            clamped = unclamped
        inv_eff = self._inv.copy()
        nz = np.flatnonzero(np.any(pend_gram != 0.0, axis=(1, 2)))
        if nz.size > 0:
            lam_eff = self._lam[nz] + pend_gram[nz]
            lam_sym = 0.5 * (lam_eff + lam_eff.swapaxes(-1, -2))
            eye_b = np.broadcast_to(self._eye_p, (nz.size, p, p))
            inv_eff[nz] = np.linalg.solve(lam_sym, eye_b)
        proj = np.matmul(phi[None, :, :], inv_eff)
        leverage = np.maximum(np.sum(proj * phi[None, :, :], axis=2).T, 1e-8)
        return clamped, unclamped, leverage

    def predict_chosen_mean(self, phi: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Fast O(N*p) clamped residual prediction strictly on specified actions (no leverage)."""
        if phi.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        unclamped = np.sum(phi * self._delta[actions], axis=1)
        if self._sigma2_init:
            bound = 3.5 * self.innovation_std
            return np.clip(unclamped, -bound, bound)
        return unclamped

    def effective_halflife_rows(self, halflife_mult: float = 1.0) -> float:
        """Effective forgetting half-life in rows with optional `(A * p) / dof_ref` DOF scaling."""
        p = self.feature_dim + 1
        dof_scale = (
            max(1.0, float(self.num_arms * p) / max(float(self.config.dof_ref), 1.0))
            if self.config.use_dof_halflife
            else 1.0
        )
        hl_m = max(float(halflife_mult), 1.0)
        return max(float(self.config.residual_halflife_rows) * dof_scale * hl_m, 10.0)

    def update_lag_gate(
        self,
        pred_base_chosen: np.ndarray,
        pred_fast_chosen: np.ndarray,
        rewards: np.ndarray,
    ) -> float:
        """Update dimensionless Lag-tau Empirical-Bayes shrinkage scalar from decision-time snapshots."""
        if not self.config.use_delay_gate:
            self.g_lag = 1.0
            return 1.0
        n = len(rewards)
        if n == 0:
            return self.g_lag
        # Dimensionless normalization -> identical prior strength on [0, 0.05] CTR & $1,000 baskets!
        scale = self.innovation_std if self._sigma2_init else max(float(np.std(rewards)), 1e-4)
        inv_scale = 1.0 / max(scale, 1e-6)
        e_obs = (rewards - pred_base_chosen) * inv_scale
        e_hat = pred_fast_chosen * inv_scale
        rho = float(2.0 ** (-n / max(self.config.gate_halflife_rows, 10.0)))
        self._gate_cov_ema = rho * self._gate_cov_ema + float(np.sum(e_hat * e_obs))
        self._gate_var_ema = rho * self._gate_var_ema + float(np.sum(e_hat**2))
        self._gate_weight = rho * self._gate_weight + float(n)
        eps = 1e-4 * max(self._gate_weight, 1.0)
        self.g_lag = float(np.clip(self._gate_cov_ema / (self._gate_var_ema + eps), 0.0, 1.0))
        return self.g_lag

    def _robust_batch_var(self, vals: np.ndarray) -> float:
        """50%-breakdown MAD floored by 20%-trimmed MSE (Stage 2 research hardening)."""
        if vals.size < 4:
            return max(float(np.mean(vals**2)), 1e-10)
        med = float(np.median(vals))
        mad_std = 1.4826 * float(np.median(np.abs(vals - med)))
        n_trim = max(1, int(0.80 * vals.size))
        trimmed_mse = float(np.mean(np.sort(vals**2)[:n_trim]))
        return max(mad_std**2, trimmed_mse, 1e-10)

    def compute_robust_bocpd_signal(
        self,
        phi: np.ndarray,
        actions: np.ndarray,
        e_targets: np.ndarray,
        disable_wolf: bool = False,
    ) -> float:
        """WoLF-robust scale-free `log1p(rob_mse / prev_s2)` for BOCPD without mutating state."""
        n = phi.shape[0]
        if n == 0:
            return 0.0
        use_wolf_eff = self.config.use_wolf and (not disable_wolf)
        idx = np.arange(n)
        pred_res, _, leverage = self.predict(phi)
        innov = e_targets - pred_res[idx, actions]
        row_sq = innov**2
        prev_s2 = (
            self._sigma2_ema
            if self._sigma2_init
            else (
                self._robust_batch_var(innov)
                if use_wolf_eff
                else max(float(np.mean(row_sq)), 1e-10)
            )
        )
        if use_wolf_eff:
            pred_var = max(prev_s2, 1e-12) * (1.0 + np.maximum(leverage[idx, actions], 0.0))
            z2 = row_sq / np.maximum(pred_var, 1e-12)
            w_raw = 1.0 / (1.0 + z2 / (max(self.config.wolf_c, 0.5) ** 2))
            rob_mse = float(np.sum(w_raw * row_sq) / max(float(np.sum(w_raw)), 1e-8))
        else:
            rob_mse = float(np.mean(row_sq))
        return float(np.log1p(rob_mse / max(prev_s2, 1e-10)))

    def update_weights(
        self,
        phi: np.ndarray,
        actions: np.ndarray,
        e_targets: np.ndarray,
        shift_prob: float,
        only_arms: Sequence[int] | None = None,
        update_sigma: bool = True,
        disable_wolf: bool = False,
        halflife_mult: float = 1.0,
    ) -> float:
        """Closed-form row-half-life discounted Ridge residual update with MAD/20%-trimmed
        cold-start variance and BOCPD-gated WoLF outlier weights."""
        n = phi.shape[0]
        if n == 0:
            return 0.0

        use_wolf_eff = self.config.use_wolf and (not disable_wolf)
        idx = np.arange(n)
        pred_res, _, leverage = self.predict(phi)
        innov = e_targets - pred_res[idx, actions]
        batch_mse = float(np.mean(innov**2))

        if not self._sigma2_init and update_sigma:
            init_var = self._robust_batch_var(innov) if use_wolf_eff else max(batch_mse, 1e-10)
            self._sigma2_ema = max(init_var, 1e-10)
            self._sigma2_init = True

        prev_sigma2 = self._sigma2_ema if self._sigma2_init else max(batch_mse, 1e-10)

        if use_wolf_eff:
            pred_var = self._sigma2_ema * (1.0 + leverage[idx, actions])
            z2 = (innov**2) / np.maximum(pred_var, 1e-12)
            w_raw = 1.0 / (1.0 + z2 / (max(self.config.wolf_c, 0.5) ** 2))
            p_sh = float(np.clip(shift_prob, 0.0, 1.0))
            wolf_w = (1.0 - p_sh) * w_raw + p_sh
            rob_mse = float(np.sum(wolf_w * (innov**2)) / max(float(np.sum(wolf_w)), 1e-8))
        else:
            wolf_w = np.ones(n, dtype=np.float64)
            rob_mse = batch_mse

        std_signal = float(np.log1p(rob_mse / max(prev_sigma2, 1e-10)))

        if update_sigma:
            rho_s = float(2.0 ** (-n / 200.0))
            self._sigma2_ema = max(rho_s * self._sigma2_ema + (1.0 - rho_s) * rob_mse, 1e-10)

        # Row-half-life parameterized forgetting with DOF & sparse-binary scaling
        p_sh = float(np.clip(shift_prob, 0.0, 1.0))
        p = self.feature_dim + 1
        dof_scale = (
            max(1.0, float(self.num_arms * p) / max(float(self.config.dof_ref), 1.0))
            if self.config.use_dof_halflife
            else 1.0
        )
        hl_m = max(float(halflife_mult), 1.0)
        hl_base = self.effective_halflife_rows(halflife_mult=hl_m)
        hl_shift = max(
            min(float(self.config.shift_halflife_rows) * float(np.sqrt(dof_scale * hl_m)), hl_base),
            5.0,
        )
        hl_eff = (1.0 - p_sh) * hl_base + p_sh * hl_shift
        g_row = float(2.0 ** (-1.0 / hl_eff))
        exps = np.arange(n - 1, -1, -1, dtype=np.float64)
        decay_w = np.power(g_row, exps) * wolf_w
        gn = float(g_row**n)

        target_arms = range(self.num_arms) if only_arms is None else tuple(int(a) for a in only_arms)
        eye_p = np.eye(p, dtype=np.float64)
        for a in target_arms:
            self._lam[a] = gn * self._lam[a] + (1.0 - gn) * self._eye
            self._b[a] *= gn
            m = actions == a
            if np.any(m):
                pa = phi[m]
                wa = decay_w[m]
                self._lam[a] += (pa.T * wa[None, :]) @ pa
                self._b[a] += (pa.T * (wa * e_targets[m])[None, :]).sum(axis=1)
            self._lam[a] = 0.5 * (self._lam[a] + self._lam[a].T)
            self._inv[a] = np.linalg.solve(self._lam[a], eye_p)
            self._delta[a] = self._inv[a] @ self._b[a]
        return std_signal


class TheseusProdEngine:
    """Explainable, deterministic SMB/mid-market adaptive decision engine (`prod` branch)."""

    def __init__(
        self,
        config: ProdConfig,
        constraint_filter: ConstraintFilter | None = None,
    ) -> None:
        self.config = config
        self.num_arms = int(config.num_arms)
        self.constraint_filter = constraint_filter

        self._candidate_mode: bool = int(config.candidate_feature_dim) > 0
        self._internal_arms: int = 1 if self._candidate_mode else self.num_arms
        self._auto_mode: bool = (
            config.backbone_type == "auto" and bool(config.use_offline_backbone)
        )
        self._active_expert: ProdExpertType = (
            "lgbm"
            if (config.backbone_type == "lgbm" and config.use_offline_backbone)
            else "ridge"
        )
        self._leaf_gen: int = 0
        self._cv_using_deviance: bool | None = None
        self._pend_gram_nl: np.ndarray | None = None
        self._pending_grams_nl: dict[int, tuple[np.ndarray, int]] = {}
        self._pending_pop_ops: int = 0

        self._scaler: _OnlineFeatureScaler | None = None
        self._backbone: OfflineLightGBMBackbone | None = None
        self._residual: DelayCalibratedLinearResidual | None = None
        self._residual_ridge: DelayCalibratedLinearResidual | None = None
        self._residual_nl: DelayCalibratedLinearResidual | None = None
        self._leaf_proj: ProdGBDTLeafProjector | None = None
        self.bocpd = BOCPDMonitor(
            hazard=config.bocpd_hazard,
            max_run_length=config.bocpd_max_run_length,
        )
        self.delay_queue: NonDeadlockingDelayQueue[DecisionSnapshot] = NonDeadlockingDelayQueue()

        # Anti-Recency Firewall stores RAW (X, a_internal, r) so confirmation uses current scaler!
        self._firewall_buf: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque()
        self._conf_X: list[np.ndarray] = []
        self._conf_a: list[np.ndarray] = []
        self._conf_r: list[np.ndarray] = []
        self._conf_rows: int = 0

        # Online prequential CV state across ridge / lgbm / lgbm+leaf (`backbone_type == "auto"`)
        self._cv_mse_ridge: float = 0.0
        self._cv_mse_lgbm: float = 0.0
        self._cv_mse_leaf: float = 0.0
        self._cv_init: bool = False
        self._cv_leaf_init: bool = False
        self._cv_rows: int = 0
        self._cv_batches_since_switch: int = 0
        self._auto_switch_count: int = 0

        self._backbone_gen: int = 0
        self._decision_count: int = 0
        self._warm_steps: int = 0
        self._confirmed_batches_since_refit: int = 0
        self.total_guardrail_interventions: int = 0
        self._arm_pulls: np.ndarray = np.zeros(self._internal_arms, dtype=np.int64)
        self._last_pull_row: np.ndarray = np.zeros(self.num_arms, dtype=np.float64)
        self._total_decision_rows: float = 0.0
        self._pending_grams: dict[int, np.ndarray] = {}
        self._pending_order: deque[int] = deque()
        self._pend_gram: np.ndarray | None = None
        self._r_count: int = 0
        self._r_mean: float = 0.0
        self._r_m2: float = 0.0
        self._all_binary_rewards: bool = True
        self._reward_pos_ema: float = 0.5
        self._reward_pos_init: bool = False
        # Live Merchant Incrementality Proof ledger (treatment vs deterministic ghost holdout)
        self._inc_treat_rewards: list[float] = []
        self._inc_holdout_rewards: list[float] = []

    def _active_residual(self) -> DelayCalibratedLinearResidual | None:
        if self._auto_mode:
            if (
                self._active_expert == "lgbm+leaf"
                and self._residual_nl is not None
                and self._leaf_proj is not None
                and self._leaf_proj.is_fitted
            ):
                return self._residual_nl
            if self._active_expert == "ridge" and self._residual_ridge is not None:
                return self._residual_ridge
        return self._residual

    def _is_sparse_binary_rewards(self) -> bool:
        """True strictly on zero-inflated `{0, 1}` rewards (`p_pos < 0.10`), never continuous."""
        return (
            self._all_binary_rewards
            and self._reward_pos_init
            and self._r_count >= 50
            and self._reward_pos_ema < 0.10
        )

    def _is_sparse_binary_regime(self) -> bool:
        """True strictly on zero-inflated `{0, 1}` rewards (`p_pos < 0.10`), never continuous."""
        return bool(self.config.guard_sparse_binary_wolf) and self._is_sparse_binary_rewards()

    def _sparse_binary_hl_mult(self) -> float:
        if not self._is_sparse_binary_regime():
            return 1.0
        cap = max(float(self.config.sparse_binary_hl_cap), 1.0)
        # Scale multiplier around canonical 80-row research baseline so default hl=240 isn't over-frozen
        target_hl = 80.0 * min(0.10 / max(self._reward_pos_ema, 1e-3), cap)
        return float(
            np.clip(target_hl / max(float(self.config.residual_halflife_rows), 1.0), 1.0, cap)
        )

    def _reward_scale(self) -> float:
        """Scale-invariant innovation std (no hardcoded 0.25/0.5 floors -> works on CTR & USD!)."""
        rel_floor = max(1e-6 * max(abs(self._r_mean), 1.0), 1e-6)
        res = self._active_residual()
        if res is not None and res._sigma2_init:
            return max(res.innovation_std, rel_floor)
        if self._residual is not None and self._residual._sigma2_init:
            return max(self._residual.innovation_std, rel_floor)
        if self._r_count < 10:
            return 1.0
        std = float(np.sqrt(max(self._r_m2 / max(self._r_count - 1, 1), 0.0)))
        return max(std, rel_floor)

    def _update_reward_stats(self, rewards: np.ndarray) -> None:
        r = np.asarray(rewards, dtype=np.float64).reshape(-1)
        m = r.size
        if m == 0:
            return
        if self._all_binary_rewards and not np.all((r == 0.0) | (r == 1.0)):
            self._all_binary_rewards = False
        if self._all_binary_rewards:
            pos_rate = float(np.mean(r > 0.5))
            rho_p = float(2.0 ** (-m / 500.0))
            self._reward_pos_ema = (
                rho_p * self._reward_pos_ema + (1.0 - rho_p) * pos_rate
                if self._reward_pos_init
                else pos_rate
            )
            self._reward_pos_init = True
        b_mean = float(np.mean(r))
        b_m2 = float(np.sum((r - b_mean) ** 2))
        if self._r_count == 0:
            self._r_mean = b_mean
            self._r_m2 = b_m2
            self._r_count = m
        else:
            new_n = self._r_count + m
            delta = b_mean - self._r_mean
            self._r_mean += delta * (m / new_n)
            self._r_m2 += b_m2 + (delta**2) * (self._r_count * m / new_n)
            self._r_count = new_n

    def _ensure_initialized(self, feature_dim: int) -> None:
        if self._scaler is None:
            prior = self.config.prior
            self._scaler = _OnlineFeatureScaler(
                feature_dim,
                prior=prior,
                prior_strength=self.config.prior_strength,
            )
            self._backbone = OfflineLightGBMBackbone(
                self._internal_arms, feature_dim, self.config, prior=prior
            )
            want_leaf = self.config.use_offline_backbone and (
                self.config.use_leaf_embeddings
                or (self._auto_mode and self.config.auto_allow_leaf_embeddings)
            )
            if want_leaf:
                self._leaf_proj = ProdGBDTLeafProjector(
                    embed_dim=self.config.leaf_embed_dim, seed=self.config.seed
                )
            if self._auto_mode:
                self._residual = DelayCalibratedLinearResidual(
                    self._internal_arms, feature_dim, self.config, prior=prior
                )
                if self._leaf_proj is not None:
                    self._residual_nl = DelayCalibratedLinearResidual(
                        self._internal_arms,
                        feature_dim + self._leaf_proj.embed_dim,
                        self.config,
                        prior=prior,
                    )
            else:
                res_dim = feature_dim + (
                    self._leaf_proj.embed_dim if self._leaf_proj is not None else 0
                )
                self._residual = DelayCalibratedLinearResidual(
                    self._internal_arms, res_dim, self.config, prior=prior
                )
            p_b = feature_dim + 1
            self._pend_gram = np.zeros((self._internal_arms, p_b, p_b), dtype=np.float64)
            if self._leaf_proj is not None:
                p_nl = feature_dim + self._leaf_proj.embed_dim + 1
                self._pend_gram_nl = np.zeros((self._internal_arms, p_nl, p_nl), dtype=np.float64)

    def _build_residual_phi(
        self,
        X_raw: np.ndarray,
        X_std: np.ndarray,
        for_nl: bool = False,
        precomputed_leaves: dict[int, np.ndarray] | None = None,
        leaf_emb_cache: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        n = X_std.shape[0]
        parts: list[np.ndarray] = [X_std]
        if (for_nl or not self._auto_mode) and self._leaf_proj is not None and self._backbone is not None:
            if leaf_emb_cache:
                emb = leaf_emb_cache[0]
            else:
                emb = self._leaf_proj.transform(
                    self._backbone.lgbm_boosters,
                    X_raw,
                    precomputed_leaves=precomputed_leaves,
                )
                if leaf_emb_cache is not None:
                    leaf_emb_cache.append(emb)
            parts.append(emb)
        parts.append(np.ones((n, 1), dtype=np.float64))
        return np.hstack(parts)

    def _feature_name(self, idx: int) -> str:
        if idx < len(self.config.feature_names):
            return self.config.feature_names[idx]
        return f"feature_{idx}"

    def _raw_cand_name(self, idx: int) -> str:
        if idx < len(self.config.candidate_feature_names):
            return self.config.candidate_feature_names[idx]
        if idx < len(self.config.feature_names):
            return self.config.feature_names[idx]
        cand_d = int(self.config.candidate_feature_dim)
        if idx < cand_d:
            return f"cand_feature_{idx}"
        return f"shared_feature_{idx - cand_d}"

    def _candidate_feature_name(self, idx: int) -> str:
        cand_d = int(self.config.candidate_feature_dim)
        has_rel = self.config.candidate_relative_mode in ("mean", "max") and cand_d > 0
        if has_rel:
            if idx < cand_d:
                return self._raw_cand_name(idx)
            if idx < 2 * cand_d:
                return f"{self._raw_cand_name(idx - cand_d)}_rel"
            return self._raw_cand_name(idx - cand_d)
        return self._raw_cand_name(idx)

    def _arm_name(self, arm: int, candidate_names: Sequence[str] | None = None) -> str:
        if candidate_names is not None and arm < len(candidate_names):
            return str(candidate_names[arm])
        if arm < len(self.config.arm_names):
            return self.config.arm_names[arm]
        return f"candidate_{arm}" if self._candidate_mode else f"arm_{arm}"

    def _resolve_mask_and_cf(
        self, X: np.ndarray, valid_mask_override: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        n = X.shape[0]
        if self.constraint_filter is not None:
            cf_mask = np.asarray(self.constraint_filter.get_mask(X, self.num_arms), dtype=np.bool_)
            base = cf_mask.copy()
        else:
            cf_mask = None
            base = np.ones((n, self.num_arms), dtype=np.bool_)
        if valid_mask_override is not None:
            base &= np.asarray(valid_mask_override, dtype=np.bool_)
        return ActionMask(base).valid_mask, cf_mask

    def _build_mask(
        self, X: np.ndarray, valid_mask_override: np.ndarray | None = None
    ) -> np.ndarray:
        eff_mask, _ = self._resolve_mask_and_cf(X, valid_mask_override=valid_mask_override)
        return eff_mask

    def _compute_holdout_mask(
        self, n: int, t_dec: int, entity_ids: Sequence[str] | None
    ) -> np.ndarray:
        frac = float(np.clip(self.config.holdout_frac, 0.0, 0.5))
        if frac <= 0.0 or n == 0:
            return np.zeros(n, dtype=np.bool_)
        thresh = int(round(frac * 10_000.0))
        salt = self.config.holdout_salt
        out = np.zeros(n, dtype=np.bool_)
        for i in range(n):
            key = str(entity_ids[i]) if entity_ids is not None else f"{t_dec}:{i}"
            digest = hashlib.blake2b(f"{salt}:{key}".encode(), digest_size=4).digest()
            bucket = int.from_bytes(digest, "big") % 10_000
            out[i] = bucket < thresh
        return out

    def _any_residual_sigma2_init(self) -> bool:
        return any(
            res is not None and res._sigma2_init
            for res in (self._residual, self._residual_ridge, self._residual_nl)
        )

    def _push_pending_gram(
        self,
        pend_id: int,
        phi_base: np.ndarray,
        actions_int: np.ndarray,
        X_raw: np.ndarray | None = None,
        X_std: np.ndarray | None = None,
        precomputed_leaves: dict[int, np.ndarray] | None = None,
        leaf_emb_cache: list[np.ndarray] | None = None,
    ) -> None:
        if (
            not self.config.use_pending_hallucination
            or (self._r_count <= 0 and not self._any_residual_sigma2_init())
            or self._pend_gram is None
            or phi_base.shape[0] == 0
        ):
            return
        g_mat = np.zeros_like(self._pend_gram)
        for a in range(self._internal_arms):
            m = actions_int == a
            if np.any(m):
                pa = phi_base[m]
                g_mat[a] = pa.T @ pa
        self._pending_grams[pend_id] = g_mat
        self._pending_order.append(pend_id)
        self._pend_gram += g_mat

        if (
            self._pend_gram_nl is not None
            and self._leaf_proj is not None
            and self._leaf_proj.is_fitted
            and X_raw is not None
            and X_std is not None
        ):
            phi_nl = self._build_residual_phi(
                X_raw,
                X_std,
                for_nl=True,
                precomputed_leaves=precomputed_leaves,
                leaf_emb_cache=leaf_emb_cache,
            )
            g_nl = np.zeros_like(self._pend_gram_nl)
            for a in range(self._internal_arms):
                m = actions_int == a
                if np.any(m):
                    pnl_a = phi_nl[m]
                    g_nl[a] = pnl_a.T @ pnl_a
            self._pending_grams_nl[pend_id] = (g_nl, self._leaf_gen)
            self._pend_gram_nl += g_nl

        while len(self._pending_order) > 64:
            old_id = self._pending_order.popleft()
            old = self._pending_grams.pop(old_id, None)
            if old is not None:
                self._pend_gram -= old
            old_nl = self._pending_grams_nl.pop(old_id, None)
            if old_nl is not None and self._pend_gram_nl is not None:
                old_g_nl, old_lgen = old_nl
                if old_lgen == self._leaf_gen:
                    self._pend_gram_nl -= old_g_nl

    def _recompute_pending_sums(self) -> None:
        if self._pend_gram is not None:
            self._pend_gram.fill(0.0)
            for mat in self._pending_grams.values():
                self._pend_gram += mat
        if self._pend_gram_nl is not None:
            self._pend_gram_nl.fill(0.0)
            for mat_nl, lgen in self._pending_grams_nl.values():
                if lgen == self._leaf_gen:
                    self._pend_gram_nl += mat_nl

    def _pop_pending_gram(self, pend_id: int | None) -> None:
        if pend_id is None:
            return
        entry = self._pending_grams.pop(pend_id, None)
        entry_nl = self._pending_grams_nl.pop(pend_id, None)
        if entry is None and entry_nl is None:
            return
        try:
            self._pending_order.remove(pend_id)
        except ValueError:
            pass
        if entry is not None and self._pend_gram is not None:
            self._pend_gram -= entry
        if entry_nl is not None and self._pend_gram_nl is not None:
            g_nl, lgen = entry_nl
            if lgen == self._leaf_gen:
                self._pend_gram_nl -= g_nl
        self._pending_pop_ops += 1
        if not self._pending_grams:
            if self._pend_gram is not None:
                self._pend_gram.fill(0.0)
            if self._pend_gram_nl is not None:
                self._pend_gram_nl.fill(0.0)
            self._pending_order.clear()
            self._pending_grams_nl.clear()
            self._pending_pop_ops = 0
        elif self._pending_pop_ops >= 32:
            self._recompute_pending_sums()
            self._pending_pop_ops = 0

    def _active_pending_gram(self) -> np.ndarray | None:
        if not self.config.use_pending_hallucination or not self._pending_grams:
            return None
        return self._pend_gram

    def _active_pending_gram_nl(self) -> np.ndarray | None:
        if (
            not self.config.use_pending_hallucination
            or self._pend_gram_nl is None
            or not self._pending_grams_nl
        ):
            return None
        return self._pend_gram_nl

    def _realign_logged_actions_state(
        self,
        snap: DecisionSnapshot,
        a_log: np.ndarray,
        meta: dict[str, Any],
        n: int,
    ) -> None:
        """Align `_arm_pulls`, `_last_pull_row`, and pending grams with logged OPE actions."""
        pol_cnt = np.bincount(snap.actions, minlength=self._internal_arms)
        log_cnt = np.bincount(a_log, minlength=self._internal_arms)
        self._arm_pulls = np.maximum(self._arm_pulls - pol_cnt + log_cnt, 0)

        dec_end = meta.get("_decision_row_end")
        pre_last = meta.get("_pre_last_pull_row")
        if dec_end is not None and isinstance(pre_last, np.ndarray) and pre_last.shape[0] == self._internal_arms:
            dec_val = float(dec_end)
            log_set = {int(v) for v in np.unique(a_log)} if n > 0 else set()
            for arm_i in np.unique(snap.actions):
                ai = int(arm_i)
                if ai not in log_set and abs(float(self._last_pull_row[ai]) - dec_val) < 1e-6:
                    self._last_pull_row[ai] = float(pre_last[ai])
            for ai in log_set:
                self._last_pull_row[ai] = max(float(self._last_pull_row[ai]), dec_val)

        pend_id = meta.get("pend_id")
        if (
            pend_id is not None
            and int(pend_id) in self._pending_grams
            and n > 0
            and self._scaler is not None
        ):
            pid = int(pend_id)
            self._pop_pending_gram(pid)
            X_std_log = self._scaler.transform(snap.X, update_stats=False)
            phi_log = np.hstack([X_std_log, np.ones((n, 1), dtype=np.float64)])
            allow_nl = int(meta.get("_leaf_gen", -1)) == self._leaf_gen
            self._push_pending_gram(
                pid,
                phi_log,
                a_log,
                X_raw=snap.X if allow_nl else None,
                X_std=X_std_log if allow_nl else None,
            )

    def _has_leaf_expert(self) -> bool:
        return (
            self._leaf_proj is not None
            and self._leaf_proj.is_fitted
            and self._residual_nl is not None
        )

    def _score_expert(
        self,
        X_raw: np.ndarray,
        X_std: np.ndarray,
        phi_base: np.ndarray,
        expert: ProdExpertType,
        cached_lgbm: tuple[np.ndarray, np.ndarray] | None = None,
        leaf_out: dict[int, np.ndarray] | None = None,
        leaf_emb_cache: list[np.ndarray] | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        DelayCalibratedLinearResidual,
        np.ndarray,
    ]:
        assert self._backbone is not None and self._residual is not None
        pend_g = self._active_pending_gram()
        pend_g_nl = self._active_pending_gram_nl()
        leaves_cache: dict[int, np.ndarray] = leaf_out if leaf_out is not None else {}
        if self._auto_mode:
            if expert == "ridge":
                base_scores, base_lev = self._backbone.predict_ridge_with_pending(phi_base, pend_g)
                res_obj = (
                    self._residual_ridge
                    if self._residual_ridge is not None
                    else self._residual
                )
                phi_res = phi_base
            elif expert == "lgbm+leaf" and self._residual_nl is not None:
                if cached_lgbm is not None:
                    base_scores, base_lev = cached_lgbm[0].copy(), cached_lgbm[1].copy()
                else:
                    base_scores, base_lev = self._backbone.predict(
                        X_raw, phi_base, pend_gram=pend_g, leaf_out=leaves_cache
                    )
                res_obj = self._residual_nl
                phi_res = self._build_residual_phi(
                    X_raw,
                    X_std,
                    for_nl=True,
                    precomputed_leaves=leaves_cache,
                    leaf_emb_cache=leaf_emb_cache,
                )
            else:
                if cached_lgbm is not None:
                    base_scores, base_lev = cached_lgbm[0].copy(), cached_lgbm[1].copy()
                else:
                    want_cache = leaf_out is not None or self._has_leaf_expert()
                    base_scores, base_lev = self._backbone.predict(
                        X_raw,
                        phi_base,
                        pend_gram=pend_g,
                        leaf_out=leaves_cache if want_cache else None,
                    )
                res_obj = self._residual
                phi_res = phi_base
        elif expert in ("lgbm", "lgbm+leaf") and self.config.use_offline_backbone:
            base_scores, base_lev = self._backbone.predict(
                X_raw,
                phi_base,
                pend_gram=pend_g,
                leaf_out=leaves_cache if self._leaf_proj is not None else None,
            )
            res_obj = self._residual
            phi_res = self._build_residual_phi(
                X_raw,
                X_std,
                for_nl=False,
                precomputed_leaves=leaves_cache if self._leaf_proj is not None else None,
                leaf_emb_cache=leaf_emb_cache,
            )
        else:
            base_scores, base_lev = self._backbone.predict_ridge_with_pending(phi_base, pend_g)
            res_obj = self._residual
            phi_res = self._build_residual_phi(X_raw, X_std, for_nl=False)

        if self.config.use_online_residual:
            pend_res = (
                pend_g_nl
                if (self._scaler is not None and res_obj.feature_dim != self._scaler.feature_dim)
                else pend_g
            )
            raw_res, unclamped_res, res_lev = res_obj.predict_with_pending(phi_res, pend_res)
            g_lag = res_obj.g_lag if self.config.use_delay_gate else 1.0
            shift_delta = g_lag * raw_res
            pred_full = base_scores + shift_delta
            raw_std = np.sqrt(np.maximum(base_lev + (g_lag**2) * res_lev, 1e-8))
        else:
            raw_res = np.zeros_like(base_scores)
            unclamped_res = np.zeros_like(base_scores)
            shift_delta = np.zeros_like(base_scores)
            pred_full = base_scores.copy()
            raw_std = np.sqrt(np.maximum(base_lev, 1e-8))
        pred_std = self._reward_scale() * raw_std
        return (
            base_scores,
            raw_res,
            unclamped_res,
            shift_delta,
            pred_full,
            pred_std,
            res_obj,
            base_lev,
        )

    def _compute_fast_auto_shadows(
        self,
        X_raw_chosen: np.ndarray,
        X_std_chosen: np.ndarray,
        phi_base_chosen: np.ndarray,
        actions_int: np.ndarray,
        active_exp: str,
        active_full_chosen: np.ndarray,
        active_base_chosen: np.ndarray,
        active_fast_chosen: np.ndarray,
        precomputed_leaves: dict[int, np.ndarray] | None = None,
        leaf_emb_cache: list[np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute chosen-arm-only shadow predictions & components for Fast Auto-CV & LagGate."""
        assert self._backbone is not None and self._residual is not None
        if not self._auto_mode or not self._backbone.has_any_lgbm():
            return {}
        res_ridge = self._residual_ridge if self._residual_ridge is not None else self._residual
        has_leaf = self._has_leaf_expert()
        leaves_cache: dict[int, np.ndarray] = precomputed_leaves if precomputed_leaves is not None else {}
        if not leaves_cache and has_leaf and active_exp != "lgbm+leaf":
            X_c = (
                X_raw_chosen
                if (X_raw_chosen.dtype == np.float64 and X_raw_chosen.flags.c_contiguous)
                else np.ascontiguousarray(X_raw_chosen, dtype=np.float64)
            )
            boosters = self._backbone.lgbm_boosters
            for a, b in enumerate(boosters):
                if b is not None:
                    lv_arr = np.asarray(
                        b.predict(X_c, pred_leaf=True, validate_features=False),
                        dtype=np.int64,
                    )
                    if lv_arr.ndim == 1:
                        lv_arr = lv_arr.reshape(X_c.shape[0], 1)
                    leaves_cache[a] = lv_arr

        out: dict[str, np.ndarray] = {}
        if active_exp == "ridge":
            out["pred_exp_ridge"] = active_full_chosen.copy()
            out["pred_base_ridge"] = active_base_chosen.copy()
            out["pred_fast_ridge"] = active_fast_chosen.copy()
            ridge_base_c = active_base_chosen
        else:
            ridge_base_c = self._backbone.predict_ridge_chosen(phi_base_chosen, actions_int)
            r_raw = (
                res_ridge.predict_chosen_mean(phi_base_chosen, actions_int)
                if self.config.use_online_residual
                else np.zeros_like(ridge_base_c)
            )
            g_r = res_ridge.g_lag if self.config.use_delay_gate else 1.0
            out["pred_base_ridge"] = ridge_base_c
            out["pred_fast_ridge"] = r_raw
            out["pred_exp_ridge"] = ridge_base_c + (g_r * r_raw if self.config.use_online_residual else 0.0)

        if active_exp == "lgbm":
            out["pred_exp_nl"] = active_full_chosen.copy()
            out["pred_base_nl"] = active_base_chosen.copy()
            out["pred_fast_nl"] = active_fast_chosen.copy()
            lgb_base_c = active_base_chosen
        else:
            lgb_base_c = (
                active_base_chosen.copy()
                if active_exp == "lgbm+leaf"
                else self._backbone.predict_chosen_lgbm(
                    X_raw_chosen, actions_int, ridge_base_c, precomputed_leaves=leaves_cache
                )
            )
            g_raw = (
                self._residual.predict_chosen_mean(phi_base_chosen, actions_int)
                if self.config.use_online_residual
                else np.zeros_like(lgb_base_c)
            )
            g_nl = self._residual.g_lag if self.config.use_delay_gate else 1.0
            out["pred_base_nl"] = lgb_base_c
            out["pred_fast_nl"] = g_raw
            out["pred_exp_nl"] = lgb_base_c + (g_nl * g_raw if self.config.use_online_residual else 0.0)

        if has_leaf:
            assert self._residual_nl is not None
            if active_exp == "lgbm+leaf":
                out["pred_exp_leaf"] = active_full_chosen.copy()
                out["pred_base_leaf"] = active_base_chosen.copy()
                out["pred_fast_leaf"] = active_fast_chosen.copy()
            else:
                phi_nl_c = self._build_residual_phi(
                    X_raw_chosen,
                    X_std_chosen,
                    for_nl=True,
                    precomputed_leaves=leaves_cache,
                    leaf_emb_cache=leaf_emb_cache,
                )
                lf_raw = (
                    self._residual_nl.predict_chosen_mean(phi_nl_c, actions_int)
                    if self.config.use_online_residual
                    else np.zeros_like(lgb_base_c)
                )
                g_lf = self._residual_nl.g_lag if self.config.use_delay_gate else 1.0
                out["pred_base_leaf"] = lgb_base_c.copy()
                out["pred_fast_leaf"] = lf_raw
                out["pred_exp_leaf"] = lgb_base_c + (g_lf * lf_raw if self.config.use_online_residual else 0.0)
        return out

    def _eval_bandit_scores(
        self,
        X_raw: np.ndarray,
        X_std: np.ndarray,
        phi_base: np.ndarray,
        leaf_out: dict[int, np.ndarray] | None = None,
        leaf_emb_cache: list[np.ndarray] | None = None,
    ) -> tuple[
        ProdExpertType,
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            DelayCalibratedLinearResidual,
            np.ndarray,
        ],
        dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    ]:
        assert self._backbone is not None
        shadow: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if not self._auto_mode:
            exp: ProdExpertType = (
                "lgbm"
                if (self.config.backbone_type == "lgbm" and self.config.use_offline_backbone)
                else "ridge"
            )
            return exp, self._score_expert(
                X_raw,
                X_std,
                phi_base,
                exp,
                leaf_out=leaf_out,
                leaf_emb_cache=leaf_emb_cache,
            ), shadow

        if not self._backbone.has_any_lgbm():
            self._active_expert = "ridge"
            return "ridge", self._score_expert(X_raw, X_std, phi_base, "ridge"), shadow

        has_leaf = self._has_leaf_expert()
        if self.config.use_fast_auto and not self.config.store_logged_shadows:
            chosen_exp = self._active_expert
            if chosen_exp == "lgbm+leaf" and not has_leaf:
                chosen_exp = "lgbm"
                self._active_expert = "lgbm"
            return (
                chosen_exp,
                self._score_expert(
                    X_raw,
                    X_std,
                    phi_base,
                    chosen_exp,
                    leaf_out=leaf_out,
                    leaf_emb_cache=leaf_emb_cache,
                ),
                shadow,
            )

        out_r = self._score_expert(X_raw, X_std, phi_base, "ridge")
        pend_g = self._active_pending_gram()
        cached_lgb = self._backbone.predict(
            X_raw,
            phi_base,
            pend_gram=pend_g,
            leaf_out=leaf_out if has_leaf else None,
        )
        out_g = self._score_expert(
            X_raw, X_std, phi_base, "lgbm", cached_lgbm=cached_lgb, leaf_out=leaf_out
        )
        out_lf = (
            self._score_expert(
                X_raw,
                X_std,
                phi_base,
                "lgbm+leaf",
                cached_lgbm=cached_lgb,
                leaf_out=leaf_out,
                leaf_emb_cache=leaf_emb_cache,
            )
            if has_leaf
            else None
        )
        # Tuple per expert: (pred_full, pred_base, raw_res) for zero-leakage paired CV & LagGate
        shadow["ridge"] = (out_r[4], out_r[0], out_r[1])
        shadow["lgbm"] = (out_g[4], out_g[0], out_g[1])
        if out_lf is not None:
            shadow["lgbm+leaf"] = (out_lf[4], out_lf[0], out_lf[1])

        if self._active_expert == "lgbm+leaf" and out_lf is not None:
            sel = out_lf
        elif self._active_expert in ("lgbm", "lgbm+leaf"):
            self._active_expert = "lgbm"
            sel = out_g
        else:
            self._active_expert = "ridge"
            sel = out_r
        return self._active_expert, sel, shadow

    def _update_auto_cv(
        self,
        err_ridge: np.ndarray,
        err_lgbm: np.ndarray,
        err_leaf: np.ndarray | None,
        scale: float,
        n_obs: int,
        rewards: np.ndarray | None = None,
    ) -> None:
        if not self._auto_mode or n_obs <= 0 or self._backbone is None:
            return
        use_dev = (
            self.config.auto_binary_cv_deviance
            and rewards is not None
            and self._is_sparse_binary_rewards()
        )
        if self._cv_using_deviance is not None and use_dev != self._cv_using_deviance:
            self._cv_init = False
            self._cv_leaf_init = False
            self._cv_rows = 0
            self._cv_mse_ridge = 0.0
            self._cv_mse_lgbm = 0.0
            self._cv_mse_leaf = 0.0
        self._cv_using_deviance = use_dev
        if use_dev and rewards is not None:
            y_arr = np.asarray(rewards, dtype=np.float64).reshape(-1)

            def _dev(err: np.ndarray) -> float:
                p = np.clip(y_arr - err, 1e-4, 1.0 - 1e-4)
                return float(-np.mean(y_arr * np.log(p) + (1.0 - y_arr) * np.log(1.0 - p)))

            mse_r = _dev(err_ridge)
            mse_g = _dev(err_lgbm)
        else:
            cap = max(4.0 * max(scale, 1e-4), 1e-4)
            mse_r = float(np.mean(np.clip(err_ridge, -cap, cap) ** 2))
            mse_g = float(np.mean(np.clip(err_lgbm, -cap, cap) ** 2))
        hl_cv = (
            max(self.config.cv_halflife_rows, 6.0 * float(n_obs))
            if self.config.use_fast_auto
            else max(self.config.cv_halflife_rows, 1.0)
        )
        rho = float(2.0 ** (-n_obs / max(hl_cv, 1.0)))
        if not self._cv_init:
            self._cv_mse_ridge = mse_r
            self._cv_mse_lgbm = mse_g
            self._cv_init = True
        else:
            self._cv_mse_ridge = rho * self._cv_mse_ridge + (1.0 - rho) * mse_r
            self._cv_mse_lgbm = rho * self._cv_mse_lgbm + (1.0 - rho) * mse_g
        if err_leaf is not None:
            if use_dev and rewards is not None:
                y_arr = np.asarray(rewards, dtype=np.float64).reshape(-1)
                p_lf = np.clip(y_arr - err_leaf, 1e-4, 1.0 - 1e-4)
                mse_lf = float(-np.mean(y_arr * np.log(p_lf) + (1.0 - y_arr) * np.log(1.0 - p_lf)))
            else:
                cap_lf = max(4.0 * max(scale, 1e-4), 1e-4)
                mse_lf = float(np.mean(np.clip(err_leaf, -cap_lf, cap_lf) ** 2))
            self._cv_mse_leaf = (
                mse_lf
                if not self._cv_leaf_init
                else (rho * self._cv_mse_leaf + (1.0 - rho) * mse_lf)
            )
            self._cv_leaf_init = True
        self._cv_rows += n_obs
        self._cv_batches_since_switch += 1

        if not self._backbone.has_any_lgbm():
            self._active_expert = "ridge"
            return
        if self._cv_rows < self.config.cv_min_rows:
            return

        cands: dict[ProdExpertType, float] = {
            "ridge": self._cv_mse_ridge,
            "lgbm": self._cv_mse_lgbm,
        }
        if err_leaf is not None and self._has_leaf_expert():
            cands["lgbm+leaf"] = self._cv_mse_leaf

        hyst = (
            min(float(self.config.cv_hysteresis), 0.002)
            if (use_dev and abs(float(self.config.cv_hysteresis) - 0.015) < 1e-12)
            else float(self.config.cv_hysteresis)
        )
        if self._active_expert not in cands:
            self._active_expert = min(cands, key=lambda k: cands[k])
            self._cv_batches_since_switch = 0
            self._auto_switch_count += 1
        else:
            best_k = min(cands, key=lambda k: cands[k])
            cur_mse = cands[self._active_expert]
            can_switch = (
                (not self.config.use_fast_auto)
                or self._auto_switch_count == 0
                or self._cv_batches_since_switch >= int(self.config.auto_min_dwell_batches)
            )
            if (
                can_switch
                and best_k != self._active_expert
                and cands[best_k] < cur_mse * (1.0 - hyst)
            ):
                self._active_expert = best_k
                self._cv_batches_since_switch = 0
                self._auto_switch_count += 1

    def _build_explanations(
        self,
        t_dec: int,
        actions: np.ndarray,
        X_raw: np.ndarray,
        X_std_chosen: np.ndarray,
        base_scores: np.ndarray,
        raw_res: np.ndarray,
        unclamped_res: np.ndarray,
        shift_delta: np.ndarray,
        pred_full: np.ndarray,
        res_obj: DelayCalibratedLinearResidual,
        g_lag: float,
        intervened_mask: np.ndarray,
        holdout_mask: np.ndarray,
        candidate_names: Sequence[str] | None = None,
        precomputed_leaves: dict[int, np.ndarray] | None = None,
        cf_intervened_mask: np.ndarray | None = None,
        precomputed_leaf_emb: np.ndarray | None = None,
    ) -> tuple[DecisionExplanation, ...]:
        """Build exact additive per-decision explanations (`sum(drivers) == recent_shift_delta`)."""
        n = X_std_chosen.shape[0]
        d_raw = X_std_chosen.shape[1]
        is_cand = candidate_names is not None or self._candidate_mode
        delta_w = res_obj.delta_weights
        has_leaf_dims = res_obj.feature_dim > d_raw and self._leaf_proj is not None and self._backbone is not None
        leaf_emb = (
            precomputed_leaf_emb
            if (has_leaf_dims and precomputed_leaf_emb is not None)
            else (
                self._leaf_proj.transform(
                    self._backbone.lgbm_boosters,
                    X_raw,
                    precomputed_leaves=precomputed_leaves,
                )
                if has_leaf_dims and self._leaf_proj is not None and self._backbone is not None
                else None
            )
        )
        cf_reason = (
            self.constraint_filter.reason
            if isinstance(self.constraint_filter, BusinessGuardrailFilter)
            else ("action_mask" if self.constraint_filter is not None else None)
        )
        out: list[DecisionExplanation] = []
        for i in range(n):
            a_i = int(actions[i])
            w_arm = delta_w[0 if is_cand else a_i]
            if self.config.use_online_residual and g_lag > 0.0:
                u_val = float(unclamped_res[i, a_i])
                c_val = float(raw_res[i, a_i])
                clip_ratio = (c_val / u_val) if abs(u_val) > 1e-12 else 1.0
                feat_contribs = g_lag * clip_ratio * X_std_chosen[i] * w_arm[:d_raw]
                name_fn = self._candidate_feature_name if is_cand else self._feature_name
                all_list = [(name_fn(j), float(feat_contribs[j])) for j in range(d_raw)]
                if leaf_emb is not None:
                    k_leaf = leaf_emb.shape[1]
                    leaf_c = float(g_lag * clip_ratio * np.dot(leaf_emb[i], w_arm[d_raw : d_raw + k_leaf]))
                    all_list.append(("tree_interaction_shift", leaf_c))
                bias_contrib = float(g_lag * clip_ratio * w_arm[-1])
                all_list.append(("baseline_shift", bias_contrib))
                top_drivers = tuple(sorted(all_list, key=lambda kv: abs(kv[1]), reverse=True)[:3])
                all_drivers = tuple(all_list)
            else:
                top_drivers = ()
                all_drivers = ()
            if intervened_mask[i]:
                if cf_intervened_mask is None or bool(cf_intervened_mask[i]):
                    g_reason = cf_reason if cf_reason is not None else "valid_mask_override"
                else:
                    g_reason = "valid_mask_override"
            else:
                g_reason = None
            out.append(
                DecisionExplanation(
                    t_decision=t_dec,
                    chosen_arm=a_i,
                    chosen_arm_name=self._arm_name(a_i, candidate_names=candidate_names),
                    base_score=float(base_scores[i, a_i]),
                    recent_shift_delta=float(shift_delta[i, a_i]),
                    predicted_value=float(pred_full[i, a_i]),
                    delay_confidence=float(g_lag),
                    top_shift_drivers=top_drivers,
                    all_shift_drivers=all_drivers,
                    guardrail_applied=bool(intervened_mask[i]),
                    guardrail_reason=g_reason,
                    is_holdout=bool(holdout_mask[i]),
                )
            )
        return tuple(out)

    def _select_from_pairs(
        self,
        X_pairs: np.ndarray,
        eff_mask: np.ndarray,
        t_decision: int | None = None,
        explain: bool = False,
        entity_ids: Sequence[str] | None = None,
        baseline_actions: np.ndarray | None = None,
        candidate_names: Sequence[str] | None = None,
        cf_mask: np.ndarray | None = None,
    ) -> ProdDecisionBatch:
        """Permutation-equivariant shared candidate scorer over `(N, K, d_pair)` arrays."""
        t0 = time.perf_counter()
        n, k, d_pair_raw = X_pairs.shape
        rel_mode = self.config.candidate_relative_mode
        d_c = int(self.config.candidate_feature_dim)
        if rel_mode in ("mean", "max") and d_c > 0:
            if n > 0:
                Z_part = X_pairs[:, :, :d_c]
                X_sh_part = X_pairs[:, :, d_c:]
                vm3 = eff_mask[:, :, None]
                if rel_mode == "mean":
                    cnt = np.maximum(np.sum(eff_mask, axis=1, keepdims=True), 1).astype(np.float64)
                    z_ref = np.sum(np.where(vm3, Z_part, 0.0), axis=1, keepdims=True) / cnt[:, :, None]
                else:
                    has_any = np.any(vm3, axis=1, keepdims=True)
                    z_ref = np.where(
                        has_any,
                        np.max(np.where(vm3, Z_part, -np.inf), axis=1, keepdims=True),
                        0.0,
                    )
                Z_rel = np.where(vm3, Z_part - z_ref, 0.0)
                X_pairs = np.concatenate([Z_part, Z_rel, X_sh_part], axis=2)
            else:
                X_pairs = np.empty((0, k, d_pair_raw + d_c), dtype=np.float64)
        d_pair = X_pairs.shape[2]
        self._ensure_initialized(d_pair)
        assert self._scaler is not None and self._backbone is not None and self._residual is not None

        t_dec = self._decision_count if t_decision is None else int(t_decision)
        self._decision_count += 1
        pend_id = self._decision_count
        active_res = self._active_residual() or self._residual
        g_lag_now = float(
            active_res.g_lag if (self.config.use_online_residual and self.config.use_delay_gate) else (1.0 if self.config.use_online_residual else 0.0)
        )

        if n == 0:
            empty_2d = np.empty((0, k), dtype=np.float64)
            empty_1d = np.empty(0, dtype=np.float64)
            empty_a = np.empty(0, dtype=np.int64)
            snap = DecisionSnapshot(
                t_decision=t_dec,
                X=np.empty((0, d_pair), dtype=np.float64),
                actions=empty_a,
                pred_base=empty_1d,
                pred_fast=empty_1d,
                pred_full=empty_1d,
                pred_std=empty_1d,
                beta_used=float(self.config.ucb_beta),
                cov_shift_t=0.0,
                propensities=empty_1d,
                hot_ms=0.0,
                metadata={
                    "backbone_gen": self._backbone_gen,
                    "candidate_mode": True,
                    "expert_used": self._active_expert,
                },
            )
            return ProdDecisionBatch(
                t_decision=t_dec,
                actions=empty_a,
                propensities=empty_1d,
                pred_base=empty_2d,
                pred_shift_delta=empty_2d,
                pred_full=empty_2d,
                pred_std=empty_2d,
                delay_confidence=g_lag_now,
                guardrail_interventions=0,
                hot_ms=0.0,
                snapshot=snap,
                explanations=(),
                is_holdout=np.zeros(0, dtype=np.bool_),
                pred_fast_raw=empty_2d,
            )

        # Update feature statistics symmetrically ONLY over valid candidate pairs -> exact equivariance!
        valid_flat = X_pairs[eff_mask]
        if valid_flat.shape[0] > 0:
            self._scaler.transform(valid_flat, update_stats=True)
        X_flat = X_pairs.reshape(n * k, d_pair)
        X_std_flat = self._scaler.transform(X_flat, update_stats=False)
        phi_flat = np.hstack([X_std_flat, np.ones((n * k, 1), dtype=np.float64)])

        leaves_cache: dict[int, np.ndarray] = {}
        exp_used, (b_s, r_res, u_res, s_delta, p_full, p_std, res_obj, _), shadow = (
            self._eval_bandit_scores(X_flat, X_std_flat, phi_flat, leaf_out=leaves_cache)
        )
        base_scores = b_s.reshape(n, k)
        raw_res = r_res.reshape(n, k)
        unclamped_res = u_res.reshape(n, k)
        shift_delta = s_delta.reshape(n, k)
        pred_full = p_full.reshape(n, k)
        pred_std = p_std.reshape(n, k)
        g_lag = float(
            res_obj.g_lag
            if (self.config.use_online_residual and self.config.use_delay_gate)
            else (1.0 if self.config.use_online_residual else 0.0)
        )

        pure_ucb = pred_full + float(self.config.ucb_beta) * pred_std
        unconstrained = np.argmax(pure_ucb, axis=1).astype(np.int64)
        actions = np.argmax(np.where(eff_mask, pure_ucb, -np.inf), axis=1).astype(np.int64)

        holdout_mask = (
            self._compute_holdout_mask(n, t_dec, entity_ids)
            if baseline_actions is not None
            else np.zeros(n, dtype=np.bool_)
        )
        desired = unconstrained.copy()
        if baseline_actions is not None and np.any(holdout_mask):
            base_a = np.asarray(baseline_actions, dtype=np.int64).reshape(n)
            for i in np.flatnonzero(holdout_mask):
                ba = int(base_a[i])
                if 0 <= ba < k:
                    desired[i] = ba
                if 0 <= ba < k and eff_mask[i, ba]:
                    actions[i] = ba
                else:
                    actions[i] = int(np.flatnonzero(eff_mask[i])[0])

        intervened_mask = ~eff_mask[np.arange(n), desired]
        interventions = int(np.sum(intervened_mask))
        self.total_guardrail_interventions += interventions
        self._arm_pulls[0] += n

        idx = np.arange(n)
        chosen_pairs = X_pairs[idx, actions].copy()
        chosen_std = X_std_flat.reshape(n, k, d_pair)[idx, actions]
        phi_chosen = np.hstack([chosen_std, np.ones((n, 1), dtype=np.float64)])
        a_zero = np.zeros(n, dtype=np.int64)
        chosen_leaves = (
            {arm_k: arr[idx * k + actions] for arm_k, arr in leaves_cache.items()}
            if leaves_cache
            else None
        )
        self._push_pending_gram(
            pend_id,
            phi_chosen,
            a_zero,
            X_raw=chosen_pairs,
            X_std=chosen_std,
            precomputed_leaves=chosen_leaves,
        )
        props = np.ones(n, dtype=np.float64)
        has_lgb_shad = self._auto_mode and self._backbone.has_any_lgbm()
        meta: dict[str, Any] = {
            "backbone_gen": self._backbone_gen,
            "_leaf_gen": self._leaf_gen,
            "_update_seq": self._warm_steps,
            "is_holdout": holdout_mask.copy(),
            "has_baseline": baseline_actions is not None,
            "candidate_mode": True,
            "expert_used": exp_used,
            "pend_id": pend_id,
            "has_lgbm_shadow": has_lgb_shad,
        }
        if has_lgb_shad:
            if self.config.use_fast_auto and not self.config.store_logged_shadows:
                meta.update(
                    self._compute_fast_auto_shadows(
                        chosen_pairs,
                        chosen_std,
                        phi_chosen,
                        a_zero,
                        exp_used,
                        pred_full[idx, actions],
                        base_scores[idx, actions],
                        raw_res[idx, actions],
                        precomputed_leaves=chosen_leaves,
                    )
                )
            else:
                rf_mat, rb_mat, rr_mat = shadow["ridge"]
                nf_mat, nb_mat, nr_mat = shadow["lgbm"]
                rf_2d = rf_mat.reshape(n, k)
                rb_2d = rb_mat.reshape(n, k)
                rr_2d = rr_mat.reshape(n, k)
                nf_2d = nf_mat.reshape(n, k)
                nb_2d = nb_mat.reshape(n, k)
                nr_2d = nr_mat.reshape(n, k)
                meta["pred_exp_ridge"] = rf_2d[idx, actions].copy()
                meta["pred_base_ridge"] = rb_2d[idx, actions].copy()
                meta["pred_fast_ridge"] = rr_2d[idx, actions].copy()
                meta["pred_exp_nl"] = nf_2d[idx, actions].copy()
                meta["pred_base_nl"] = nb_2d[idx, actions].copy()
                meta["pred_fast_nl"] = nr_2d[idx, actions].copy()
                meta["pred_exp_ridge_mat"] = rf_2d.copy()
                meta["pred_base_ridge_mat"] = rb_2d.copy()
                meta["pred_fast_ridge_mat"] = rr_2d.copy()
                meta["pred_exp_nl_mat"] = nf_2d.copy()
                meta["pred_base_nl_mat"] = nb_2d.copy()
                meta["pred_fast_nl_mat"] = nr_2d.copy()
                if "lgbm+leaf" in shadow:
                    lf_f, lf_b, lf_r = shadow["lgbm+leaf"]
                    lff_2d = lf_f.reshape(n, k)
                    lfb_2d = lf_b.reshape(n, k)
                    lfr_2d = lf_r.reshape(n, k)
                    meta["pred_exp_leaf"] = lff_2d[idx, actions].copy()
                    meta["pred_base_leaf"] = lfb_2d[idx, actions].copy()
                    meta["pred_fast_leaf"] = lfr_2d[idx, actions].copy()
                    meta["pred_exp_leaf_mat"] = lff_2d.copy()
                    meta["pred_base_leaf_mat"] = lfb_2d.copy()
                    meta["pred_fast_leaf_mat"] = lfr_2d.copy()
        hot_ms = (time.perf_counter() - t0) * 1000.0

        snap = DecisionSnapshot(
            t_decision=t_dec,
            X=chosen_pairs,
            actions=actions.copy(),
            pred_base=base_scores[idx, actions].copy(),
            pred_fast=raw_res[idx, actions].copy(),
            pred_full=pred_full[idx, actions].copy(),
            pred_std=pred_std[idx, actions].copy(),
            beta_used=float(self.config.ucb_beta),
            cov_shift_t=0.0,
            propensities=props,
            hot_ms=hot_ms,
            metadata=meta,
        )

        explanations = (
            self._build_explanations(
                t_dec=t_dec,
                actions=actions,
                X_raw=chosen_pairs,
                X_std_chosen=chosen_std,
                base_scores=base_scores,
                raw_res=raw_res,
                unclamped_res=unclamped_res,
                shift_delta=shift_delta,
                pred_full=pred_full,
                res_obj=res_obj,
                g_lag=g_lag,
                intervened_mask=intervened_mask,
                holdout_mask=holdout_mask,
                candidate_names=candidate_names,
                precomputed_leaves=chosen_leaves,
                cf_intervened_mask=(
                    ~cf_mask[idx, desired]
                    if cf_mask is not None
                    else np.zeros(n, dtype=np.bool_)
                ),
            )
            if explain
            else ()
        )

        return ProdDecisionBatch(
            t_decision=t_dec,
            actions=actions,
            propensities=props,
            pred_base=base_scores,
            pred_shift_delta=shift_delta,
            pred_full=pred_full,
            pred_std=pred_std,
            delay_confidence=float(g_lag),
            guardrail_interventions=interventions,
            hot_ms=hot_ms,
            snapshot=snap,
            explanations=explanations,
            is_holdout=holdout_mask,
            pred_fast_raw=raw_res,
        )

    def select_candidate_actions(
        self,
        X_shared: np.ndarray | None,
        Z_candidates: np.ndarray,
        t_decision: int | None = None,
        explain: bool = False,
        valid_mask: np.ndarray | None = None,
        entity_ids: Sequence[str] | None = None,
        baseline_actions: np.ndarray | None = None,
        candidate_names: Sequence[str] | None = None,
        _resolved_mask: np.ndarray | None = None,
        _resolved_cf_mask: np.ndarray | None = None,
    ) -> ProdDecisionBatch:
        """Select optimal candidate from `(N, K, d_cand)` items & optional `(N, d_shared)` context."""
        if not self._candidate_mode:
            raise ValueError(
                "`candidate_feature_dim` must be > 0 to call `select_candidate_actions`."
            )
        Z_arr = np.asarray(Z_candidates, dtype=np.float64)
        if Z_arr.ndim != 3:
            raise ValueError(f"Expected 3D Z_candidates (N, K, d_cand), got shape {Z_arr.shape}")
        n, k, d_c = Z_arr.shape
        if d_c != int(self.config.candidate_feature_dim):
            raise ValueError(
                f"Expected Z_candidates d_cand={self.config.candidate_feature_dim}, got {d_c}"
            )
        exp_ds = int(self.config.candidate_shared_dim)
        if X_shared is None:
            if exp_ds > 0 and n > 0:
                raise ValueError(
                    f"`X_shared` is None but config specifies candidate_shared_dim={exp_ds}"
                )
            X_sh = np.empty((n, max(exp_ds, 0)), dtype=np.float64)
        else:
            X_sh = np.asarray(X_shared, dtype=np.float64)
            if X_sh.ndim == 1:
                X_sh = X_sh.reshape(1, -1)
            if X_sh.ndim != 2:
                raise ValueError(f"Expected 2D X_shared, got shape {X_sh.shape}")
            if X_sh.shape[0] != n:
                raise ValueError(f"Row mismatch between X_shared ({X_sh.shape[0]}) and Z ({n})")
            if exp_ds > 0 and X_sh.shape[1] != exp_ds:
                raise ValueError(
                    f"Expected X_shared dim={exp_ds} (candidate_shared_dim), got {X_sh.shape[1]}"
                )
        d_s = X_sh.shape[1]
        X_pairs = (
            np.concatenate([Z_arr, np.broadcast_to(X_sh[:, None, :], (n, k, d_s))], axis=2)
            if d_s > 0
            else Z_arr.copy()
        )
        if _resolved_mask is not None:
            eff_mask = _resolved_mask
            cf_mask = _resolved_cf_mask
        else:
            if self.constraint_filter is not None:
                flat_x = (
                    np.hstack([Z_arr.reshape(n, k * d_c), X_sh])
                    if d_s > 0
                    else Z_arr.reshape(n, k * d_c)
                )
                cf_mask = np.asarray(self.constraint_filter.get_mask(flat_x, k), dtype=np.bool_)
                base = cf_mask.copy()
            else:
                cf_mask = None
                base = np.ones((n, k), dtype=np.bool_)
            if valid_mask is not None:
                base &= np.asarray(valid_mask, dtype=np.bool_)
            eff_mask = ActionMask(base).valid_mask

        return self._select_from_pairs(
            X_pairs,
            eff_mask,
            t_decision=t_decision,
            explain=explain,
            entity_ids=entity_ids,
            baseline_actions=baseline_actions,
            candidate_names=candidate_names,
            cf_mask=cf_mask,
        )

    def select_actions(
        self,
        X: np.ndarray,
        t_decision: int | None = None,
        explain: bool = False,
        valid_mask: np.ndarray | None = None,
        entity_ids: Sequence[str] | None = None,
        baseline_actions: np.ndarray | None = None,
    ) -> ProdDecisionBatch:
        """Hot Path: deterministic masked hierarchical UCB with exact additive explanations
        and optional deterministic entity-hashed ghost holdout for live incrementality proof."""
        t0 = time.perf_counter()
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D context array X, got shape {X_arr.shape}")

        if self._candidate_mode:
            n, d_tot = X_arr.shape
            d_c = int(self.config.candidate_feature_dim)
            d_s = (
                int(self.config.candidate_shared_dim)
                if self.config.candidate_shared_dim > 0
                else d_tot - self.num_arms * d_c
            )
            if d_s < 0 or self.num_arms * d_c + d_s != d_tot:
                raise ValueError(
                    f"Flat X dim {d_tot} incompatible with num_arms={self.num_arms}, "
                    f"candidate_feature_dim={d_c}, candidate_shared_dim={d_s}"
                )
            eff_mask, cf_mask = self._resolve_mask_and_cf(X_arr, valid_mask_override=valid_mask)
            Z_arr = X_arr[:, : self.num_arms * d_c].reshape(n, self.num_arms, d_c)
            X_sh = X_arr[:, self.num_arms * d_c :]
            return self.select_candidate_actions(
                X_sh,
                Z_arr,
                t_decision=t_decision,
                explain=explain,
                entity_ids=entity_ids,
                baseline_actions=baseline_actions,
                _resolved_mask=eff_mask,
                _resolved_cf_mask=cf_mask,
            )

        n, d = X_arr.shape
        self._ensure_initialized(d)
        assert self._scaler is not None and self._backbone is not None and self._residual is not None

        t_dec = self._decision_count if t_decision is None else int(t_decision)
        self._decision_count += 1
        pend_id = self._decision_count
        active_res = self._active_residual() or self._residual
        g_lag_now = float(
            active_res.g_lag
            if (self.config.use_online_residual and self.config.use_delay_gate)
            else (1.0 if self.config.use_online_residual else 0.0)
        )

        if n == 0:
            empty_2d = np.empty((0, self.num_arms), dtype=np.float64)
            empty_1d = np.empty(0, dtype=np.float64)
            empty_a = np.empty(0, dtype=np.int64)
            snap = DecisionSnapshot(
                t_decision=t_dec,
                X=X_arr.copy(),
                actions=empty_a,
                pred_base=empty_1d,
                pred_fast=empty_1d,
                pred_full=empty_1d,
                pred_std=empty_1d,
                beta_used=float(self.config.ucb_beta),
                cov_shift_t=0.0,
                propensities=empty_1d,
                hot_ms=0.0,
                metadata={
                    "backbone_gen": self._backbone_gen,
                    "candidate_mode": False,
                    "expert_used": self._active_expert,
                },
            )
            return ProdDecisionBatch(
                t_decision=t_dec,
                actions=empty_a,
                propensities=empty_1d,
                pred_base=empty_2d,
                pred_shift_delta=empty_2d,
                pred_full=empty_2d,
                pred_std=empty_2d,
                delay_confidence=g_lag_now,
                guardrail_interventions=0,
                hot_ms=0.0,
                snapshot=snap,
                explanations=(),
                is_holdout=np.zeros(0, dtype=np.bool_),
                pred_fast_raw=empty_2d,
            )

        X_std = self._scaler.transform(X_arr, update_stats=True)
        phi = np.hstack([X_std, np.ones((n, 1), dtype=np.float64)])
        eff_mask, cf_mask = self._resolve_mask_and_cf(X_arr, valid_mask_override=valid_mask)

        leaves_cache: dict[int, np.ndarray] = {}
        leaf_emb_cache: list[np.ndarray] = []
        exp_used, (base_scores, raw_res, unclamped_res, shift_delta, pred_full, pred_std, res_obj, base_lev), shadow = (
            self._eval_bandit_scores(
                X_arr,
                X_std,
                phi,
                leaf_out=leaves_cache,
                leaf_emb_cache=leaf_emb_cache,
            )
        )
        g_lag = float(
            res_obj.g_lag
            if (self.config.use_online_residual and self.config.use_delay_gate)
            else (1.0 if self.config.use_online_residual else 0.0)
        )

        pure_ucb = pred_full + float(self.config.ucb_beta) * pred_std
        if self.config.use_oos_lev_ucb and (self._r_count > 0 or self._any_residual_sigma2_init()):
            sqrt_blev = np.sqrt(np.maximum(base_lev, 1e-8))
            min_valid_blev = np.min(np.where(eff_mask, sqrt_blev, np.inf), axis=1, keepdims=True)
            idle_rows = np.maximum(self._total_decision_rows - self._last_pull_row, 0.0)
            starved_mask = (
                eff_mask
                & (sqrt_blev > float(self.config.oos_ratio_min) * min_valid_blev)
                & (idle_rows[None, :] >= float(self.config.oos_idle_min_rows))
            )
            oos_excess = np.maximum(sqrt_blev - float(self.config.oos_tau), 0.0)
            pure_ucb = pure_ucb + np.where(
                starved_mask,
                float(self.config.oos_beta) * self._reward_scale() * oos_excess,
                0.0,
            )
        unconstrained = np.argmax(pure_ucb, axis=1).astype(np.int64)
        masked_pure = np.where(eff_mask, pure_ucb, -np.inf)
        actions = np.argmax(masked_pure, axis=1).astype(np.int64)

        skip_rr = (
            self.config.prior is not None
            and self.config.prior_strength > 0.0
            and self.config.prior_skip_round_robin
        )
        if not skip_rr:
            unpulled_arms = np.flatnonzero(self._arm_pulls < 5)
            if unpulled_arms.size > 0:
                rr_cursor = int(self._decision_count - 1)
                for i in range(n):
                    valid_unpulled = [int(a) for a in unpulled_arms if eff_mask[i, int(a)]]
                    if valid_unpulled:
                        actions[i] = valid_unpulled[(i + rr_cursor) % len(valid_unpulled)]

        # Optional deterministic ghost-holdout routing (only active when baseline_actions supplied!)
        holdout_mask = (
            self._compute_holdout_mask(n, t_dec, entity_ids)
            if baseline_actions is not None
            else np.zeros(n, dtype=np.bool_)
        )
        desired = unconstrained.copy()
        if baseline_actions is not None and np.any(holdout_mask):
            base_a = np.asarray(baseline_actions, dtype=np.int64).reshape(n)
            for i in np.flatnonzero(holdout_mask):
                ba = int(base_a[i])
                if 0 <= ba < self.num_arms:
                    desired[i] = ba
                if 0 <= ba < self.num_arms and eff_mask[i, ba]:
                    actions[i] = ba
                else:
                    actions[i] = int(np.flatnonzero(eff_mask[i])[0])

        intervened_mask = ~eff_mask[np.arange(n), desired]
        interventions = int(np.sum(intervened_mask))
        self.total_guardrail_interventions += interventions
        prev_last_pull_row = self._last_pull_row.copy()
        for a_val in range(self.num_arms):
            cnt_a = int(np.sum(actions == a_val))
            self._arm_pulls[a_val] += cnt_a
            if cnt_a > 0:
                self._last_pull_row[a_val] = self._total_decision_rows + float(n)
        self._total_decision_rows += float(n)
        self._push_pending_gram(
            pend_id,
            phi,
            actions,
            X_raw=X_arr,
            X_std=X_std,
            precomputed_leaves=leaves_cache,
            leaf_emb_cache=leaf_emb_cache,
        )

        idx = np.arange(n)
        props = np.ones(n, dtype=np.float64)
        has_lgb_shad = self._auto_mode and self._backbone.has_any_lgbm()
        meta: dict[str, Any] = {
            "backbone_gen": self._backbone_gen,
            "_leaf_gen": self._leaf_gen,
            "_update_seq": self._warm_steps,
            "_decision_row_end": float(self._total_decision_rows),
            "_pre_last_pull_row": prev_last_pull_row,
            "is_holdout": holdout_mask.copy(),
            "has_baseline": baseline_actions is not None,
            "candidate_mode": False,
            "expert_used": exp_used,
            "pend_id": pend_id,
            "has_lgbm_shadow": has_lgb_shad,
        }
        if has_lgb_shad:
            if self.config.use_fast_auto and not self.config.store_logged_shadows:
                meta.update(
                    self._compute_fast_auto_shadows(
                        X_arr,
                        X_std,
                        phi,
                        actions,
                        exp_used,
                        pred_full[idx, actions],
                        base_scores[idx, actions],
                        raw_res[idx, actions],
                        precomputed_leaves=leaves_cache,
                        leaf_emb_cache=leaf_emb_cache,
                    )
                )
            else:
                rf_mat, rb_mat, rr_mat = shadow["ridge"]
                nf_mat, nb_mat, nr_mat = shadow["lgbm"]
                meta["pred_exp_ridge"] = rf_mat[idx, actions].copy()
                meta["pred_base_ridge"] = rb_mat[idx, actions].copy()
                meta["pred_fast_ridge"] = rr_mat[idx, actions].copy()
                meta["pred_exp_nl"] = nf_mat[idx, actions].copy()
                meta["pred_base_nl"] = nb_mat[idx, actions].copy()
                meta["pred_fast_nl"] = nr_mat[idx, actions].copy()
                meta["pred_exp_ridge_mat"] = rf_mat.copy()
                meta["pred_base_ridge_mat"] = rb_mat.copy()
                meta["pred_fast_ridge_mat"] = rr_mat.copy()
                meta["pred_exp_nl_mat"] = nf_mat.copy()
                meta["pred_base_nl_mat"] = nb_mat.copy()
                meta["pred_fast_nl_mat"] = nr_mat.copy()
                if "lgbm+leaf" in shadow:
                    lf_f, lf_b, lf_r = shadow["lgbm+leaf"]
                    meta["pred_exp_leaf"] = lf_f[idx, actions].copy()
                    meta["pred_base_leaf"] = lf_b[idx, actions].copy()
                    meta["pred_fast_leaf"] = lf_r[idx, actions].copy()
                    meta["pred_exp_leaf_mat"] = lf_f.copy()
                    meta["pred_base_leaf_mat"] = lf_b.copy()
                    meta["pred_fast_leaf_mat"] = lf_r.copy()

        hot_ms = (time.perf_counter() - t0) * 1000.0
        snap = DecisionSnapshot(
            t_decision=t_dec,
            X=X_arr.copy(),
            actions=actions.copy(),
            pred_base=base_scores[idx, actions].copy(),
            pred_fast=raw_res[idx, actions].copy(),
            pred_full=pred_full[idx, actions].copy(),
            pred_std=pred_std[idx, actions].copy(),
            beta_used=float(self.config.ucb_beta),
            cov_shift_t=0.0,
            propensities=props,
            hot_ms=hot_ms,
            metadata=meta,
        )

        explanations = (
            self._build_explanations(
                t_dec=t_dec,
                actions=actions,
                X_raw=X_arr,
                X_std_chosen=X_std,
                base_scores=base_scores,
                raw_res=raw_res,
                unclamped_res=unclamped_res,
                shift_delta=shift_delta,
                pred_full=pred_full,
                res_obj=res_obj,
                g_lag=g_lag,
                intervened_mask=intervened_mask,
                holdout_mask=holdout_mask,
                precomputed_leaves=leaves_cache if leaves_cache else None,
                precomputed_leaf_emb=leaf_emb_cache[0] if leaf_emb_cache else None,
                cf_intervened_mask=(
                    ~cf_mask[idx, desired]
                    if cf_mask is not None
                    else np.zeros(n, dtype=np.bool_)
                ),
            )
            if explain
            else ()
        )

        return ProdDecisionBatch(
            t_decision=t_dec,
            actions=actions,
            propensities=props,
            pred_base=base_scores,
            pred_shift_delta=shift_delta,
            pred_full=pred_full,
            pred_std=pred_std,
            delay_confidence=float(g_lag),
            guardrail_interventions=interventions,
            hot_ms=hot_ms,
            snapshot=snap,
            explanations=explanations,
            is_holdout=holdout_mask,
            pred_fast_raw=raw_res,
        )

    def queue_feedback(self, batch: ProdDecisionBatch, rewards: np.ndarray) -> None:
        """Enqueue a matured `(batch, rewards)` pair keyed by `t_decision` without immediate ingest."""
        r_arr = np.asarray(rewards, dtype=np.float64).reshape(batch.snapshot.X.shape[0])
        self.delay_queue.push(batch.t_decision, batch.snapshot, r_arr)

    def ingest_ready(self, max_t: int | None = None) -> int:
        """Drain queued packets (optionally `<= max_t`) in strict ascending `t_decision` order."""
        ready = self.delay_queue.pop_ready(max_t=max_t)
        for _, snap, rew in ready:
            self._ingest_snapshot(snap, rew)
        return len(ready)

    def observe_feedback_batch(
        self, items: Sequence[tuple[ProdDecisionBatch, np.ndarray]]
    ) -> int:
        """Queue multiple simultaneously maturing batches and ingest them strictly in ascending
        `t_decision` order via `NonDeadlockingDelayQueue` (zero deadlock on missing IDs).
        """
        for batch, rew in items:
            self.queue_feedback(batch, rew)
        return self.ingest_ready(max_t=None)

    def observe_feedback(self, batch: ProdDecisionBatch, rewards: np.ndarray) -> int:
        """Convenience single-packet maturation wrapper."""
        self.queue_feedback(batch, rewards)
        return self.ingest_ready(max_t=None)

    def queue_logged_feedback(
        self,
        batch: ProdDecisionBatch,
        logged_actions: np.ndarray,
        rewards: np.ndarray,
    ) -> None:
        """Queue offline logged-bandit `(actions, rewards)` aligned with logged arms for delayed OPE."""
        snap = batch.snapshot
        if snap.metadata.get("candidate_mode", False):
            raise ValueError("`observe_logged_feedback` is only supported in fixed-arm mode.")
        n = snap.X.shape[0]
        a_log = np.asarray(logged_actions, dtype=np.int64).reshape(-1)
        r_arr = np.asarray(rewards, dtype=np.float64).reshape(-1)
        if a_log.shape[0] != n or r_arr.shape[0] != n:
            raise ValueError(
                f"Logged batch mismatch: rows={n}, actions={a_log.shape[0]}, rewards={r_arr.shape[0]}"
            )
        if n > 0 and (int(np.min(a_log)) < 0 or int(np.max(a_log)) >= self.num_arms):
            raise ValueError(f"logged_actions out of valid range [0, {self.num_arms})")

        idx = np.arange(n)
        meta = dict(snap.metadata)
        is_cand = bool(meta.get("candidate_mode", False))
        fast_raw_logged = (
            batch.pred_fast_raw[idx, a_log].copy()
            if batch.pred_fast_raw is not None
            else snap.pred_fast.copy()
        )
        base_logged = batch.pred_base[idx, a_log].copy()
        full_logged = batch.pred_full[idx, a_log].copy()
        if not is_cand and not meta.get("_ope_realigned", False):
            meta["_ope_realigned"] = True
            self._realign_logged_actions_state(snap, a_log, meta, n)

        if meta.get("has_lgbm_shadow", False):
            same_arm = a_log == snap.actions
            if "pred_exp_ridge_mat" in meta:
                for key in (
                    "pred_exp_ridge",
                    "pred_base_ridge",
                    "pred_fast_ridge",
                    "pred_exp_nl",
                    "pred_base_nl",
                    "pred_fast_nl",
                    "pred_exp_leaf",
                    "pred_base_leaf",
                    "pred_fast_leaf",
                ):
                    mat = meta.pop(f"{key}_mat", None)
                    snap.metadata.pop(f"{key}_mat", None)
                    if isinstance(mat, np.ndarray):
                        meta[key] = mat[idx, a_log].copy()
                meta["shadow_valid_mask"] = np.ones(n, dtype=np.bool_)
            elif (
                (not is_cand)
                and n > 0
                and self._warm_steps == meta.get("_update_seq")
                and int(meta.get("backbone_gen", -1)) == self._backbone_gen
                and self._scaler is not None
                and self._backbone is not None
                and self._backbone.has_any_lgbm()
            ):
                X_std = self._scaler.transform(snap.X, update_stats=False)
                phi = np.hstack([X_std, np.ones((n, 1), dtype=np.float64)])
                meta.update(
                    self._compute_fast_auto_shadows(
                        snap.X,
                        X_std,
                        phi,
                        a_log,
                        str(meta.get("expert_used", self._active_expert)),
                        full_logged,
                        base_logged,
                        fast_raw_logged,
                    )
                )
                meta["shadow_valid_mask"] = np.ones(n, dtype=np.bool_)
            else:
                meta["shadow_valid_mask"] = same_arm.copy()

        snap_log = DecisionSnapshot(
            t_decision=batch.t_decision,
            X=snap.X,
            actions=a_log.copy(),
            pred_base=base_logged,
            pred_fast=fast_raw_logged,
            pred_full=full_logged,
            pred_std=batch.pred_std[idx, a_log].copy(),
            beta_used=snap.beta_used,
            cov_shift_t=snap.cov_shift_t,
            propensities=snap.propensities,
            hot_ms=snap.hot_ms,
            metadata=meta,
        )
        self.delay_queue.push(batch.t_decision, snap_log, r_arr)

    def observe_logged_feedback(
        self,
        batch: ProdDecisionBatch,
        logged_actions: np.ndarray,
        rewards: np.ndarray,
    ) -> int:
        """Observe offline logged-bandit feedback aligned with logged arms."""
        self.queue_logged_feedback(batch, logged_actions, rewards)
        return self.ingest_ready(max_t=None)

    def flush_pending(self) -> int:
        """Flush any remaining queued feedback in ascending `t_decision` order."""
        ready = self.delay_queue.flush()
        for _, snap, rew in ready:
            self._ingest_snapshot(snap, rew)
        return len(ready)

    def _ingest_snapshot(self, snap: DecisionSnapshot, rewards: np.ndarray) -> None:
        assert self._scaler is not None and self._backbone is not None and self._residual is not None
        self._pop_pending_gram(snap.metadata.get("pend_id"))
        for mkey in list(snap.metadata.keys()):
            if mkey.endswith("_mat"):
                snap.metadata.pop(mkey, None)
        X = snap.X
        is_cand = bool(snap.metadata.get("candidate_mode", False))
        a = np.zeros(X.shape[0], dtype=np.int64) if is_cand else snap.actions
        n = X.shape[0]
        if n == 0:
            return
        self._warm_steps += 1
        idx = np.arange(n)
        self._update_reward_stats(rewards)

        # Record live treatment vs ghost-holdout realized rewards when holdout proof is enabled
        if self.config.holdout_frac > 0.0 and bool(snap.metadata.get("has_baseline", False)):
            h_mask = snap.metadata.get("is_holdout")
            if isinstance(h_mask, np.ndarray) and h_mask.shape[0] == n:
                if np.any(h_mask):
                    self._inc_holdout_rewards.extend(rewards[h_mask].tolist())
                if np.any(~h_mask):
                    self._inc_treat_rewards.extend(rewards[~h_mask].tolist())

        X_std = self._scaler.transform(X, update_stats=False)
        phi = np.hstack([X_std, np.ones((n, 1), dtype=np.float64)])

        has_shadow = self._auto_mode and bool(snap.metadata.get("has_lgbm_shadow", False))
        sh_mask_raw = snap.metadata.get("shadow_valid_mask")
        if sh_mask_raw is not None:
            sh_mask = np.asarray(sh_mask_raw, dtype=np.bool_)
            has_sh_rows = bool(sh_mask.shape[0] == n and np.any(sh_mask))
        else:
            sh_mask = None
            has_sh_rows = True
        # 0. Paired 3-way prequential CV update (`ridge` vs `lgbm` vs `lgbm+leaf`)
        if (
            has_shadow
            and has_sh_rows
            and "pred_exp_ridge" in snap.metadata
            and "pred_exp_nl" in snap.metadata
        ):
            r_cv = rewards[sh_mask] if sh_mask is not None else rewards
            err_r = r_cv - (
                snap.metadata["pred_exp_ridge"][sh_mask]
                if sh_mask is not None
                else snap.metadata["pred_exp_ridge"]
            )
            err_g = r_cv - (
                snap.metadata["pred_exp_nl"][sh_mask]
                if sh_mask is not None
                else snap.metadata["pred_exp_nl"]
            )
            err_leaf = (
                r_cv
                - (
                    snap.metadata["pred_exp_leaf"][sh_mask]
                    if sh_mask is not None
                    else snap.metadata["pred_exp_leaf"]
                )
                if "pred_exp_leaf" in snap.metadata
                else None
            )
            self._update_auto_cv(
                err_r,
                err_g,
                err_leaf,
                scale=self._reward_scale(),
                n_obs=int(r_cv.shape[0]),
                rewards=r_cv,
            )

        # 1. Update Lag-tau gate independently per expert so inactive experts never freeze!
        snap_gen = int(snap.metadata.get("backbone_gen", self._backbone_gen))
        snap_exp = snap.metadata.get("expert_used", self._active_expert)
        if self.config.use_online_residual:
            if has_shadow:
                if has_sh_rows:
                    r_sh = rewards[sh_mask] if sh_mask is not None else rewards
                    if (
                        self._residual_ridge is not None
                        and "pred_base_ridge" in snap.metadata
                        and "pred_fast_ridge" in snap.metadata
                    ):
                        pb_r = snap.metadata["pred_base_ridge"]
                        pf_r = snap.metadata["pred_fast_ridge"]
                        self._residual_ridge.update_lag_gate(
                            pb_r[sh_mask] if sh_mask is not None else pb_r,
                            pf_r[sh_mask] if sh_mask is not None else pf_r,
                            r_sh,
                        )
                    if snap_gen == self._backbone_gen:
                        if "pred_base_nl" in snap.metadata and "pred_fast_nl" in snap.metadata:
                            pb_n = snap.metadata["pred_base_nl"]
                            pf_n = snap.metadata["pred_fast_nl"]
                            self._residual.update_lag_gate(
                                pb_n[sh_mask] if sh_mask is not None else pb_n,
                                pf_n[sh_mask] if sh_mask is not None else pf_n,
                                r_sh,
                            )
                        if (
                            self._residual_nl is not None
                            and "pred_base_leaf" in snap.metadata
                            and "pred_fast_leaf" in snap.metadata
                        ):
                            pb_l = snap.metadata["pred_base_leaf"]
                            pf_l = snap.metadata["pred_fast_leaf"]
                            self._residual_nl.update_lag_gate(
                                pb_l[sh_mask] if sh_mask is not None else pb_l,
                                pf_l[sh_mask] if sh_mask is not None else pf_l,
                                r_sh,
                            )
            else:
                exp_match = (not self._auto_mode) or (snap_exp == self._active_expert)
                if snap_gen == self._backbone_gen and exp_match:
                    gate_res = self._active_residual()
                    if gate_res is not None:
                        gate_res.update_lag_gate(snap.pred_base, snap.pred_fast, rewards)

        # 2. Compute dynamic-base residual error and update scale-invariant residual + WoLF BOCPD
        base_ridge, _ = self._backbone.predict_ridge_only(phi)
        e_ridge = rewards - base_ridge[idx, a]
        if self.config.use_offline_backbone and self.config.backbone_type in ("lgbm", "auto"):
            base_nl, _ = self._backbone.predict(X, phi)
            e_nl = rewards - base_nl[idx, a]
        else:
            e_nl = e_ridge

        disable_wolf = self._is_sparse_binary_regime()
        hl_mult = self._sparse_binary_hl_mult()
        if self.config.use_online_residual:
            phi_res = self._build_residual_phi(X, X_std, for_nl=False)
            if self._auto_mode and self._active_expert == "ridge" and self._residual_ridge is not None:
                bocpd_sig = self._residual_ridge.compute_robust_bocpd_signal(
                    phi, a, e_ridge, disable_wolf=disable_wolf
                )
            elif (
                self._auto_mode
                and self._active_expert == "lgbm+leaf"
                and self._has_leaf_expert()
                and self._residual_nl is not None
            ):
                phi_nl = self._build_residual_phi(X, X_std, for_nl=True)
                bocpd_sig = self._residual_nl.compute_robust_bocpd_signal(
                    phi_nl, a, e_nl, disable_wolf=disable_wolf
                )
            else:
                bocpd_sig = self._residual.compute_robust_bocpd_signal(
                    phi_res, a, e_nl, disable_wolf=disable_wolf
                )
            bocpd_state = self.bocpd.update(bocpd_sig)
            p_sh = bocpd_state.changepoint_prob
            self._residual.update_weights(
                phi_res,
                a,
                e_nl,
                shift_prob=p_sh,
                disable_wolf=disable_wolf,
                halflife_mult=hl_mult,
            )
            if self._auto_mode and self._residual_ridge is not None:
                self._residual_ridge.update_weights(
                    phi,
                    a,
                    e_ridge,
                    shift_prob=p_sh,
                    disable_wolf=disable_wolf,
                    halflife_mult=hl_mult,
                )
            if self._auto_mode and self._has_leaf_expert() and self._residual_nl is not None:
                phi_nl = self._build_residual_phi(X, X_std, for_nl=True)
                self._residual_nl.update_weights(
                    phi_nl,
                    a,
                    e_nl,
                    shift_prob=p_sh,
                    disable_wolf=disable_wolf,
                    halflife_mult=hl_mult,
                )
        else:
            e_obs = e_ridge if self._active_expert == "ridge" else e_nl
            batch_mse = float(np.mean(e_obs**2))
            scale2 = max(self._reward_scale() ** 2, 1e-10)
            self.bocpd.update(float(np.log1p(batch_mse / scale2)))

        # 3. Anti-Recency Firewall: bootstrap Anchor on batch 0 (so base != 0.0),
        # then hold raw (X, a, r) behind firewall lag buffer!
        firewall_active = (
            self.config.use_firewall
            and self.config.firewall_lag_batches > 0
            and self._conf_rows > 0
        )
        if firewall_active:
            self._firewall_buf.append((X, a, rewards))
            while len(self._firewall_buf) > self.config.firewall_lag_batches:
                Xf, af, rf = self._firewall_buf.popleft()
                self._confirm_into_backbone(Xf, af, rf)
        else:
            self._confirm_into_backbone(X, a, rewards)

    def _reanchor_residual_arms(
        self,
        res_obj: DelayCalibratedLinearResidual,
        arms: Sequence[int],
        use_nl_backbone: bool,
        for_nl: bool = False,
    ) -> None:
        if not arms or not self.config.use_online_residual:
            return
        assert self._scaler is not None and self._backbone is not None
        res_obj.reset_arms(arms)
        disable_wolf = self._is_sparse_binary_regime()
        hl_mult = self._sparse_binary_hl_mult()
        for Xb, ab, rb in self._firewall_buf:
            Xb_std = self._scaler.transform(Xb, update_stats=False)
            phi_b = np.hstack([Xb_std, np.ones((Xb_std.shape[0], 1), dtype=np.float64)])
            phi_res = self._build_residual_phi(Xb, Xb_std, for_nl=for_nl)
            base_b, _ = (
                self._backbone.predict(Xb, phi_b)
                if use_nl_backbone
                else self._backbone.predict_ridge_only(phi_b)
            )
            eb = rb - base_b[np.arange(Xb.shape[0]), ab]
            res_obj.update_weights(
                phi_res,
                ab,
                eb,
                shift_prob=0.0,
                only_arms=arms,
                update_sigma=False,
                disable_wolf=disable_wolf,
                halflife_mult=hl_mult,
            )

    def _confirm_into_backbone(
        self,
        X: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
    ) -> None:
        assert self._scaler is not None and self._backbone is not None and self._residual is not None
        X_std = self._scaler.transform(X, update_stats=False)
        phi = np.hstack([X_std, np.ones((X_std.shape[0], 1), dtype=np.float64)])
        self._backbone.update_ridge(phi, actions, rewards)
        self._conf_X.append(X)
        self._conf_a.append(actions)
        self._conf_r.append(rewards)
        self._conf_rows += X.shape[0]
        self._confirmed_batches_since_refit += 1

        while self._conf_rows > self.config.backbone_max_rows and len(self._conf_X) > 1:
            dropped = self._conf_X.pop(0)
            self._conf_a.pop(0)
            self._conf_r.pop(0)
            self._conf_rows -= dropped.shape[0]

        if (
            self._conf_rows >= self.config.backbone_min_rows
            and (
                self._backbone.refit_count == 0
                or self._confirmed_batches_since_refit >= self.config.backbone_refit_every
            )
        ):
            prev_ridge_theta = self._backbone._ridge_theta.copy()
            X_all = np.vstack(self._conf_X)
            a_all = np.concatenate(self._conf_a)
            r_all = np.concatenate(self._conf_r)
            X_all_std = self._scaler.transform(X_all, update_stats=False)
            phi_all = np.hstack([X_all_std, np.ones((X_all_std.shape[0], 1), dtype=np.float64)])
            changed_arms = self._backbone.refit_nonlinear(
                X_all,
                phi_all,
                a_all,
                r_all,
                update_live_ridge=True,
            )
            self._confirmed_batches_since_refit = 0

            ridge_changed = [
                arm
                for arm in range(self._internal_arms)
                if float(np.linalg.norm(self._backbone._ridge_theta[arm] - prev_ridge_theta[arm]))
                > 1e-3
            ]

            was_leaf_fitted = self._leaf_proj is not None and self._leaf_proj.is_fitted
            leaf_changed = False
            if self._leaf_proj is not None and (
                changed_arms or (not was_leaf_fitted and self._backbone.has_any_lgbm())
            ):
                leaf_changed = self._leaf_proj.fit_from_boosters(
                    self._backbone.lgbm_boosters, X_all
                )
            if leaf_changed:
                self._leaf_gen += 1
                if self._pend_gram_nl is not None:
                    self._pend_gram_nl.fill(0.0)
                self._pending_grams_nl.clear()

            if self._auto_mode and not self._backbone.has_any_lgbm():
                self._active_expert = "ridge"

            if self.config.use_online_residual:
                if changed_arms or leaf_changed:
                    if changed_arms and self._auto_mode and self._residual_ridge is None:
                        self._residual_ridge = copy.deepcopy(self._residual)
                    self._backbone_gen += 1
                reset_nl = sorted(
                    set(changed_arms)
                    | {a for a in ridge_changed if self._backbone._lgbm_boosters[a] is None}
                )
                if self._auto_mode:
                    if reset_nl:
                        self._reanchor_residual_arms(
                            self._residual, reset_nl, use_nl_backbone=True, for_nl=False
                        )
                    if self._residual_nl is not None and self._leaf_proj is not None and self._leaf_proj.is_fitted:
                        if (not was_leaf_fitted or not self._residual_nl._sigma2_init) and self._residual._sigma2_init:
                            self._residual_nl._sigma2_ema = self._residual._sigma2_ema
                            self._residual_nl._sigma2_init = True
                            self._residual_nl._gate_cov_ema = self._residual._gate_cov_ema
                            self._residual_nl._gate_var_ema = self._residual._gate_var_ema
                            self._residual_nl._gate_weight = self._residual._gate_weight
                            self._residual_nl.g_lag = self._residual.g_lag
                        nl_reset = (
                            list(range(self._internal_arms))
                            if leaf_changed
                            else reset_nl
                        )
                        if nl_reset:
                            self._reanchor_residual_arms(
                                self._residual_nl, nl_reset, use_nl_backbone=True, for_nl=True
                            )
                else:
                    eff_reset = (
                        list(range(self._internal_arms))
                        if leaf_changed
                        else (
                            reset_nl
                            if self.config.backbone_type == "lgbm"
                            else ridge_changed
                        )
                    )
                    if eff_reset:
                        self._reanchor_residual_arms(
                            self._residual,
                            eff_reset,
                            use_nl_backbone=(self.config.backbone_type == "lgbm"),
                            for_nl=False,
                        )
                if self._auto_mode and self._residual_ridge is not None and ridge_changed:
                    self._reanchor_residual_arms(
                        self._residual_ridge, ridge_changed, use_nl_backbone=False, for_nl=False
                    )

    @property
    def delay_confidence(self) -> float:
        res = self._active_residual()
        return 0.0 if res is None else res.g_lag

    @property
    def active_backbone(self) -> str:
        return self._active_expert

    @property
    def backbone_refits(self) -> int:
        return 0 if self._backbone is None else self._backbone.refit_count

    @property
    def backbone_generation(self) -> int:
        return self._backbone_gen

    def incrementality_proof(self) -> IncrementalityProof:
        """Compute live Welch two-sample incrementality proof (treatment vs ghost holdout)."""
        tr = np.asarray(self._inc_treat_rewards, dtype=np.float64)
        ho = np.asarray(self._inc_holdout_rewards, dtype=np.float64)
        n_t = int(tr.size)
        n_h = int(ho.size)
        if n_t < 2 or n_h < 2:
            t_m = float(np.mean(tr)) if n_t > 0 else 0.0
            h_m = float(np.mean(ho)) if n_h > 0 else 0.0
            diff = t_m - h_m
            return IncrementalityProof(
                holdout_frac=float(self.config.holdout_frac),
                treat_n=n_t,
                holdout_n=n_h,
                treat_mean=t_m,
                holdout_mean=h_m,
                lift_abs=diff,
                lift_pct=100.0 * diff / max(abs(h_m), 1e-6),
                ci95_lo=diff,
                ci95_hi=diff,
                p_value=1.0,
            )
        t_m = float(np.mean(tr))
        h_m = float(np.mean(ho))
        diff = t_m - h_m
        res = stats.ttest_ind(tr, ho, equal_var=False)
        p_raw = float(res.pvalue)  # type: ignore[arg-type]
        p_f = p_raw if np.isfinite(p_raw) else 1.0
        ci = res.confidence_interval(confidence_level=0.95)
        ci_lo = float(ci.low) if np.isfinite(ci.low) else diff  # type: ignore[arg-type]
        ci_hi = float(ci.high) if np.isfinite(ci.high) else diff  # type: ignore[arg-type]
        return IncrementalityProof(
            holdout_frac=float(self.config.holdout_frac),
            treat_n=n_t,
            holdout_n=n_h,
            treat_mean=t_m,
            holdout_mean=h_m,
            lift_abs=diff,
            lift_pct=100.0 * diff / max(abs(h_m), 1e-6),
            ci95_lo=ci_lo,
            ci95_hi=ci_hi,
            p_value=p_f,
        )
