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

import hashlib
import time
import warnings
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from lightgbm import LGBMRegressor
from scipy import stats

from theseus.core.delay_queue import DecisionSnapshot, NonDeadlockingDelayQueue
from theseus.core.types import ActionMask, ConstraintFilter
from theseus.drift.monitor import BOCPDMonitor

MaskPredicateFn = Callable[[np.ndarray, int], np.ndarray]


@dataclass
class ProdConfig:
    """Lean, fully-wired configuration for `TheseusProdEngine` (zero unused flags)."""

    num_arms: int
    feature_names: tuple[str, ...] = ()
    arm_names: tuple[str, ...] = ()
    seed: int = 0

    # Offline nonlinear backbone & Anti-Recency Firewall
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

    # Online delay-calibrated linear residual (all half-lives in rows -> batch-size invariant!)
    use_online_residual: bool = True
    use_delay_gate: bool = True
    use_wolf: bool = True
    residual_l2: float = 2.0
    residual_halflife_rows: float = 240.0
    shift_halflife_rows: float = 60.0
    wolf_c: float = 3.5
    gate_halflife_rows: float = 300.0
    gate_prior_weight: float = 25.0
    gate_init: float = 0.5

    # Deterministic UCB (scaled by actual residual innovation std) & BOCPD monitor
    ucb_beta: float = 0.12
    bocpd_hazard: float = 1.0 / 60.0
    bocpd_max_run_length: int = 250

    # Built-in merchant incrementality proof (deterministic entity-hashed ghost holdout; 0.0 = off)
    holdout_frac: float = 0.0
    holdout_salt: str = "theseus-prod-holdout-v3"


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

    def __init__(self, feature_dim: int, std_clip: float = 8.0) -> None:
        self.feature_dim = int(feature_dim)
        self.std_clip = float(std_clip)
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
                self._m2 = np.maximum(batch_m2, 1.0)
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
    """Periodic Firewalled Offline Nonlinear Backbone (`LGBMRegressor` per arm) with exact
    unpenalized-intercept Ridge normal equations and blocked 2-fold OOS promotion gating.
    """

    def __init__(self, num_arms: int, feature_dim: int, config: ProdConfig) -> None:
        self.num_arms = int(num_arms)
        self.feature_dim = int(feature_dim)
        self.config = config
        p = self.feature_dim + 1
        self._reg_eye = np.eye(p, dtype=np.float64) * config.backbone_l2
        # Unpenalized intercept for point estimate so constant-target arms fit without shrinkage bias,
        # while leverage uses full `backbone_l2` diagonal so unpulled arms never explode to 1e6 std!
        self._reg_eye[-1, -1] = 1e-6
        self._lev_eye = np.eye(p, dtype=np.float64) * config.backbone_l2
        self._lev_pad = self._lev_eye - self._reg_eye

        self._ridge_lam = np.array([self._reg_eye.copy() for _ in range(num_arms)])
        self._ridge_b = np.zeros((num_arms, p), dtype=np.float64)
        self._ridge_inv = np.array([np.linalg.inv(self._lev_eye) for _ in range(num_arms)])
        self._ridge_theta = np.zeros((num_arms, p), dtype=np.float64)

        self._lgbm_boosters: list[Any | None] = [None] * num_arms
        self.refit_count = 0

    def update_ridge(self, phi: np.ndarray, actions: np.ndarray, rewards: np.ndarray) -> None:
        """Exact incremental sufficient-statistic update on confirmed firewalled data."""
        p = self.feature_dim + 1
        eye_p = np.eye(p, dtype=np.float64)
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                pa = phi[m]
                self._ridge_lam[a] += pa.T @ pa
                self._ridge_b[a] += pa.T @ rewards[m]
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
                lam = pa.T @ pa + self._reg_eye
                b = pa.T @ rewards[m]
                self._ridge_lam[a] = lam
                self._ridge_b[a] = b
                self._ridge_theta[a] = np.linalg.solve(lam, b)
                self._ridge_inv[a] = np.linalg.solve(lam + self._lev_pad, eye_p)
            else:
                self._ridge_lam[a] = self._reg_eye.copy()
                self._ridge_b[a] = np.zeros(p, dtype=np.float64)
                self._ridge_inv[a] = np.linalg.solve(self._lev_eye, eye_p)
                self._ridge_theta[a] = np.zeros(p, dtype=np.float64)

    def refit_nonlinear(
        self,
        X_raw: np.ndarray,
        phi_all: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
    ) -> list[int]:
        """Refit Ridge in current scaler coordinates and promote regularized per-arm
        `LGBMRegressor` ONLY when it beats unpenalized-intercept Ridge on blocked 2-fold OOS MSE.

        Returns the list of arm indices whose backbone prediction function changed.
        """
        self.rebuild_ridge(phi_all, actions, rewards)
        changed_arms: list[int] = []
        if not self.config.use_offline_backbone or X_raw.shape[0] < self.config.backbone_min_rows:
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
                        changed_arms.append(a)
                    continue

                Xa = X_raw[m]
                pa = phi_all[m]
                ra = rewards[m]
                # Skip tree promotion on near-constant targets (unpenalized Ridge is already exact!)
                if float(np.std(ra)) < 1e-8:
                    if had_booster:
                        self._lgbm_boosters[a] = None
                        changed_arms.append(a)
                    continue

                # Chronologically blocked 2-fold CV (avoids adjacent-row autocorrelation leakage!)
                mid = n_a // 2
                f0 = np.arange(0, mid)
                f1 = np.arange(mid, n_a)
                lgbm_oos = np.empty(n_a, dtype=np.float64)
                ridge_oos = np.empty(n_a, dtype=np.float64)
                for tr, va in ((f0, f1), (f1, f0)):
                    th_tr = np.linalg.solve(pa[tr].T @ pa[tr] + self._reg_eye, pa[tr].T @ ra[tr])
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
                    changed_arms.append(a)
                else:
                    if had_booster:
                        changed_arms.append(a)
                    self._lgbm_boosters[a] = None
        self.refit_count += 1
        return changed_arms

    def predict(self, X_raw: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(base_scores, base_leverage)` both of shape `(N, A)`."""
        n = phi.shape[0]
        if n == 0:
            return np.empty((0, self.num_arms), dtype=np.float64), np.empty(
                (0, self.num_arms), dtype=np.float64
            )
        scores = phi @ self._ridge_theta.T
        if self.config.use_offline_backbone:
            for a, booster in enumerate(self._lgbm_boosters):
                if booster is not None:
                    scores[:, a] = np.asarray(booster.predict(X_raw), dtype=np.float64)
        proj = np.matmul(phi[None, :, :], self._ridge_inv)  # (A, N, p)
        leverage = np.maximum(np.sum(proj * phi[None, :, :], axis=2).T, 1e-8)
        return scores.reshape(n, self.num_arms), leverage


class DelayCalibratedLinearResidual:
    """Fast online linear residual fitted on dynamic-base errors `e = r - f_base(x, a)`:
    1. Row-half-life parameterized discounted Ridge (batch-size invariant!)
    2. Dimensionally exact BOCPD-gated WoLF: `pred_var = sigma2 * (1 + leverage)`
    3. Scale-invariant (dimensionless) Lag-tau Empirical-Bayes shrinkage scalar `g_lag in [0, 1]`
    4. Exact re-anchoring when the offline backbone refreshes (zero double-counting!).
    """

    def __init__(self, num_arms: int, feature_dim: int, config: ProdConfig) -> None:
        self.num_arms = int(num_arms)
        self.feature_dim = int(feature_dim)
        self.config = config
        p = self.feature_dim + 1
        self._eye = np.eye(p, dtype=np.float64) * config.residual_l2
        self._eye[-1, -1] = max(config.residual_l2 * 0.25, 1e-4)
        self._eye_inv = np.linalg.inv(self._eye)

        self._lam = np.array([self._eye.copy() for _ in range(num_arms)])
        self._b = np.zeros((num_arms, p), dtype=np.float64)
        self._inv = np.array([self._eye_inv.copy() for _ in range(num_arms)])
        self._delta = np.zeros((num_arms, p), dtype=np.float64)

        # Running innovation variance (scale-invariant normalizer across CTR, [0,1], USD, GBP!)
        self._sigma2_ema: float = 1.0
        self._sigma2_init: bool = False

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
    ) -> float:
        """WoLF-robust scale-free `log1p(rob_mse / prev_s2)` for BOCPD without mutating state."""
        n = phi.shape[0]
        if n == 0:
            return 0.0
        idx = np.arange(n)
        pred_res, _, leverage = self.predict(phi)
        innov = e_targets - pred_res[idx, actions]
        row_sq = innov**2
        prev_s2 = (
            self._sigma2_ema
            if self._sigma2_init
            else (
                self._robust_batch_var(innov)
                if self.config.use_wolf
                else max(float(np.mean(row_sq)), 1e-10)
            )
        )
        if self.config.use_wolf:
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
    ) -> float:
        """Closed-form row-half-life discounted Ridge residual update with MAD/20%-trimmed
        cold-start variance and BOCPD-gated WoLF outlier weights."""
        n = phi.shape[0]
        if n == 0:
            return 0.0

        idx = np.arange(n)
        pred_res, _, leverage = self.predict(phi)
        innov = e_targets - pred_res[idx, actions]
        batch_mse = float(np.mean(innov**2))

        if not self._sigma2_init and update_sigma:
            init_var = (
                self._robust_batch_var(innov) if self.config.use_wolf else max(batch_mse, 1e-10)
            )
            self._sigma2_ema = max(init_var, 1e-10)
            self._sigma2_init = True

        prev_sigma2 = self._sigma2_ema if self._sigma2_init else max(batch_mse, 1e-10)

        if self.config.use_wolf:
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

        # Row-half-life parameterized forgetting (100% invariant to batch size!)
        p_sh = float(np.clip(shift_prob, 0.0, 1.0))
        hl_base = max(self.config.residual_halflife_rows, 10.0)
        hl_shift = max(min(self.config.shift_halflife_rows, hl_base), 5.0)
        hl_eff = (1.0 - p_sh) * hl_base + p_sh * hl_shift
        g_row = float(2.0 ** (-1.0 / hl_eff))
        exps = np.arange(n - 1, -1, -1, dtype=np.float64)
        decay_w = np.power(g_row, exps) * wolf_w
        gn = float(g_row**n)

        target_arms = range(self.num_arms) if only_arms is None else tuple(int(a) for a in only_arms)
        p = self.feature_dim + 1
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

        self._scaler: _OnlineFeatureScaler | None = None
        self._backbone: OfflineLightGBMBackbone | None = None
        self._residual: DelayCalibratedLinearResidual | None = None
        self.bocpd = BOCPDMonitor(
            hazard=config.bocpd_hazard,
            max_run_length=config.bocpd_max_run_length,
        )
        self.delay_queue: NonDeadlockingDelayQueue[DecisionSnapshot] = NonDeadlockingDelayQueue()

        # Anti-Recency Firewall stores RAW (X, a, r) so confirmation always uses current scaler!
        self._firewall_buf: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque()
        self._conf_X: list[np.ndarray] = []
        self._conf_a: list[np.ndarray] = []
        self._conf_r: list[np.ndarray] = []
        self._conf_rows: int = 0

        self._backbone_gen: int = 0
        self._decision_count: int = 0
        self._warm_steps: int = 0
        self._confirmed_batches_since_refit: int = 0
        self.total_guardrail_interventions: int = 0
        self._arm_pulls: np.ndarray = np.zeros(self.num_arms, dtype=np.int64)
        self._r_count: int = 0
        self._r_mean: float = 0.0
        self._r_m2: float = 0.0
        # Live Merchant Incrementality Proof ledger (treatment vs deterministic ghost holdout)
        self._inc_treat_rewards: list[float] = []
        self._inc_holdout_rewards: list[float] = []

    def _reward_scale(self) -> float:
        """Scale-invariant innovation std (no hardcoded 0.25/0.5 floors -> works on CTR & USD!)."""
        rel_floor = max(1e-6 * max(abs(self._r_mean), 1.0), 1e-6)
        if self._residual is not None and self._residual._sigma2_init:
            return max(self._residual.innovation_std, rel_floor)
        if self._r_count < 10:
            return 1.0
        std = float(np.sqrt(max(self._r_m2 / max(self._r_count - 1, 1), 0.0)))
        return max(std, rel_floor)

    def _update_reward_stats(self, rewards: np.ndarray) -> None:
        for val in np.asarray(rewards, dtype=np.float64):
            self._r_count += 1
            delta = float(val) - self._r_mean
            self._r_mean += delta / self._r_count
            delta2 = float(val) - self._r_mean
            self._r_m2 += delta * delta2

    def _ensure_initialized(self, feature_dim: int) -> None:
        if self._scaler is None:
            self._scaler = _OnlineFeatureScaler(feature_dim)
            self._backbone = OfflineLightGBMBackbone(self.num_arms, feature_dim, self.config)
            self._residual = DelayCalibratedLinearResidual(self.num_arms, feature_dim, self.config)

    def _feature_name(self, idx: int) -> str:
        if idx < len(self.config.feature_names):
            return self.config.feature_names[idx]
        return f"feature_{idx}"

    def _arm_name(self, arm: int) -> str:
        if arm < len(self.config.arm_names):
            return self.config.arm_names[arm]
        return f"arm_{arm}"

    def _build_mask(
        self, X: np.ndarray, valid_mask_override: np.ndarray | None = None
    ) -> np.ndarray:
        n = X.shape[0]
        base = np.ones((n, self.num_arms), dtype=np.bool_)
        if self.constraint_filter is not None:
            base &= np.asarray(self.constraint_filter.get_mask(X, self.num_arms), dtype=np.bool_)
        if valid_mask_override is not None:
            base &= np.asarray(valid_mask_override, dtype=np.bool_)
        return ActionMask(base).valid_mask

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
        n, d = X_arr.shape
        self._ensure_initialized(d)
        assert self._scaler is not None and self._backbone is not None and self._residual is not None

        t_dec = self._decision_count if t_decision is None else int(t_decision)
        self._decision_count += 1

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
                metadata={"backbone_gen": self._backbone_gen},
            )
            return ProdDecisionBatch(
                t_decision=t_dec,
                actions=empty_a,
                propensities=empty_1d,
                pred_base=empty_2d,
                pred_shift_delta=empty_2d,
                pred_full=empty_2d,
                pred_std=empty_2d,
                delay_confidence=float(self._residual.g_lag if self.config.use_online_residual else 0.0),
                guardrail_interventions=0,
                hot_ms=0.0,
                snapshot=snap,
                explanations=(),
                is_holdout=np.zeros(0, dtype=np.bool_),
                pred_fast_raw=empty_2d,
            )

        X_std = self._scaler.transform(X_arr, update_stats=True)
        phi = np.hstack([X_std, np.ones((n, 1), dtype=np.float64)])
        eff_mask = self._build_mask(X_arr, valid_mask_override=valid_mask)

        base_scores, base_lev = self._backbone.predict(X_arr, phi)
        if self.config.use_online_residual:
            raw_res, unclamped_res, res_lev = self._residual.predict(phi)
            g_lag = self._residual.g_lag if self.config.use_delay_gate else 1.0
            shift_delta = g_lag * raw_res
            pred_full = base_scores + shift_delta
            raw_std = np.sqrt(np.maximum(base_lev + (g_lag**2) * res_lev, 1e-8))
        else:
            raw_res = np.zeros_like(base_scores)
            unclamped_res = np.zeros_like(base_scores)
            g_lag = 0.0
            shift_delta = np.zeros_like(base_scores)
            pred_full = base_scores.copy()
            raw_std = np.sqrt(np.maximum(base_lev, 1e-8))

        r_scale = self._reward_scale()
        pred_std = r_scale * raw_std

        pure_ucb = pred_full + float(self.config.ucb_beta) * pred_std
        unconstrained = np.argmax(pure_ucb, axis=1).astype(np.int64)
        masked_pure = np.where(eff_mask, pure_ucb, -np.inf)
        actions = np.argmax(masked_pure, axis=1).astype(np.int64)

        unpulled_arms = np.flatnonzero(self._arm_pulls < 5)
        if unpulled_arms.size > 0:
            rr_cursor = int(self._decision_count - 1)
            for i in range(n):
                valid_unpulled = [int(a) for a in unpulled_arms if eff_mask[i, int(a)]]
                if valid_unpulled:
                    actions[i] = valid_unpulled[(i + rr_cursor) % len(valid_unpulled)]

        # Optional deterministic ghost-holdout routing (still obeys hard `eff_mask`!)
        holdout_mask = self._compute_holdout_mask(n, t_dec, entity_ids)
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
        for a_val in range(self.num_arms):
            self._arm_pulls[a_val] += int(np.sum(actions == a_val))

        idx = np.arange(n)
        props = np.ones(n, dtype=np.float64)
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
            metadata={
                "backbone_gen": self._backbone_gen,
                "is_holdout": holdout_mask.copy(),
                "has_baseline": baseline_actions is not None,
            },
        )

        explanations: list[DecisionExplanation] = []
        if explain:
            delta_w = self._residual.delta_weights
            reason = (
                self.constraint_filter.reason
                if isinstance(self.constraint_filter, BusinessGuardrailFilter)
                else ("action_mask" if self.constraint_filter is not None else None)
            )
            for i in range(n):
                a_i = int(actions[i])
                if self.config.use_online_residual and g_lag > 0.0:
                    # Exact clamp attenuation ratio so sum(all_shift_drivers) == recent_shift_delta!
                    u_val = float(unclamped_res[i, a_i])
                    c_val = float(raw_res[i, a_i])
                    clip_ratio = (c_val / u_val) if abs(u_val) > 1e-12 else 1.0
                    feat_contribs = g_lag * clip_ratio * X_std[i] * delta_w[a_i, :-1]
                    bias_contrib = float(g_lag * clip_ratio * delta_w[a_i, -1])
                    all_list = [
                        (self._feature_name(j), float(feat_contribs[j]))
                        for j in range(d)
                    ]
                    all_list.append(("baseline_shift", bias_contrib))
                    sorted_drivers = sorted(all_list, key=lambda kv: abs(kv[1]), reverse=True)
                    top_drivers = tuple(sorted_drivers[:3])
                    all_drivers = tuple(all_list)
                else:
                    top_drivers = ()
                    all_drivers = ()
                explanations.append(
                    DecisionExplanation(
                        t_decision=t_dec,
                        chosen_arm=a_i,
                        chosen_arm_name=self._arm_name(a_i),
                        base_score=float(base_scores[i, a_i]),
                        recent_shift_delta=float(shift_delta[i, a_i]),
                        predicted_value=float(pred_full[i, a_i]),
                        delay_confidence=float(g_lag),
                        top_shift_drivers=top_drivers,
                        all_shift_drivers=all_drivers,
                        guardrail_applied=bool(intervened_mask[i]),
                        guardrail_reason=reason if intervened_mask[i] else None,
                        is_holdout=bool(holdout_mask[i]),
                    )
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
            explanations=tuple(explanations),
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

    def flush_pending(self) -> int:
        """Flush any remaining queued feedback in ascending `t_decision` order."""
        ready = self.delay_queue.flush()
        for _, snap, rew in ready:
            self._ingest_snapshot(snap, rew)
        return len(ready)

    def _ingest_snapshot(self, snap: DecisionSnapshot, rewards: np.ndarray) -> None:
        assert self._scaler is not None and self._backbone is not None and self._residual is not None
        X = snap.X
        a = snap.actions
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

        # 1. Update Lag-tau gate ONLY when snapshot belongs to the current backbone generation
        snap_gen = int(snap.metadata.get("backbone_gen", self._backbone_gen))
        if self.config.use_online_residual and snap_gen == self._backbone_gen:
            self._residual.update_lag_gate(snap.pred_base, snap.pred_fast, rewards)

        # 2. Compute dynamic-base residual error and update scale-invariant residual + WoLF-robust BOCPD
        base_now, _ = self._backbone.predict(X, phi)
        e_dynamic = rewards - base_now[idx, a]

        if self.config.use_online_residual:
            bocpd_sig = self._residual.compute_robust_bocpd_signal(phi, a, e_dynamic)
            bocpd_state = self.bocpd.update(bocpd_sig)
            self._residual.update_weights(phi, a, e_dynamic, shift_prob=bocpd_state.changepoint_prob)
        else:
            batch_mse = float(np.mean(e_dynamic**2))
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
            self.config.use_offline_backbone
            and self._conf_rows >= self.config.backbone_min_rows
            and (
                self._backbone.refit_count == 0
                or self._confirmed_batches_since_refit >= self.config.backbone_refit_every
            )
        ):
            X_all = np.vstack(self._conf_X)
            a_all = np.concatenate(self._conf_a)
            r_all = np.concatenate(self._conf_r)
            X_all_std = self._scaler.transform(X_all, update_stats=False)
            phi_all = np.hstack([X_all_std, np.ones((X_all_std.shape[0], 1), dtype=np.float64)])
            changed_arms = self._backbone.refit_nonlinear(X_all, phi_all, a_all, r_all)
            self._confirmed_batches_since_refit = 0

            # Re-anchor online residual cleanly against refreshed backbone so it NEVER double-counts!
            if changed_arms and self.config.use_online_residual:
                self._backbone_gen += 1
                self._residual.reset_arms(changed_arms)
                # Warm-re-anchor on the firewalled tail buffer against the new backbone
                for Xb, ab, rb in self._firewall_buf:
                    Xb_std = self._scaler.transform(Xb, update_stats=False)
                    phib = np.hstack([Xb_std, np.ones((Xb_std.shape[0], 1), dtype=np.float64)])
                    base_b, _ = self._backbone.predict(Xb, phib)
                    eb = rb - base_b[np.arange(Xb.shape[0]), ab]
                    self._residual.update_weights(
                        phib,
                        ab,
                        eb,
                        shift_prob=0.0,
                        only_arms=changed_arms,
                        update_sigma=False,
                    )

    @property
    def delay_confidence(self) -> float:
        return 0.0 if self._residual is None else self._residual.g_lag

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
