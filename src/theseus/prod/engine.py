"""Theseus `prod` Engine:
- Firewall-Protected Periodic Offline Nonlinear Backbone (`LightGBM` with Ridge warmup)
- BOCPD-Gated WoLF Online Linear Residual with Row-Count-Normalized Lag-tau Shrinkage Gate
- Hard `ActionMask` / `ConstraintFilter` Business Guardrails
- Plain-English Additive Decision Explanations (`base_score + recent_shift_delta == pred_full`)
- Deterministic Action Selection (`propensity == 1.0`, zero live randomization tax)
- Non-Deadlocking `t_decision`-Ordered Delayed Maturation Queue.

Strictly obeys "Hard Code Nothing": zero commerce-specific rules or hardcoded reward scales
inside the engine — all business rules enter via external `ConstraintFilter`.
"""

from __future__ import annotations

import time
import warnings
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from lightgbm import LGBMRegressor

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
    firewall_lag_batches: int = 4
    backbone_refit_every: int = 12
    backbone_min_rows: int = 320
    backbone_min_arm_rows: int = 80
    backbone_max_rows: int = 20000
    backbone_n_estimators: int = 50
    backbone_num_leaves: int = 7
    backbone_lr: float = 0.06
    backbone_l2: float = 1.0

    # Online delay-calibrated linear residual
    use_online_residual: bool = True
    use_delay_gate: bool = True
    use_wolf: bool = True
    residual_l2: float = 2.0
    residual_decay: float = 0.992
    wolf_c: float = 3.0
    gate_halflife_rows: float = 300.0
    gate_prior_weight: float = 25.0
    gate_init: float = 0.5

    # Deterministic UCB (scaled by actual residual innovation std, NOT raw target std!)
    ucb_beta: float = 0.12
    bocpd_hazard: float = 1.0 / 60.0
    bocpd_max_run_length: int = 250


@dataclass(frozen=True)
class DecisionExplanation:
    """Plain-English, exact additive explanation emitted per decision for merchant dashboards."""

    t_decision: int
    chosen_arm: int
    chosen_arm_name: str
    base_score: float
    recent_shift_delta: float
    predicted_value: float
    delay_confidence: float
    top_shift_drivers: tuple[tuple[str, float], ...]
    guardrail_applied: bool
    guardrail_reason: str | None = None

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
    pred_std: np.ndarray
    delay_confidence: float
    guardrail_interventions: int
    hot_ms: float
    snapshot: DecisionSnapshot
    explanations: tuple[DecisionExplanation, ...] = ()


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
        if not np.all(np.any(mask, axis=1)):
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
        if X_arr.shape[1] != self.feature_dim:
            raise ValueError(f"Expected feature_dim={self.feature_dim}, got {X_arr.shape[1]}")
        if update_stats and X_arr.shape[0] > 0:
            # Exact batched Chan/Welford parallel variance update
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
    incremental Ridge normal-equation fallback for cold-start & sparse arms and exact
    epistemic uncertainty `phi^T Lambda_anc^{-1} phi`.
    """

    def __init__(self, num_arms: int, feature_dim: int, config: ProdConfig) -> None:
        self.num_arms = int(num_arms)
        self.feature_dim = int(feature_dim)
        self.config = config
        p = self.feature_dim + 1

        # Incremental Ridge normal equations (exact O(d^2) memory & epistemic uncertainty!)
        self._ridge_lam = np.array(
            [np.eye(p, dtype=np.float64) * config.backbone_l2 for _ in range(num_arms)]
        )
        self._ridge_b = np.zeros((num_arms, p), dtype=np.float64)
        self._ridge_inv = np.array(
            [np.eye(p, dtype=np.float64) / max(config.backbone_l2, 1e-4) for _ in range(num_arms)]
        )
        self._ridge_theta = np.zeros((num_arms, p), dtype=np.float64)

        # Periodic nonlinear LightGBM per-arm boosters (predict via C++ booster directly for <0.5 ms Hot Path)
        self._lgbm_boosters: list[Any | None] = [None] * num_arms
        self.refit_count = 0

    def update_ridge(self, phi: np.ndarray, actions: np.ndarray, rewards: np.ndarray) -> None:
        """Exact incremental sufficient-statistic update on confirmed firewalled data."""
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                pa = phi[m]
                self._ridge_lam[a] += pa.T @ pa
                self._ridge_b[a] += pa.T @ rewards[m]
                inv_a = np.linalg.inv(self._ridge_lam[a])
                self._ridge_inv[a] = inv_a
                self._ridge_theta[a] = inv_a @ self._ridge_b[a]

    def refit_nonlinear(
        self,
        X_raw: np.ndarray,
        phi_all: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
    ) -> None:
        """Fit regularized per-arm offline `LGBMRegressor` strictly on finalized firewalled history,
        promoting an arm's nonlinear booster ONLY when it beats Ridge on 2-fold OOS MSE!
        """
        if not self.config.use_offline_backbone or X_raw.shape[0] < self.config.backbone_min_rows:
            return
        p = phi_all.shape[1]
        reg_eye = np.eye(p, dtype=np.float64) * self.config.backbone_l2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for a in range(self.num_arms):
                m = actions == a
                n_a = int(np.sum(m))
                if n_a < self.config.backbone_min_arm_rows:
                    self._lgbm_boosters[a] = None
                    continue
                Xa = X_raw[m]
                pa = phi_all[m]
                ra = rewards[m]
                # 2-fold interleaved OOS comparison: LightGBM vs Ridge on exact same arm slice
                f0 = np.arange(0, n_a, 2)
                f1 = np.arange(1, n_a, 2)
                lgbm_oos = np.empty(n_a, dtype=np.float64)
                ridge_oos = np.empty(n_a, dtype=np.float64)
                for tr, va in ((f0, f1), (f1, f0)):
                    th_tr = np.linalg.solve(pa[tr].T @ pa[tr] + reg_eye, pa[tr].T @ ra[tr])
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
                if mse_lgbm < mse_ridge * 0.99:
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
                else:
                    self._lgbm_boosters[a] = None
        self.refit_count += 1

    def predict(self, X_raw: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(base_scores, base_epistemic_var)` both of shape `(N, A)`."""
        n = phi.shape[0]
        scores = phi @ self._ridge_theta.T  # (N, A) baseline fallback
        if self.config.use_offline_backbone:
            for a, booster in enumerate(self._lgbm_boosters):
                if booster is not None:
                    scores[:, a] = np.asarray(booster.predict(X_raw), dtype=np.float64)
        # Exact BLAS epistemic variance phi^T Lambda_anc^{-1} phi
        proj = np.matmul(phi[None, :, :], self._ridge_inv)  # (A, N, p)
        ep_var = np.maximum(np.sum(proj * phi[None, :, :], axis=2).T, 1e-8)
        return scores.reshape(n, self.num_arms), ep_var


class DelayCalibratedLinearResidual:
    """Fast online linear residual fitted on dynamic-base errors `e = r - f_base(x, a)`,
    combining:
    1. Exact closed-form discounted Ridge normal equations (O(d^2), zero horizon cap)
    2. BOCPD-gated WoLF bounded-influence outlier protection
    3. Row-count-normalized Lag-tau Empirical-Bayes shrinkage scalar `g_lag in [0, 1]`.
    """

    def __init__(self, num_arms: int, feature_dim: int, config: ProdConfig) -> None:
        self.num_arms = int(num_arms)
        self.feature_dim = int(feature_dim)
        self.config = config
        p = self.feature_dim + 1
        self._eye = np.eye(p, dtype=np.float64) * config.residual_l2
        self._eye[-1, -1] = max(config.residual_l2 * 0.25, 1e-4)

        self._lam = np.array([self._eye.copy() for _ in range(num_arms)])
        self._b = np.zeros((num_arms, p), dtype=np.float64)
        self._inv = np.array([np.linalg.inv(self._eye) for _ in range(num_arms)])
        self._delta = np.zeros((num_arms, p), dtype=np.float64)

        # Running innovation variance (scale-invariant WoLF normalizer!)
        self._sigma2_ema: float = 0.25
        self._sigma2_init: bool = False

        # Row-count-normalized Lag-tau James-Stein shrinkage state
        prior_w = float(config.gate_prior_weight)
        init_g = float(np.clip(config.gate_init, 0.0, 1.0))
        self._gate_cov_ema: float = init_g * 0.05 * prior_w
        self._gate_var_ema: float = 0.05 * prior_w
        self._gate_weight: float = prior_w
        self.g_lag: float = init_g if config.use_delay_gate else 1.0

    @property
    def delta_weights(self) -> np.ndarray:
        return self._delta

    def predict(self, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(raw_residual_scores, residual_epistemic_var)` of shape `(N, A)`."""
        scores = phi @ self._delta.T
        if self._sigma2_init:
            # Scale-invariant heavy-tail extrapolation guard (prevents linear blowup on extreme outliers)
            bound = 3.5 * float(np.sqrt(max(self._sigma2_ema, 1e-4)))
            scores = np.clip(scores, -bound, bound)
        proj = np.matmul(phi[None, :, :], self._inv)
        ep_var = np.maximum(np.sum(proj * phi[None, :, :], axis=2).T, 1e-8)
        return scores, ep_var

    def update_lag_gate(
        self,
        pred_base_chosen: np.ndarray,
        pred_fast_chosen: np.ndarray,
        rewards: np.ndarray,
    ) -> float:
        """Update Lag-tau Empirical-Bayes shrinkage scalar strictly from decision-time snapshots."""
        if not self.config.use_delay_gate:
            self.g_lag = 1.0
            return 1.0
        n = len(rewards)
        if n == 0:
            return self.g_lag
        e_obs = rewards - pred_base_chosen
        e_hat = pred_fast_chosen
        # Row-count-normalized exponential decay: invariant to batch size!
        rho = float(2.0 ** (-n / max(self.config.gate_halflife_rows, 10.0)))
        self._gate_cov_ema = rho * self._gate_cov_ema + float(np.sum(e_hat * e_obs))
        self._gate_var_ema = rho * self._gate_var_ema + float(np.sum(e_hat**2))
        self._gate_weight = rho * self._gate_weight + float(n)
        eps = 1e-4 * max(self._gate_weight, 1.0)
        self.g_lag = float(np.clip(self._gate_cov_ema / (self._gate_var_ema + eps), 0.0, 1.0))
        return self.g_lag

    def update_weights(
        self,
        phi: np.ndarray,
        actions: np.ndarray,
        e_targets: np.ndarray,
        shift_prob: float,
    ) -> None:
        """Closed-form discounted Ridge residual update with BOCPD-gated WoLF outlier weights."""
        n = phi.shape[0]
        if n == 0:
            return

        # Compute pre-update residual predictions & epistemic variance for scale-invariant WoLF
        idx = np.arange(n)
        pred_res, ep_var = self.predict(phi)
        innov = e_targets - pred_res[idx, actions]
        batch_mse = float(np.mean(innov**2))
        if not self._sigma2_init:
            self._sigma2_ema = max(batch_mse, 1e-4)
            self._sigma2_init = True
        else:
            rho_s = float(2.0 ** (-n / 200.0))
            self._sigma2_ema = max(rho_s * self._sigma2_ema + (1.0 - rho_s) * batch_mse, 1e-4)

        if self.config.use_wolf:
            pred_var = self._sigma2_ema + ep_var[idx, actions]
            z2 = (innov**2) / np.maximum(pred_var, 1e-6)
            w_raw = 1.0 / (1.0 + z2 / (max(self.config.wolf_c, 0.5) ** 2))
            # BOCPD-gated relaxation: genuine paradigm shifts bypass outlier damping
            p_sh = float(np.clip(shift_prob, 0.0, 1.0))
            wolf_w = (1.0 - p_sh) * w_raw + p_sh
        else:
            wolf_w = np.ones(n, dtype=np.float64)

        # Exact geometric batch decay anchored toward zero residual (i.e. toward Anchor!)
        g = float(np.clip(self.config.residual_decay, 0.9, 1.0))
        # Accelerate forgetting smoothly when BOCPD confirms a shift
        g_eff = g - (g - max(0.92, g - 0.05)) * float(np.clip(shift_prob, 0.0, 1.0))
        exps = np.arange(n - 1, -1, -1, dtype=np.float64)
        decay_w = np.power(g_eff, exps) * wolf_w
        gn = float(g_eff**n)

        self._lam = gn * self._lam + (1.0 - gn) * self._eye[None, :, :]
        self._b *= gn
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                pa = phi[m]
                wa = decay_w[m]
                self._lam[a] += (pa.T * wa[None, :]) @ pa
                self._b[a] += (pa.T * (wa * e_targets[m])[None, :]).sum(axis=1)
            inv_a = np.linalg.inv(self._lam[a])
            self._inv[a] = inv_a
            self._delta[a] = inv_a @ self._b[a]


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
        self.rng = np.random.default_rng(config.seed)

        self._scaler: _OnlineFeatureScaler | None = None
        self._backbone: OfflineLightGBMBackbone | None = None
        self._residual: DelayCalibratedLinearResidual | None = None
        self.bocpd = BOCPDMonitor(
            hazard=config.bocpd_hazard,
            max_run_length=config.bocpd_max_run_length,
        )
        self.delay_queue: NonDeadlockingDelayQueue[DecisionSnapshot] = NonDeadlockingDelayQueue()

        # Anti-Recency Firewall buffer (recent batches held before confirming into offline store)
        self._firewall_buf: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque()
        self._conf_X: list[np.ndarray] = []
        self._conf_a: list[np.ndarray] = []
        self._conf_r: list[np.ndarray] = []
        self._conf_rows: int = 0

        self._decision_count: int = 0
        self._warm_steps: int = 0
        self._confirmed_batches_since_refit: int = 0
        self.total_guardrail_interventions: int = 0
        self._arm_pulls: np.ndarray = np.zeros(self.num_arms, dtype=np.int64)
        self._r_count: int = 0
        self._r_mean: float = 0.0
        self._r_m2: float = 0.0

    def _reward_scale(self) -> float:
        """Noise-calibrated exploration scale: uses actual unexplained residual innovation std
        (matching exact Gaussian linear bandit theory: beta * sigma_noise * sqrt(phi^T A^{-1} phi))
        instead of raw target std so heavy-tailed high-R^2 baskets do not over-explore!
        """
        if self._residual is not None and self._residual._sigma2_init:
            return max(float(np.sqrt(self._residual._sigma2_ema)), 0.25)
        if self._r_count < 10:
            return 1.0
        std = float(np.sqrt(max(self._r_m2 / max(self._r_count - 1, 1), 0.0)))
        return max(std, 1e-2 * abs(self._r_mean), 0.5)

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

    def _build_mask(self, X: np.ndarray) -> ActionMask | None:
        if self.constraint_filter is None:
            return None
        return ActionMask(
            np.asarray(self.constraint_filter.get_mask(X, self.num_arms), dtype=np.bool_)
        )

    def select_actions(
        self,
        X: np.ndarray,
        t_decision: int | None = None,
        explain: bool = False,
    ) -> ProdDecisionBatch:
        """Hot Path: deterministic masked hierarchical UCB with optional plain-English
        additive explanations (`< 1.5 ms` per batch, `propensity == 1.0`).
        """
        t0 = time.perf_counter()
        X_arr = np.asarray(X, dtype=np.float64)
        n, d = X_arr.shape
        self._ensure_initialized(d)
        assert self._scaler is not None and self._backbone is not None and self._residual is not None

        t_dec = self._decision_count if t_decision is None else int(t_decision)
        self._decision_count += 1

        X_std = self._scaler.transform(X_arr, update_stats=True)
        phi = np.hstack([X_std, np.ones((n, 1), dtype=np.float64)])
        mask = self._build_mask(X_arr)

        base_scores, base_var = self._backbone.predict(X_arr, phi)
        if self.config.use_online_residual:
            raw_res, res_var = self._residual.predict(phi)
            g_lag = self._residual.g_lag if self.config.use_delay_gate else 1.0
            shift_delta = g_lag * raw_res
            pred_full = base_scores + shift_delta
            pred_std = np.sqrt(np.maximum(base_var + (g_lag**2) * res_var, 1e-8))
        else:
            raw_res = np.zeros_like(base_scores)
            g_lag = 0.0
            shift_delta = np.zeros_like(base_scores)
            pred_full = base_scores.copy()
            pred_std = np.sqrt(np.maximum(base_var, 1e-8))

        # Scale-invariant deterministic UCB bonus + cold-start round-robin for unpulled valid arms
        r_scale = self._reward_scale()
        ucb_scores = pred_full + float(self.config.ucb_beta) * r_scale * pred_std
        unpulled = self._arm_pulls < 5
        if np.any(unpulled):
            # Prioritize under-explored arms deterministically across batch rows during initial warmup
            cold_bonus = np.where(unpulled, 1e6 * r_scale, 0.0)
            ucb_scores = ucb_scores + cold_bonus[None, :]
            # Deterministic row-level round-robin tie-breaker across unpulled arms
            rr = (np.arange(n)[:, None] + np.arange(self.num_arms)[None, :]) % self.num_arms
            ucb_scores = ucb_scores + np.where(unpulled[None, :], 1e-3 * r_scale * (rr == 0), 0.0)

        unconstrained = np.argmax(ucb_scores, axis=1).astype(np.int64)
        if mask is not None:
            masked_ucb = np.where(mask.valid_mask, ucb_scores, -np.inf)
            actions = np.argmax(masked_ucb, axis=1).astype(np.int64)
            intervened_mask = actions != unconstrained
            interventions = int(np.sum(intervened_mask))
        else:
            actions = unconstrained
            intervened_mask = np.zeros(n, dtype=np.bool_)
            interventions = 0
        self.total_guardrail_interventions += interventions
        # Track scheduled pulls immediately so delayed feedback does not stall warmup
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
                    contribs = g_lag * X_std[i] * delta_w[a_i, :-1]
                    top_idx = np.argsort(np.abs(contribs))[::-1][:3]
                    drivers = tuple((self._feature_name(int(j)), float(contribs[j])) for j in top_idx)
                else:
                    drivers = ()
                explanations.append(
                    DecisionExplanation(
                        t_decision=t_dec,
                        chosen_arm=a_i,
                        chosen_arm_name=self._arm_name(a_i),
                        base_score=float(base_scores[i, a_i]),
                        recent_shift_delta=float(shift_delta[i, a_i]),
                        predicted_value=float(pred_full[i, a_i]),
                        delay_confidence=float(g_lag),
                        top_shift_drivers=drivers,
                        guardrail_applied=bool(intervened_mask[i]),
                        guardrail_reason=reason if intervened_mask[i] else None,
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
        )

    def observe_feedback(self, batch: ProdDecisionBatch, rewards: np.ndarray) -> int:
        """Queue matured feedback keyed by `t_decision` and ingest in strict ascending order
        without deadlocking on dropped or missing decision IDs.
        """
        r_arr = np.asarray(rewards, dtype=np.float64).reshape(batch.snapshot.X.shape[0])
        self.delay_queue.push(batch.t_decision, batch.snapshot, r_arr)
        ready = self.delay_queue.pop_ready()
        for _, snap, rew in ready:
            self._ingest_snapshot(snap, rew)
        return len(ready)

    def flush_pending(self) -> int:
        """Flush any queued feedback in ascending `t_decision` order."""
        ready = self.delay_queue.flush()
        for _, snap, rew in ready:
            self._ingest_snapshot(snap, rew)
        return len(ready)

    def _ingest_snapshot(self, snap: DecisionSnapshot, rewards: np.ndarray) -> None:
        assert self._scaler is not None and self._backbone is not None and self._residual is not None
        self._warm_steps += 1
        X = snap.X
        a = snap.actions
        n = X.shape[0]
        idx = np.arange(n)
        self._update_reward_stats(rewards)

        X_std = self._scaler.transform(X, update_stats=False)
        phi = np.hstack([X_std, np.ones((n, 1), dtype=np.float64)])

        # 1. Update Lag-tau empirical-Bayes gate strictly from decision-time snapshots
        if self.config.use_online_residual:
            self._residual.update_lag_gate(snap.pred_base, snap.pred_fast, rewards)

        # 2. Update truncated O(R_max) BOCPD on base-model error magnitude
        base_now, _ = self._backbone.predict(X, phi)
        e_dynamic = rewards - base_now[idx, a]
        bocpd_state = self.bocpd.update(float(np.mean(e_dynamic**2)))

        # 3. Update Online Delay-Calibrated Linear Residual against CURRENT dynamic base
        if self.config.use_online_residual:
            self._residual.update_weights(phi, a, e_dynamic, shift_prob=bocpd_state.changepoint_prob)

        # 4. Anti-Recency Firewall: bootstrap Anchor on batch 0 (so base != 0.0),
        # then hold all subsequent recent batches behind the firewall lag buffer!
        firewall_active = (
            self.config.use_firewall
            and self.config.firewall_lag_batches > 0
            and self._conf_rows > 0
        )
        if firewall_active:
            self._firewall_buf.append((X, phi, a, rewards))
            while len(self._firewall_buf) > self.config.firewall_lag_batches:
                Xf, phif, af, rf = self._firewall_buf.popleft()
                self._confirm_into_backbone(Xf, phif, af, rf)
        else:
            self._confirm_into_backbone(X, phi, a, rewards)

    def _confirm_into_backbone(
        self,
        X: np.ndarray,
        phi: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
    ) -> None:
        assert self._backbone is not None
        self._backbone.update_ridge(phi, actions, rewards)
        self._conf_X.append(X)
        self._conf_a.append(actions)
        self._conf_r.append(rewards)
        self._conf_rows += X.shape[0]
        self._confirmed_batches_since_refit += 1

        # Trim oldest blocks if exceeding memory cap
        while self._conf_rows > self.config.backbone_max_rows and len(self._conf_X) > 1:
            dropped = self._conf_X.pop(0)
            self._conf_a.pop(0)
            self._conf_r.pop(0)
            self._conf_rows -= dropped.shape[0]

        # Periodic offline LightGBM refit once confirmed history crosses warmup threshold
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
            assert self._scaler is not None
            X_all_std = self._scaler.transform(X_all, update_stats=False)
            phi_all = np.hstack([X_all_std, np.ones((X_all_std.shape[0], 1), dtype=np.float64)])
            self._backbone.refit_nonlinear(X_all, phi_all, a_all, r_all)
            self._confirmed_batches_since_refit = 0

    @property
    def delay_confidence(self) -> float:
        return 0.0 if self._residual is None else self._residual.g_lag

    @property
    def backbone_refits(self) -> int:
        return 0 if self._backbone is None else self._backbone.refit_count
