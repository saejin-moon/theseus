"""Streaming non-stationarity monitors: BOCPD, Covariate Shift, and Transfer Conflict."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import special as sp_special

from theseus.core.math import (
    ContextualArmModel,
    LinearGLMModel,
    fit_contextual_arm_model,
    fit_glm_map,
    per_sample_loss,
)
from theseus.core.types import (
    FloatArray,
    IntArray,
    TaskSpec,
    ensure_finite_scalar,
    ensure_positive_scalar,
    safe_se,
    validate_1d_float,
    validate_2d_float,
    validate_actions,
)


@dataclass(frozen=True)
class BOCPDState:
    """Output summary from a single BOCPD observation update."""

    changepoint_prob: float
    p_r0: float
    expected_run_length: float
    map_run_length: int


class BOCPDMonitor:
    """Truncated O(R_max) Adams & MacKay (2007) Student-t Normal-Inverse-Gamma BOCPD."""

    hazard: float
    max_run_length: int
    short_horizon: int

    def __init__(
        self,
        hazard: float = 1.0 / 60.0,
        max_run_length: int = 250,
        short_horizon: int = 3,
        mu0: float = 0.0,
        kappa0: float = 0.5,
        alpha0: float = 2.0,
        beta0: float = 0.5,
        ema_window: int = 100,
    ) -> None:
        h = ensure_positive_scalar(hazard, name="hazard")
        if h >= 1.0:
            raise ValueError(f"hazard must be in (0, 1), got {h}")
        if max_run_length < 1:
            raise ValueError(f"max_run_length must be >= 1, got {max_run_length}")
        if short_horizon < 1:
            raise ValueError(f"short_horizon must be >= 1, got {short_horizon}")
        if ema_window < 1:
            raise ValueError(f"ema_window must be >= 1, got {ema_window}")
        self.hazard = h
        self.max_run_length = int(max_run_length)
        self.short_horizon = int(short_horizon)
        self._mu0 = ensure_finite_scalar(mu0, name="mu0")
        self._kappa0 = ensure_positive_scalar(kappa0, name="kappa0")
        self._alpha0 = ensure_positive_scalar(alpha0, name="alpha0")
        self._beta0 = ensure_positive_scalar(beta0, name="beta0")
        self._ema_window = int(ema_window)
        self._ema_alpha = 1.0 / float(ema_window)
        self.reset()

    def reset(self) -> None:
        self._probs = np.array([1.0], dtype=np.float64)
        self._mu = np.array([self._mu0], dtype=np.float64)
        self._kappa = np.array([self._kappa0], dtype=np.float64)
        self._alpha = np.array([self._alpha0], dtype=np.float64)
        self._beta = np.array([self._beta0], dtype=np.float64)
        self._ema_mean = 0.0
        self._ema_var = 0.25
        self._n_obs = 0

    @property
    def active_length(self) -> int:
        return int(self._probs.shape[0])

    @property
    def run_length_posterior(self) -> FloatArray:
        return self._probs.copy()

    @property
    def estimated_std(self) -> float:
        return max(math.sqrt(max(self._ema_var, 0.0)), 0.05)

    def update(self, raw_value: float) -> BOCPDState:
        val = ensure_finite_scalar(raw_value, name="raw_value")
        if self._n_obs == 0:
            z = 0.0
            new_mean = val
            new_var = 0.25
        else:
            std = self.estimated_std
            z = float(np.clip((val - self._ema_mean) / std, -8.0, 8.0))
            a = 1.0 / float(self._n_obs + 3) if self._n_obs < self._ema_window else self._ema_alpha
            new_mean = (1.0 - a) * self._ema_mean + a * val
            diff = val - new_mean
            new_var = max((1.0 - a) * self._ema_var + a * (diff * diff), 0.05 * 0.05)

        df = 2.0 * self._alpha
        scale_sq = self._beta * (self._kappa + 1.0) / (self._alpha * self._kappa)
        log_c = (
            sp_special.gammaln(0.5 * (df + 1.0))
            - sp_special.gammaln(0.5 * df)
            - 0.5 * np.log(df * math.pi * scale_sq)
        )
        log_pred = log_c - 0.5 * (df + 1.0) * np.log1p(((z - self._mu) ** 2) / (df * scale_sq))
        pred_probs = np.exp(log_pred)

        unnorm_joint = self._probs * pred_probs
        growth = unnorm_joint * (1.0 - self.hazard)
        cp_mass = float(np.sum(unnorm_joint)) * self.hazard

        cap = self.max_run_length + 1
        cur_len = self._probs.shape[0]
        next_len = min(cur_len + 1, cap)
        new_probs = np.empty(next_len, dtype=np.float64)
        new_probs[0] = cp_mass
        if cur_len < cap:
            new_probs[1:] = growth
        else:
            new_probs[1:-1] = growth[:-2]
            new_probs[-1] = growth[-2] + growth[-1]

        total = float(np.sum(new_probs))
        if total <= 1e-300 or not math.isfinite(total):
            new_probs = np.zeros(1, dtype=np.float64)
            new_probs[0] = 1.0
            next_len = 1
        else:
            new_probs /= total

        kappa_u = self._kappa + 1.0
        alpha_u = self._alpha + 0.5
        mu_u = (self._kappa * self._mu + z) / kappa_u
        beta_u = self._beta + 0.5 * (self._kappa * ((z - self._mu) ** 2) / kappa_u)

        keep = next_len - 1
        self._probs = new_probs
        self._mu = np.concatenate(([self._mu0], mu_u[:keep]))
        self._kappa = np.concatenate(([self._kappa0], kappa_u[:keep]))
        self._alpha = np.concatenate(([self._alpha0], alpha_u[:keep]))
        self._beta = np.concatenate(([self._beta0], beta_u[:keep]))
        self._ema_mean = new_mean
        self._ema_var = new_var
        self._n_obs += 1

        p_r0 = float(self._probs[0])
        cp_prob = float(np.sum(self._probs[: min(self.short_horizon + 1, next_len)]))
        cp_prob = min(max(cp_prob, 0.0), 1.0)
        erl = float(np.sum(np.arange(next_len, dtype=np.float64) * self._probs))
        map_rl = int(np.argmax(self._probs))
        return BOCPDState(
            changepoint_prob=cp_prob,
            p_r0=p_r0,
            expected_run_length=erl,
            map_run_length=map_rl,
        )


class CovariateShiftDetector:
    """Streaming covariate shift detector (standardized RMS KL divergence proxy)."""

    ref_alpha: float

    def __init__(self, ref_alpha: float = 0.02) -> None:
        a = ensure_positive_scalar(ref_alpha, name="ref_alpha")
        if a > 1.0:
            raise ValueError(f"ref_alpha must be <= 1.0, got {a}")
        self.ref_alpha = a
        self._ref_mean: FloatArray | None = None
        self._ref_var: FloatArray | None = None

    def reset(self) -> None:
        self._ref_mean = None
        self._ref_var = None

    def score_and_update(self, X_batch: FloatArray) -> float:
        X = validate_2d_float(X_batch, name="X_batch", allow_1d=True)
        if X.shape[0] == 0:
            return 0.0
        b_mean = np.mean(X, axis=0)
        b_var = np.maximum(np.var(X, axis=0), 1e-4)
        if self._ref_mean is None or self._ref_var is None:
            self._ref_mean = b_mean.copy()
            self._ref_var = b_var.copy()
            return 0.0
        if b_mean.shape != self._ref_mean.shape:
            raise ValueError(
                f"X_batch dim {b_mean.shape[0]} != expected dim {self._ref_mean.shape[0]}"
            )
        ratio = b_var / self._ref_var
        kl = 0.5 * (ratio + ((b_mean - self._ref_mean) ** 2) / self._ref_var - 1.0 - np.log(ratio))
        kl = np.maximum(kl, 0.0)
        score = float(math.sqrt(float(np.mean(kl))))
        a = self.ref_alpha
        self._ref_mean = (1.0 - a) * self._ref_mean + a * b_mean
        self._ref_var = np.maximum((1.0 - a) * self._ref_var + a * b_var, 1e-4)
        return score


@dataclass(frozen=True)
class TransferConflictResult:
    """Outcome of Model-Agnostic Cross-Fitted Bidirectional Transfer Conflict test."""

    triggered: bool
    old_degradation: float
    new_improvement: float
    conflict_score: float
    new_oos_loss: float = float("inf")


def _two_fold_split_indices(n: int) -> tuple[IntArray, IntArray]:
    idx = np.arange(n, dtype=np.int64)
    return idx[0::2], idx[1::2]


def _evaluate_conflict_from_losses(
    old_loss_by_old: FloatArray,
    old_loss_by_new: FloatArray,
    new_loss_by_old: FloatArray,
    new_loss_by_new: FloatArray,
    tau: float,
    z_threshold: float,
) -> TransferConflictResult:
    deg_vec = old_loss_by_new - old_loss_by_old
    imp_vec = new_loss_by_old - new_loss_by_new
    old_deg = float(np.mean(deg_vec))
    new_imp = float(np.mean(imp_vec))
    z_old = old_deg / max(safe_se(deg_vec), 1e-12)
    z_new = new_imp / max(safe_se(imp_vec), 1e-12)
    triggered = bool(old_deg > tau and new_imp > tau and z_old > z_threshold and z_new > z_threshold)
    conflict_score = float(min(old_deg, new_imp))
    new_oos_loss = float(np.mean(new_loss_by_new))
    return TransferConflictResult(
        triggered=triggered,
        old_degradation=old_deg,
        new_improvement=new_imp,
        conflict_score=conflict_score,
        new_oos_loss=new_oos_loss,
    )


class BidirectionalTransferConflict:
    """Model-agnostic structural contradiction detector with 2-fold OOS cross-fitting."""

    tau: float
    z_threshold: float
    l2: float

    def __init__(
        self, tau: float = 0.08, z_threshold: float = 1.645, l2: float = 1.0
    ) -> None:
        self.tau = ensure_finite_scalar(tau, name="tau")
        self.z_threshold = ensure_finite_scalar(z_threshold, name="z_threshold")
        self.l2 = ensure_positive_scalar(l2, name="l2")

    def evaluate(
        self,
        old_X: FloatArray,
        old_y: np.ndarray,
        new_X: FloatArray,
        new_y: np.ndarray,
        old_model: LinearGLMModel,
        new_model: LinearGLMModel,
        task_spec: TaskSpec,
    ) -> TransferConflictResult:
        Xo = validate_2d_float(old_X, name="old_X")
        Xn = validate_2d_float(new_X, name="new_X", expected_cols=Xo.shape[1])
        if Xo.shape[0] < 4 or Xn.shape[0] < 4:
            return TransferConflictResult(
                triggered=False,
                old_degradation=0.0,
                new_improvement=0.0,
                conflict_score=0.0,
                new_oos_loss=float("inf"),
            )

        yo = np.asarray(old_y)
        yn = np.asarray(new_y)
        if yo.shape[0] != Xo.shape[0] or yn.shape[0] != Xn.shape[0]:
            raise ValueError("Target lengths must match feature row counts")

        def _cross_fit_losses(X_d: FloatArray, y_d: np.ndarray) -> FloatArray:
            n_d = X_d.shape[0]
            f0, f1 = _two_fold_split_indices(n_d)
            oos = np.empty(n_d, dtype=np.float64)
            m0 = fit_glm_map(X_d[f0], y_d[f0], task_spec, l2=self.l2)
            m1 = fit_glm_map(X_d[f1], y_d[f1], task_spec, l2=self.l2)
            s1, _ = m0.predict(X_d[f1], temper=True)
            s0, _ = m1.predict(X_d[f0], temper=True)
            oos[f1] = per_sample_loss(s1, y_d[f1], task_spec)
            oos[f0] = per_sample_loss(s0, y_d[f0], task_spec)
            return oos

        old_oos = _cross_fit_losses(Xo, yo)
        new_oos = _cross_fit_losses(Xn, yn)
        s_old_by_new, _ = new_model.predict(Xo, temper=True)
        s_new_by_old, _ = old_model.predict(Xn, temper=True)
        old_by_new = per_sample_loss(s_old_by_new, yo, task_spec)
        new_by_old = per_sample_loss(s_new_by_old, yn, task_spec)
        return _evaluate_conflict_from_losses(
            old_oos, old_by_new, new_by_old, new_oos, self.tau, self.z_threshold
        )


def bandit_bidirectional_transfer_conflict(
    old_X: FloatArray,
    old_a: IntArray,
    old_r: FloatArray,
    new_X: FloatArray,
    new_a: IntArray,
    new_r: FloatArray,
    old_model: ContextualArmModel,
    new_model: ContextualArmModel,
    num_arms: int,
    tau: float = 0.012,
    z_threshold: float = 1.645,
    l2: float = 1.2,
) -> TransferConflictResult:
    """2-fold OOS cross-fitted bidirectional transfer conflict test for bandit rewards."""
    Xo = validate_2d_float(old_X, name="old_X")
    Xn = validate_2d_float(new_X, name="new_X", expected_cols=Xo.shape[1])
    ao = validate_actions(old_a, Xo.shape[0], num_arms, name="old_a")
    an = validate_actions(new_a, Xn.shape[0], num_arms, name="new_a")
    ro = validate_1d_float(old_r, expected_len=Xo.shape[0], name="old_r")
    rn = validate_1d_float(new_r, expected_len=Xn.shape[0], name="new_r")
    if Xo.shape[0] < 4 or Xn.shape[0] < 4:
        return TransferConflictResult(
            triggered=False,
            old_degradation=0.0,
            new_improvement=0.0,
            conflict_score=0.0,
            new_oos_loss=float("inf"),
        )

    l2_v = ensure_positive_scalar(l2, name="l2")

    def _chosen_mse(model: ContextualArmModel, X_d: FloatArray, a_d: IntArray, r_d: FloatArray) -> FloatArray:
        pred, _ = model.predict(X_d)
        chosen = pred[np.arange(X_d.shape[0]), a_d]
        return (chosen - r_d) ** 2

    def _cross_fit_bandit(
        X_d: FloatArray, a_d: IntArray, r_d: FloatArray
    ) -> FloatArray:
        n_d = X_d.shape[0]
        f0, f1 = _two_fold_split_indices(n_d)
        oos = np.empty(n_d, dtype=np.float64)
        m0 = fit_contextual_arm_model(X_d[f0], a_d[f0], r_d[f0], num_arms=num_arms, l2=l2_v)
        m1 = fit_contextual_arm_model(X_d[f1], a_d[f1], r_d[f1], num_arms=num_arms, l2=l2_v)
        oos[f1] = _chosen_mse(m0, X_d[f1], a_d[f1], r_d[f1])
        oos[f0] = _chosen_mse(m1, X_d[f0], a_d[f0], r_d[f0])
        return oos

    old_oos = _cross_fit_bandit(Xo, ao, ro)
    new_oos = _cross_fit_bandit(Xn, an, rn)
    old_by_new = _chosen_mse(new_model, Xo, ao, ro)
    new_by_old = _chosen_mse(old_model, Xn, an, rn)
    return _evaluate_conflict_from_losses(
        old_oos, old_by_new, new_by_old, new_oos, tau, z_threshold
    )
