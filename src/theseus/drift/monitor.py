"""Truncated O(R_max) BOCPD (with bounded-denominator online variance),
CovariateShiftDetector (with reset()), and Model-Agnostic 2-Fold Cross-Fitted
Bidirectional Transfer Conflict (OOS on BOTH D_old and D_new).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln

from theseus.core.math_utils import LinearGLMModel, fit_glm_map, per_sample_loss
from theseus.core.types import TaskSpec


@dataclass(frozen=True)
class BOCPDState:
    """Output summary from a single BOCPD observation update."""

    changepoint_prob: float  # posterior mass in short run lengths r_t <= short_horizon
    p_r0: float  # exact posterior P(r_t = 0)
    expected_run_length: float
    map_run_length: int


class BOCPDMonitor:
    """Exact Adams & MacKay (2007) Student-t Normal-Inverse-Gamma BOCPD truncated
    strictly to `max_run_length` (O(R_max) per step).
    """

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
        if not (0.0 < hazard < 1.0):
            raise ValueError("hazard must be in (0, 1)")
        if max_run_length < 10:
            raise ValueError("max_run_length must be >= 10")
        self.hazard = float(hazard)
        self.max_run_length = int(max_run_length)
        self.short_horizon = int(short_horizon)
        self.mu0 = float(mu0)
        self.kappa0 = float(kappa0)
        self.alpha0 = float(alpha0)
        self.beta0 = float(beta0)
        self.ema_window = max(int(ema_window), 20)

        self._n_obs = 0
        self._running_mean = 0.0
        self._running_var = 0.25
        self._welford_m2 = 0.0
        self.reset()

    def reset(self) -> None:
        self._probs = np.array([1.0], dtype=np.float64)
        self._mu = np.array([self.mu0], dtype=np.float64)
        self._kappa = np.array([self.kappa0], dtype=np.float64)
        self._alpha = np.array([self.alpha0], dtype=np.float64)
        self._beta = np.array([self.beta0], dtype=np.float64)
        self._n_obs = 0
        self._running_mean = 0.0
        self._running_var = 0.25
        self._welford_m2 = 0.0

    @property
    def active_length(self) -> int:
        return int(len(self._probs))

    @property
    def run_length_posterior(self) -> np.ndarray:
        return self._probs.copy()

    @property
    def estimated_std(self) -> float:
        """Current smooth, non-collapsing standardizer scale estimate."""
        return float(max(np.sqrt(max(self._running_var, 0.0)), 0.05))

    def _student_t_pdf(self, x: float) -> np.ndarray:
        df = 2.0 * self._alpha
        scale_sq = self._beta * (self._kappa + 1.0) / (self._alpha * self._kappa)
        scale_sq = np.maximum(scale_sq, 1e-8)
        z_sq = ((x - self._mu) ** 2) / (df * scale_sq)
        log_pdf = (
            gammaln(0.5 * (df + 1.0))
            - gammaln(0.5 * df)
            - 0.5 * np.log(df * np.pi * scale_sq)
            - 0.5 * (df + 1.0) * np.log1p(z_sq)
        )
        log_pdf = log_pdf - np.max(log_pdf)
        return np.exp(log_pdf)

    def update(self, raw_value: float) -> BOCPDState:
        """Ingest one scalar loss/surprise observation in O(R_max) time."""
        # Smooth empirical-Bayes standardization with zero step-5 discontinuity and zero 1/sqrt(t) collapse
        if self._n_obs == 0:
            val = 0.0
        else:
            std_est = self.estimated_std
            val = float(np.clip((raw_value - self._running_mean) / std_est, -8.0, 8.0))

        pred_probs = self._student_t_pdf(val)
        growth = self._probs * pred_probs * (1.0 - self.hazard)
        cp_mass = float(np.sum(self._probs * pred_probs) * self.hazard)

        new_probs = np.empty(len(self._probs) + 1, dtype=np.float64)
        new_probs[0] = cp_mass
        new_probs[1:] = growth
        total = float(np.sum(new_probs))
        if total <= 1e-18 or not np.isfinite(total):
            new_probs = np.zeros_like(new_probs)
            new_probs[0] = 1.0
        else:
            new_probs /= total

        kappa_new = self._kappa + 1.0
        mu_new = (self._kappa * self._mu + val) / kappa_new
        alpha_new = self._alpha + 0.5
        beta_new = self._beta + 0.5 * (self._kappa * ((val - self._mu) ** 2)) / kappa_new

        full_mu = np.concatenate([[self.mu0], mu_new])
        full_kappa = np.concatenate([[self.kappa0], kappa_new])
        full_alpha = np.concatenate([[self.alpha0], alpha_new])
        full_beta = np.concatenate([[self.beta0], beta_new])

        cap = self.max_run_length + 1
        if len(new_probs) > cap:
            tail_mass = float(np.sum(new_probs[cap - 1 :]))
            new_probs = new_probs[:cap]
            new_probs[-1] = tail_mass
            full_mu = full_mu[:cap]
            full_kappa = full_kappa[:cap]
            full_alpha = full_alpha[:cap]
            full_beta = full_beta[:cap]

        self._probs = new_probs
        self._mu = full_mu
        self._kappa = full_kappa
        self._alpha = full_alpha
        self._beta = full_beta

        # Exact Welford during warmup (1..ema_window), then true bounded EMA variance (no 1/sqrt(t) collapse!)
        self._n_obs += 1
        if self._n_obs <= self.ema_window:
            delta = raw_value - self._running_mean
            self._running_mean += delta / self._n_obs
            delta2 = raw_value - self._running_mean
            self._welford_m2 += delta * delta2
            # Smooth Bayesian shrinkage toward weak prior variance (df=3) during initial 1..10 steps
            prior_df = 3.0
            prior_var = 0.25
            self._running_var = (prior_df * prior_var + self._welford_m2) / (
                prior_df + max(self._n_obs - 1, 0)
            )
        else:
            alpha_ema = 1.0 / self.ema_window
            delta = raw_value - self._running_mean
            self._running_mean += alpha_ema * delta
            self._running_var = (1.0 - alpha_ema) * self._running_var + alpha_ema * (delta**2)

        run_lengths = np.arange(len(self._probs), dtype=np.float64)
        exp_rl = float(np.sum(run_lengths * self._probs))
        map_rl = int(np.argmax(self._probs))
        short_end = min(self.short_horizon + 1, len(self._probs))
        cp_short = float(np.sum(self._probs[:short_end]))
        return BOCPDState(
            changepoint_prob=cp_short,
            p_r0=float(self._probs[0]),
            expected_run_length=exp_rl,
            map_run_length=map_rl,
        )


class CovariateShiftDetector:
    """Fast streaming covariate shift detector (standardized mean/variance divergence)
    giving proactive early warning on P(X) drift before labels mature.
    """

    def __init__(self, ref_alpha: float = 0.02) -> None:
        self.ref_alpha = float(ref_alpha)
        self._initialized = False
        self._ref_mean: np.ndarray | None = None
        self._ref_var: np.ndarray | None = None

    def reset(self) -> None:
        self._initialized = False
        self._ref_mean = None
        self._ref_var = None

    def score_and_update(self, X_batch: np.ndarray) -> float:
        """Return non-negative standardized covariate shift score (RMS KL proxy)."""
        X_arr = np.asarray(X_batch, dtype=np.float64)
        if X_arr.shape[0] == 0:
            return 0.0
        b_mean = np.mean(X_arr, axis=0)
        b_var = np.var(X_arr, axis=0) + 1e-4

        if (
            not self._initialized
            or self._ref_mean is None
            or self._ref_var is None
            or self._ref_mean.shape != b_mean.shape
        ):
            self._ref_mean = b_mean.copy()
            self._ref_var = b_var.copy()
            self._initialized = True
            return 0.0

        mean_z = ((b_mean - self._ref_mean) ** 2) / np.maximum(self._ref_var, 1e-4)
        var_ratio = np.clip(b_var / np.maximum(self._ref_var, 1e-4), 0.1, 10.0)
        kl_per_feat = 0.5 * (mean_z + var_ratio - 1.0 - np.log(var_ratio))
        score = float(np.sqrt(max(float(np.mean(kl_per_feat)), 0.0)))

        a = self.ref_alpha
        self._ref_mean = (1.0 - a) * self._ref_mean + a * b_mean
        self._ref_var = (1.0 - a) * self._ref_var + a * b_var
        return score


@dataclass(frozen=True)
class TransferConflictResult:
    """Outcome of Model-Agnostic Cross-Fitted Bidirectional Transfer Conflict test."""

    triggered: bool
    old_degradation: float
    new_improvement: float
    conflict_score: float
    new_oos_loss: float = float("inf")


class BidirectionalTransferConflict:
    """Model-agnostic structural contradiction detector with 2-fold OOS cross-fitting.

    Eliminates in-sample p/n optimism bias on BOTH D_new and small D_old slices,
    and scales thresholds relative to baseline loss scale for regression compatibility.
    """

    def __init__(self, tau: float = 0.08, z_threshold: float = 1.645, l2: float = 1.0) -> None:
        self.tau = float(tau)
        self.z_threshold = float(z_threshold)
        self.l2 = float(l2)

    def evaluate(
        self,
        old_X: np.ndarray,
        old_y: np.ndarray,
        new_X: np.ndarray,
        new_y: np.ndarray,
        old_model: LinearGLMModel,
        new_model: LinearGLMModel,
        task_spec: TaskSpec,
    ) -> TransferConflictResult:
        n_old = old_X.shape[0]
        n_new = new_X.shape[0]
        if n_old < 16 or n_new < 16:
            return TransferConflictResult(False, 0.0, 0.0, 0.0)

        # Direction 1 (OOS on old_X: cross-fit old_model when n_old < 160 to remove in-sample optimism)
        if n_old < 160:
            o_a = np.arange(0, n_old, 2)
            o_b = np.arange(1, n_old, 2)
            mo_a = fit_glm_map(old_X[o_a], old_y[o_a], task_spec, l2=self.l2)
            mo_b = fit_glm_map(old_X[o_b], old_y[o_b], task_spec, l2=self.l2)
            loss_old_by_old = np.empty(n_old, dtype=np.float64)
            loss_old_by_old[o_b] = per_sample_loss(mo_a.predict(old_X[o_b])[0], old_y[o_b], task_spec)
            loss_old_by_old[o_a] = per_sample_loss(mo_b.predict(old_X[o_a])[0], old_y[o_a], task_spec)
        else:
            loss_old_by_old = per_sample_loss(old_model.predict(old_X)[0], old_y, task_spec)

        loss_old_by_new = per_sample_loss(new_model.predict(old_X)[0], old_y, task_spec)
        deg_vec = loss_old_by_new - loss_old_by_old

        # Direction 2 (strictly OOS via 2-fold interleaved cross-fitting on D_new)
        idx_a = np.arange(0, n_new, 2)
        idx_b = np.arange(1, n_new, 2)
        m_a = fit_glm_map(new_X[idx_a], new_y[idx_a], task_spec, l2=self.l2)
        m_b = fit_glm_map(new_X[idx_b], new_y[idx_b], task_spec, l2=self.l2)

        loss_new_oos = np.empty(n_new, dtype=np.float64)
        loss_new_oos[idx_b] = per_sample_loss(m_a.predict(new_X[idx_b])[0], new_y[idx_b], task_spec)
        loss_new_oos[idx_a] = per_sample_loss(m_b.predict(new_X[idx_a])[0], new_y[idx_a], task_spec)

        loss_new_by_old = per_sample_loss(old_model.predict(new_X)[0], new_y, task_spec)
        imp_vec = loss_new_by_old - loss_new_oos

        mean_deg = float(np.mean(deg_vec))
        se_deg = float(np.std(deg_vec, ddof=1) / np.sqrt(n_old))
        mean_imp = float(np.mean(imp_vec))
        se_imp = float(np.std(imp_vec, ddof=1) / np.sqrt(n_new))

        # Scale-aware tau for arbitrary regression target scales (unit-preserving for classification)
        base_scale = 1.0 if task_spec.is_classification else max(float(np.mean(loss_old_by_old)), 1.0)
        eff_tau = self.tau * base_scale

        old_sig = (mean_deg > eff_tau) and (mean_deg - self.z_threshold * se_deg > 0.0)
        new_sig = (mean_imp > eff_tau) and (mean_imp - self.z_threshold * se_imp > 0.0)
        conflict_score = float(min(max(mean_deg, 0.0), max(mean_imp, 0.0)))
        return TransferConflictResult(
            triggered=bool(old_sig and new_sig),
            old_degradation=mean_deg,
            new_improvement=mean_imp,
            conflict_score=conflict_score,
            new_oos_loss=float(np.mean(loss_new_oos)),
        )
