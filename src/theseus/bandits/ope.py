"""Pure-NumPy Counterfactual Off-Policy Evaluation (OPE) estimators (zero obp dependency):
- IPS (Inverse Propensity Scoring)
- SNIPS (Self-Normalized IPS)
- DM (Direct Method)
- DR (Doubly Robust)
- Switch-DR (Wang, Agarwal & Dudik, ICML 2017) with Effective Sample Size (ESS) tracking.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OPEResult:
    """Counterfactual policy value estimate and diagnostics."""

    value: float
    se: float
    ess: float
    switch_fraction: float


def _importance_weights(
    pi_eval: np.ndarray,
    actions: np.ndarray,
    propensities: np.ndarray,
) -> np.ndarray:
    n = len(actions)
    idx = np.arange(n)
    p_e = np.asarray(pi_eval, dtype=np.float64)[idx, actions]
    p_log = np.maximum(np.asarray(propensities, dtype=np.float64).reshape(n), 1e-12)
    return p_e / p_log


def effective_sample_size(weights: np.ndarray) -> float:
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    denom = float(np.sum(w**2))
    if denom <= 1e-15:
        return 0.0
    return float((np.sum(w) ** 2) / denom)


def ips_estimate(
    pi_eval: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    propensities: np.ndarray,
) -> OPEResult:
    """Unbiased Inverse Propensity Scoring estimator."""
    w = _importance_weights(pi_eval, actions, propensities)
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    vals = w * r
    n = len(vals)
    se = float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return OPEResult(
        value=float(np.mean(vals)) if n > 0 else 0.0,
        se=se,
        ess=effective_sample_size(w),
        switch_fraction=0.0,
    )


def snips_estimate(
    pi_eval: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    propensities: np.ndarray,
) -> OPEResult:
    """Self-Normalized Inverse Propensity Scoring estimator."""
    w = _importance_weights(pi_eval, actions, propensities)
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    w_sum = float(np.sum(w))
    n = len(r)
    if n == 0 or w_sum <= 1e-15:
        return OPEResult(0.0, 0.0, 0.0, 0.0)
    v_hat = float(np.sum(w * r) / w_sum)
    se = float(np.sqrt(np.sum((w**2) * ((r - v_hat) ** 2))) / w_sum)
    return OPEResult(value=v_hat, se=se, ess=effective_sample_size(w), switch_fraction=0.0)


def dm_estimate(pi_eval: np.ndarray, q_hat: np.ndarray) -> OPEResult:
    """Direct Method estimator: mean_i sum_a pi_e(a | x_i) * q_hat(x_i, a)."""
    vals = np.sum(np.asarray(pi_eval, dtype=np.float64) * np.asarray(q_hat, dtype=np.float64), axis=1)
    n = len(vals)
    se = float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return OPEResult(value=float(np.mean(vals)) if n > 0 else 0.0, se=se, ess=float(n), switch_fraction=1.0)


def dr_estimate(
    pi_eval: np.ndarray,
    q_hat: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    propensities: np.ndarray,
) -> OPEResult:
    """Doubly Robust counterfactual policy value estimator."""
    pi_e = np.asarray(pi_eval, dtype=np.float64)
    q = np.asarray(q_hat, dtype=np.float64)
    a = np.asarray(actions, dtype=np.int64).reshape(-1)
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    n = len(a)
    if n == 0:
        return OPEResult(0.0, 0.0, 0.0, 0.0)
    idx = np.arange(n)
    w = _importance_weights(pi_e, a, propensities)
    dm_part = np.sum(pi_e * q, axis=1)
    vals = dm_part + w * (r - q[idx, a])
    se = float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return OPEResult(value=float(np.mean(vals)), se=se, ess=effective_sample_size(w), switch_fraction=0.0)


def switch_dr_estimate(
    pi_eval: np.ndarray,
    q_hat: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    propensities: np.ndarray,
    tau_switch: float = 10.0,
) -> OPEResult:
    """Switch-DR (Wang, Agarwal & Dudik, ICML 2017):
    Uses DR where importance weight w_i <= tau_switch, and switches cleanly to DM where
    w_i > tau_switch to prevent importance-weight variance blowup.
    """
    pi_e = np.asarray(pi_eval, dtype=np.float64)
    q = np.asarray(q_hat, dtype=np.float64)
    a = np.asarray(actions, dtype=np.int64).reshape(-1)
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    n = len(a)
    if n == 0:
        return OPEResult(0.0, 0.0, 0.0, 0.0)
    idx = np.arange(n)
    w = _importance_weights(pi_e, a, propensities)
    dm_part = np.sum(pi_e * q, axis=1)
    use_dr = w <= float(tau_switch)
    vals = np.where(use_dr, dm_part + w * (r - q[idx, a]), dm_part)
    se = float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    switch_frac = float(np.mean(~use_dr))
    eff_w = np.where(use_dr, w, 1.0)
    return OPEResult(
        value=float(np.mean(vals)),
        se=se,
        ess=effective_sample_size(eff_w),
        switch_fraction=switch_frac,
    )
