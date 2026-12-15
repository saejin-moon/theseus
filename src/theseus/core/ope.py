"""Counterfactual Off-Policy Evaluation (OPE) estimators: IPS, SNIPS, DM, DR, Switch-DR."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from theseus.core.types import (
    FloatArray,
    IntArray,
    ensure_finite_scalar,
    safe_se,
    validate_1d_float,
    validate_2d_float,
    validate_actions,
)


@dataclass(frozen=True)
class OPEResult:
    """Counterfactual policy value estimate and effective-sample-size diagnostics."""

    value: float
    se: float
    ess: float
    switch_fraction: float


def effective_sample_size(weights: FloatArray) -> float:
    """Kish effective sample size `(sum w)^2 / sum(w^2)`."""
    w = validate_1d_float(weights, name="weights")
    if w.size == 0:
        return 0.0
    denom = float(np.sum(w**2))
    if denom <= 1e-15:
        return 0.0
    return float((float(np.sum(w)) ** 2) / denom)


def _validate_propensities(propensities: FloatArray, n: int) -> FloatArray:
    p = validate_1d_float(propensities, expected_len=n, name="propensities")
    if n > 0 and np.any((p <= 0.0) | (p > 1.0 + 1e-9)):
        raise ValueError("propensities must satisfy 0.0 < p <= 1.0 + 1e-9")
    return p


def ips_estimate(
    pi_eval: FloatArray,
    actions: IntArray,
    rewards: FloatArray,
    propensities: FloatArray,
) -> OPEResult:
    """Inverse Propensity Scoring (IPS) policy value estimator."""
    pi = validate_2d_float(pi_eval, name="pi_eval", allow_1d=False)
    n, k = pi.shape
    a = validate_actions(actions, n, k, name="actions")
    r = validate_1d_float(rewards, expected_len=n, name="rewards")
    p = _validate_propensities(propensities, n)
    if n == 0:
        return OPEResult(0.0, 0.0, 0.0, 0.0)
    w = pi[np.arange(n), a] / p
    vals = w * r
    return OPEResult(float(np.mean(vals)), safe_se(vals), effective_sample_size(w), 0.0)


def snips_estimate(
    pi_eval: FloatArray,
    actions: IntArray,
    rewards: FloatArray,
    propensities: FloatArray,
) -> OPEResult:
    """Self-Normalized Inverse Propensity Scoring (SNIPS / Hajek) estimator."""
    pi = validate_2d_float(pi_eval, name="pi_eval", allow_1d=False)
    n, k = pi.shape
    a = validate_actions(actions, n, k, name="actions")
    r = validate_1d_float(rewards, expected_len=n, name="rewards")
    p = _validate_propensities(propensities, n)
    if n == 0:
        return OPEResult(0.0, 0.0, 0.0, 0.0)
    w = pi[np.arange(n), a] / p
    w_sum = float(np.sum(w))
    if w_sum <= 1e-15:
        return OPEResult(0.0, 0.0, 0.0, 0.0)
    val = float(np.sum(w * r) / w_sum)
    w_mean = max(w_sum / float(n), 1e-15)
    se = safe_se((w * (r - val)) / w_mean)
    return OPEResult(val, se, effective_sample_size(w), 0.0)


def dm_estimate(pi_eval: FloatArray, q_hat: FloatArray) -> OPEResult:
    """Direct Method (DM) reward-model policy value estimator."""
    pi = validate_2d_float(pi_eval, name="pi_eval", allow_1d=False)
    n, k = pi.shape
    q = validate_2d_float(q_hat, name="q_hat", allow_1d=False, expected_cols=k)
    if q.shape[0] != n:
        raise ValueError(f"q_hat rows {q.shape[0]} != pi_eval rows {n}")
    if n == 0:
        return OPEResult(0.0, 0.0, 0.0, 0.0)
    vals = np.sum(pi * q, axis=1)
    return OPEResult(float(np.mean(vals)), safe_se(vals), float(n), 0.0)


def dr_estimate(
    pi_eval: FloatArray,
    q_hat: FloatArray,
    actions: IntArray,
    rewards: FloatArray,
    propensities: FloatArray,
) -> OPEResult:
    """Doubly-Robust (DR) policy value estimator."""
    pi = validate_2d_float(pi_eval, name="pi_eval", allow_1d=False)
    n, k = pi.shape
    q = validate_2d_float(q_hat, name="q_hat", allow_1d=False, expected_cols=k)
    if q.shape[0] != n:
        raise ValueError(f"q_hat rows {q.shape[0]} != pi_eval rows {n}")
    a = validate_actions(actions, n, k, name="actions")
    r = validate_1d_float(rewards, expected_len=n, name="rewards")
    p = _validate_propensities(propensities, n)
    if n == 0:
        return OPEResult(0.0, 0.0, 0.0, 0.0)
    idx = np.arange(n)
    w = pi[idx, a] / p
    dm_vals = np.sum(pi * q, axis=1)
    vals = dm_vals + w * (r - q[idx, a])
    return OPEResult(float(np.mean(vals)), safe_se(vals), effective_sample_size(w), 0.0)


def switch_dr_estimate(
    pi_eval: FloatArray,
    q_hat: FloatArray,
    actions: IntArray,
    rewards: FloatArray,
    propensities: FloatArray,
    tau_switch: float = 10.0,
) -> OPEResult:
    """Switch-DR estimator falling back to DM where importance weight `w > tau_switch`."""
    tau = ensure_finite_scalar(tau_switch, name="tau_switch")
    if tau < 0.0:
        raise ValueError(f"tau_switch must be >= 0, got {tau}")
    pi = validate_2d_float(pi_eval, name="pi_eval", allow_1d=False)
    n, k = pi.shape
    q = validate_2d_float(q_hat, name="q_hat", allow_1d=False, expected_cols=k)
    if q.shape[0] != n:
        raise ValueError(f"q_hat rows {q.shape[0]} != pi_eval rows {n}")
    a = validate_actions(actions, n, k, name="actions")
    r = validate_1d_float(rewards, expected_len=n, name="rewards")
    p = _validate_propensities(propensities, n)
    if n == 0:
        return OPEResult(0.0, 0.0, 0.0, 0.0)
    idx = np.arange(n)
    w = pi[idx, a] / p
    dm_vals = np.sum(pi * q, axis=1)
    use_dr = w <= tau
    vals = np.where(use_dr, dm_vals + w * (r - q[idx, a]), dm_vals)
    switch_frac = float(np.mean(~use_dr))
    w_eff = np.where(use_dr, w, 1.0)
    return OPEResult(float(np.mean(vals)), safe_se(vals), effective_sample_size(w_eff), switch_frac)
