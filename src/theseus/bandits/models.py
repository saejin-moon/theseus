"""Stateless per-arm contextual reward models and Context-Space Epistemic ActiveProbeAgent.

Every model conforms strictly to the unified (N, A) tensor contract:
- scores: expected arm rewards (N, A)
- epistemic_var: exact per-arm posterior predictive variance phi(x)^T A_a^{-1} phi(x) of shape (N, A).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from theseus.core.math_utils import compute_feature_stats, softmax
from theseus.core.types import (
    ActionMask,
    ReactiveCritiquePacket,
    SpecialistOutput,
    apply_action_mask,
)


@dataclass(frozen=True)
class ContextualArmModel:
    """Immutable stateless disjoint per-arm Ridge reward model with exact inverse Gram matrices."""

    thetas: np.ndarray  # shape (A, d + 1) — includes intercept in last coordinate
    inv_grams: np.ndarray  # shape (A, d + 1, d + 1) — exact (X_a^T W_a X_a + lambda I)^{-1}
    arm_counts: np.ndarray  # shape (A,)
    feature_mean: np.ndarray  # shape (d,)
    feature_scale: np.ndarray  # shape (d,)
    num_arms: int
    std_clip: float = 8.0

    def _design(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        X_std = np.clip((X_arr - self.feature_mean) / self.feature_scale, -self.std_clip, self.std_clip)
        return np.hstack([X_std, np.ones((X_std.shape[0], 1), dtype=np.float64)])

    def predict(
        self,
        X: np.ndarray,
        offset: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (expected_rewards, epistemic_var) both of shape (N, A)."""
        phi = self._design(X)  # (N, p)
        scores = phi @ self.thetas.T  # (N, A)
        if offset is not None:
            scores = scores + offset
        # Vectorized BLAS exact phi_i^T A_a^{-1} phi_i for all i, a: (A, N, p) -> (N, A)
        proj = np.matmul(phi[None, :, :], self.inv_grams)
        ep_var = np.sum(proj * phi[None, :, :], axis=2).T
        ep_var = np.maximum(ep_var, 1e-8)
        return scores, ep_var


def fit_contextual_arm_model(
    X: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    num_arms: int,
    l2: float = 1.0,
    sample_weights: np.ndarray | None = None,
    offset_for_chosen: np.ndarray | None = None,
    feature_mean: np.ndarray | None = None,
    feature_scale: np.ndarray | None = None,
    prior_thetas: np.ndarray | None = None,
    std_clip: float = 8.0,
) -> ContextualArmModel:
    """Stateless exact closed-form disjoint per-arm Ridge solver.

    Supports:
    - Non-negative sample weights (for BOCPD recency weighting)
    - Fixed per-observation offset `offset_for_chosen` (shape (N,)) for Agent 3
      dynamic-base per-arm residual fitting: target = r_i - r_base(x_i, a_i)!
    - Optional prior_thetas (shape (A, d+1)) for opt-in cross-regime prior transfer.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    n, d = X_arr.shape
    p = d + 1
    a_arr = np.asarray(actions, dtype=np.int64).reshape(n)
    r_arr = np.asarray(rewards, dtype=np.float64).reshape(n)
    if offset_for_chosen is not None:
        r_arr = r_arr - np.asarray(offset_for_chosen, dtype=np.float64).reshape(n)

    if sample_weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.maximum(np.asarray(sample_weights, dtype=np.float64).reshape(n), 0.0)

    if feature_mean is None or feature_scale is None:
        f_mean, f_scale = compute_feature_stats(X_arr, w)
    else:
        f_mean = np.asarray(feature_mean, dtype=np.float64)
        f_scale = np.asarray(feature_scale, dtype=np.float64)

    X_std = np.clip((X_arr - f_mean) / f_scale, -std_clip, std_clip) if n > 0 else np.zeros((0, d))
    phi = np.hstack([X_std, np.ones((n, 1), dtype=np.float64)]) if n > 0 else np.zeros((0, p))

    lam = max(float(l2), 1e-4)
    reg_eye = np.eye(p, dtype=np.float64) * lam
    reg_eye[-1, -1] = max(lam * 0.25, 1e-4)  # gentler intercept regularization

    thetas = np.zeros((num_arms, p), dtype=np.float64)
    inv_grams = np.zeros((num_arms, p, p), dtype=np.float64)
    arm_counts = np.zeros(num_arms, dtype=np.float64)

    for arm in range(num_arms):
        mask = a_arr == arm
        mu_a = (
            np.zeros(p, dtype=np.float64)
            if prior_thetas is None
            else np.asarray(prior_thetas[arm], dtype=np.float64)
        )
        if not np.any(mask):
            inv_g = np.diag(1.0 / np.diag(reg_eye))
            thetas[arm] = mu_a
            inv_grams[arm] = inv_g
            continue
        phi_a = phi[mask]
        w_a = w[mask]
        r_a = r_arr[mask]
        arm_counts[arm] = float(np.sum(w_a))
        gram = (phi_a.T * w_a[None, :]) @ phi_a + reg_eye
        rhs = (phi_a.T * w_a[None, :]) @ r_a + reg_eye @ mu_a
        inv_g = np.linalg.inv(gram)
        thetas[arm] = inv_g @ rhs
        inv_grams[arm] = inv_g

    return ContextualArmModel(
        thetas=thetas,
        inv_grams=inv_grams,
        arm_counts=arm_counts,
        feature_mean=f_mean,
        feature_scale=f_scale,
        num_arms=num_arms,
        std_clip=std_clip,
    )


def reward_scores_to_policy(
    scores: np.ndarray,
    epistemic_var: np.ndarray,
    ucb_beta: float = 0.6,
    temperature: float = 0.15,
    mask: ActionMask | None = None,
) -> np.ndarray:
    """Convert (N, A) expected reward + epistemic variance into a smooth masked action policy."""
    ucb = scores + float(ucb_beta) * np.sqrt(np.maximum(epistemic_var, 0.0))
    scaled = ucb / max(float(temperature), 1e-3)
    if mask is not None:
        scaled = np.where(mask.valid_mask, scaled, -1e9)
    probs = softmax(scaled)
    _, masked_probs = apply_action_mask(ucb, probs, mask)
    assert masked_probs is not None
    return masked_probs


class ActiveProbeAgent:
    """Agent 4 (Phase 1B): Context-Space Epistemic Active Probe.

    Works on anonymous context vectors (no persistent user IDs required — graph CLUB
    stays deferred to Benchmark 3!). Combines:
    1. Recent-model epistemic width sigma_recent(x, a) (targets under-explored arms post-shift)
    2. Cross-specialist reward disagreement Std_m(r_hat_m(x, a)) (targets arms where Anchor,
       Regime, and Residual disagree about whether the reward law flipped!)
    Adaptive probe budget gamma(x) scales smoothly with BOCPD shift probability & disagreement,
    strictly bounded in [probe_min_budget, probe_max_budget].
    """

    def __init__(
        self,
        num_arms: int,
        min_budget: float = 0.015,
        max_budget: float = 0.08,
        probe_temp: float = 0.25,
    ) -> None:
        self.num_arms = int(num_arms)
        self.min_budget = float(min_budget)
        self.max_budget = float(max_budget)
        self.probe_temp = float(probe_temp)

    def propose(
        self,
        specialist_outputs: list[SpecialistOutput],
        reactive: ReactiveCritiquePacket,
        mask: ActionMask | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(p_probe, gamma)` where:
        - `p_probe`: shape (N, A) strictly valid masked probe distribution
        - `gamma`: shape (N, 1) adaptive per-context probe weight in [min_budget, max_budget].
        """
        n = specialist_outputs[0].scores.shape[0]
        # 1. Mean epistemic std across active specialists (especially reactive scout)
        ep_stds = [np.sqrt(np.maximum(o.epistemic_var, 0.0)) for o in specialist_outputs]
        mean_ep = np.mean(np.stack(ep_stds, axis=0), axis=0)  # (N, A)

        # 2. Cross-specialist reward disagreement per (x, a)
        if len(specialist_outputs) >= 2:
            score_stack = np.stack([o.scores for o in specialist_outputs], axis=0)
            disagreement = np.std(score_stack, axis=0)  # (N, A)
        else:
            disagreement = np.zeros((n, self.num_arms), dtype=np.float64)

        info_gain = mean_ep + 1.5 * disagreement
        # Normalize per row for scale-invariant softmax probing
        row_scale = np.maximum(np.std(info_gain, axis=1, keepdims=True), 0.1)
        logits = (info_gain / row_scale) / max(self.probe_temp, 1e-3)
        if mask is not None:
            logits = np.where(mask.valid_mask, logits, -1e9)
        p_probe = softmax(logits)
        _, p_probe = apply_action_mask(logits, p_probe, mask)
        assert p_probe is not None

        # Adaptive BOCPD + disagreement-gated probe budget (strictly capped!)
        dis_signal = np.clip(np.mean(disagreement, axis=1, keepdims=True) * 2.5, 0.0, 1.0)
        shift_signal = max(
            float(reactive.changepoint_prob),
            min(1.0, float(reactive.covariate_shift_score) / 2.0),
            1.0 if reactive.transfer_conflict_triggered else 0.0,
        )
        gate = np.clip(0.6 * shift_signal + 0.4 * dis_signal, 0.0, 1.0)
        gamma = self.min_budget + gate * (self.max_budget - self.min_budget)
        return p_probe, gamma
