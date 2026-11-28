"""Modern 2020–2025 SOTA Contextual Bandit, Streaming Tree & Causal Uplift Baselines.

All bandit baselines strictly obey `OnlineBanditBaseline` + `feature_map` parity + zero-violation
hard `ActionMask` support:
1. `VWSquareCBBaseline`: Vowpal Wabbit `--cb_explore_adf --squarecb` (Foster & Rakhlin 2020).
2. `DiscountedLinTSBaseline`: Bayesian Discounted Linear Thompson Sampling (`dLinTS`).
3. `DelayAdjustedDLinUCBBaseline`: Delay-aware `D-LinUCB` inflating `V_t` with in-flight
   pending contexts `sum_{pending} phi phi^T` to prevent redundant exploration under lag.
4. `NeuralLinearTSBaseline`: 2-layer ReLU MLP online representation + Bayesian linear TS head.
5. `GuardedCatBoostBanditBaseline`: Static or Rolling per-arm `CatBoostRegressor` with
   standardized Ridge warmup, valid-arm cold-start round-robin, and innovation-std UCB parity.
6. `RiverARFOnlineBaseline`: `river.forest.ARFRegressor` streaming adaptive random forest per arm.
7. `DRLearnerUpliftBaseline`: Doubly-Robust LightGBM CATE/Uplift estimator (for `prod` commerce).
"""

from __future__ import annotations

import warnings
from collections import deque
from typing import Any

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from river import forest as river_forest
from vowpalwabbit import Workspace as VWWorkspace

from theseus.baselines.bandit_baselines import FeatureMapFn, OnlineBanditBaseline
from theseus.core.types import ActionMask


class VWSquareCBBaseline(OnlineBanditBaseline):
    """Vowpal Wabbit `--cb_explore_adf --squarecb` contextual bandit baseline (Foster & Rakhlin 2020)."""

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma_scale: float = 10.0,
        learning_rate: float = 0.2,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed=seed, feature_map=feature_map)
        self.gamma_scale = float(gamma_scale)
        self.learning_rate = float(learning_rate)
        self._vw = VWWorkspace(
            f"--cb_explore_adf --squarecb --gamma_scale {self.gamma_scale} "
            f"-l {self.learning_rate} -q sa --quiet --random_seed {self.seed}"
        )
        self._r_mean: float = 0.0
        self._r_var: float = 1.0
        self._r_seen: int = 0

    def _scale_reward(self, r_arr: np.ndarray) -> np.ndarray:
        """Causal outlier-clamped EMA Z-score -> [0, 1] so outliers never freeze reward contrast."""
        if self._r_seen == 0:
            if r_arr.size >= 4:
                med = float(np.median(r_arr))
                mad = 1.4826 * float(np.median(np.abs(r_arr - med)))
                std0 = max(mad, float(np.std(r_arr)) if mad < 1e-8 else mad, 1e-3)
            else:
                med = float(np.mean(r_arr))
                std0 = max(float(np.std(r_arr)), 1e-3)
            self._r_mean = med
            self._r_var = std0**2
        else:
            r_std_prev = max(float(np.sqrt(max(self._r_var, 1e-8))), 1e-3)
            r_c = np.clip(r_arr - self._r_mean, -4.0 * r_std_prev, 4.0 * r_std_prev) + self._r_mean
            rho = float(2.0 ** (-len(r_arr) / 300.0))
            b_mean = float(np.mean(r_c))
            b_var = float(np.mean((r_c - self._r_mean) ** 2))
            self._r_mean = rho * self._r_mean + (1.0 - rho) * b_mean
            self._r_var = max(rho * self._r_var + (1.0 - rho) * b_var, 1e-6)
        self._r_seen += len(r_arr)
        scale = max(float(np.sqrt(max(self._r_var, 1e-8))), 1e-3)
        return np.clip(0.5 + (r_arr - self._r_mean) / (5.0 * scale), 0.0, 1.0)

    def _format_adf_examples(
        self, x_std: np.ndarray, valid_arms: np.ndarray, labeled_arm: int | None = None, cost: float = 0.0, prob: float = 1.0
    ) -> list[str]:
        shared_feats = " ".join(f"f{j}:{float(v):.5f}" for j, v in enumerate(x_std) if abs(float(v)) > 1e-6)
        lines = [f"shared |s {shared_feats}"]
        for a in range(self.num_arms):
            if not valid_arms[a]:
                continue
            prefix = ""
            if labeled_arm is not None and a == labeled_arm:
                prefix = f"0:{cost:.6f}:{max(prob, 1e-4):.6f} "
            lines.append(f"{prefix}|a arm_{a}")
        return lines

    def select_actions(
        self, X: np.ndarray, valid_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        phi = self._standardize(X, update_stats=True)
        X_s = phi[:, :-1]
        n = X_s.shape[0]
        vmask = (
            np.ones((n, self.num_arms), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        actions = np.empty(n, dtype=np.int64)
        props = np.empty(n, dtype=np.float64)
        for i in range(n):
            valid_idx = np.flatnonzero(vmask[i])
            if valid_idx.size == 1:
                actions[i] = int(valid_idx[0])
                props[i] = 1.0
                continue
            lines = self._format_adf_examples(X_s[i], vmask[i])
            probs_raw = np.asarray(self._vw.predict(lines), dtype=np.float64)
            probs = np.maximum(probs_raw, 1e-6)
            probs /= float(np.sum(probs))
            chosen_local = int(self.rng.choice(len(valid_idx), p=probs))
            actions[i] = int(valid_idx[chosen_local])
            props[i] = float(probs[chosen_local])
        return actions, props

    def update(
        self,
        X: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        propensities: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> None:
        phi = self._standardize(X, update_stats=False)
        X_s = phi[:, :-1]
        n = X_s.shape[0]
        if n == 0:
            return
        r_arr = np.asarray(rewards, dtype=np.float64).reshape(-1)
        norm_rewards = self._scale_reward(r_arr)

        vmask = (
            np.ones((n, self.num_arms), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        for i in range(n):
            a_i = int(actions[i])
            if not vmask[i, a_i]:
                continue
            # VW minimizes cost in [0, 1]: map higher reward -> lower cost cleanly
            cost = 1.0 - float(norm_rewards[i])
            lines = self._format_adf_examples(
                X_s[i], vmask[i], labeled_arm=a_i, cost=cost, prob=float(propensities[i])
            )
            self._vw.learn(lines)


class DiscountedLinTSBaseline(OnlineBanditBaseline):
    """Bayesian Discounted Linear Thompson Sampling (`dLinTS`, scale-invariant innovation std)."""

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma: float = 0.985,
        v_scale: float = 0.25,
        lam: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed=seed, feature_map=feature_map)
        self.gamma = float(gamma)
        self.v_scale = float(v_scale)
        self.lam = float(lam)
        p = self.feature_dim + 1
        self._p = p
        self._eye = np.eye(p, dtype=np.float64) * self.lam
        self._V = np.array([self._eye.copy() for _ in range(num_arms)])
        self._V_tilde = np.array([self._eye.copy() for _ in range(num_arms)])
        self._b = np.zeros((num_arms, p), dtype=np.float64)
        self._sigma2_ema: float = 1.0
        self._sigma2_init: bool = False

    def select_actions(
        self, X: np.ndarray, valid_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        phi = self._standardize(X, update_stats=True)
        n = phi.shape[0]
        vmask = (
            np.ones((n, self.num_arms), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        scale = float(np.sqrt(max(self._sigma2_ema, 1e-8))) if self._sigma2_init else 1.0
        scores = np.empty((n, self.num_arms), dtype=np.float64)
        eye_p = np.eye(self._p, dtype=np.float64)
        for a in range(self.num_arms):
            V_inv = np.linalg.solve(self._V[a], eye_p)
            mu = V_inv @ self._b[a]
            cov = V_inv @ self._V_tilde[a] @ V_inv
            cov = 0.5 * (cov + cov.T) + 1e-8 * eye_p
            L = np.linalg.cholesky(cov)
            # Sample one Thompson parameter vector per batch (standard batched dLinTS)
            z = self.rng.normal(0.0, 1.0, size=self._p)
            theta_s = mu + (self.v_scale * scale) * (L @ z)
            scores[:, a] = phi @ theta_s
        actions = np.argmax(np.where(vmask, scores, -np.inf), axis=1).astype(np.int64)
        return actions, np.ones(n, dtype=np.float64)

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        phi = self._standardize(X, update_stats=False)
        n = phi.shape[0]
        if n == 0:
            return
        preds = np.empty(n, dtype=np.float64)
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                th = np.linalg.solve(self._V[a], self._b[a])
                preds[m] = phi[m] @ th
        mse = float(np.mean((rewards - preds) ** 2))
        if not self._sigma2_init:
            self._sigma2_ema = max(mse, 1e-8)
            self._sigma2_init = True
        else:
            rho = float(2.0 ** (-n / 200.0))
            self._sigma2_ema = max(rho * self._sigma2_ema + (1.0 - rho) * mse, 1e-8)

        gn = float(self.gamma**n)
        g2n = float((self.gamma**2) ** n)
        exps = np.arange(n - 1, -1, -1, dtype=np.float64)
        w1 = np.power(self.gamma, exps)
        w2 = np.power(self.gamma**2, exps)
        for a in range(self.num_arms):
            self._V[a] = gn * self._V[a] + (1.0 - gn) * self._eye
            self._V_tilde[a] = g2n * self._V_tilde[a] + (1.0 - g2n) * self._eye
            self._b[a] *= gn
            m = actions == a
            if np.any(m):
                pa = phi[m]
                self._V[a] += (pa.T * w1[m][None, :]) @ pa
                self._V_tilde[a] += (pa.T * w2[m][None, :]) @ pa
                self._b[a] += (pa.T * (w1[m] * rewards[m])[None, :]).sum(axis=1)


class DelayAdjustedDLinUCBBaseline(OnlineBanditBaseline):
    """Delay-Adjusted `D-LinUCB` (2022–2024 delayed linear bandit baseline):
    inflates `V_inflated[a] = V[a] + V_pending[a]` using in-flight unmatured decisions so
    UCB does not redundantly over-explore the same context-arm pair during feedback lag!
    """

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma: float = 0.985,
        alpha: float = 0.25,
        lam: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed=seed, feature_map=feature_map)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.lam = float(lam)
        p = self.feature_dim + 1
        self._p = p
        self._eye = np.eye(p, dtype=np.float64) * self.lam
        self._V = np.array([self._eye.copy() for _ in range(num_arms)])
        self._V_tilde = np.array([self._eye.copy() for _ in range(num_arms)])
        self._V_pending = np.zeros((num_arms, p, p), dtype=np.float64)
        self._pending_grams: deque[np.ndarray] = deque(maxlen=64)
        self._b = np.zeros((num_arms, p), dtype=np.float64)
        self._sigma2_ema: float = 1.0
        self._sigma2_init: bool = False

    def select_actions(
        self, X: np.ndarray, valid_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        phi = self._standardize(X, update_stats=True)
        n = phi.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        vmask = (
            np.ones((n, self.num_arms), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        scale = float(np.sqrt(max(self._sigma2_ema, 1e-8))) if self._sigma2_init else 1.0
        ucb = np.empty((n, self.num_arms), dtype=np.float64)
        eye_p = np.eye(self._p, dtype=np.float64)
        for a in range(self.num_arms):
            V_inv = np.linalg.solve(self._V[a], eye_p)
            theta = V_inv @ self._b[a]
            # Delay-adjusted precision includes in-flight pending design matrices:
            # V_inf = V + V_pending and tilde{V}_inf = tilde{V} + V_pending (undiscounted at t=0)
            V_inf_inv = np.linalg.solve(self._V[a] + self._V_pending[a], eye_p)
            cov = V_inf_inv @ (self._V_tilde[a] + self._V_pending[a]) @ V_inf_inv
            width = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", phi, cov, phi), 1e-12))
            ucb[:, a] = phi @ theta + self.alpha * scale * width
        actions = np.argmax(np.where(vmask, ucb, -np.inf), axis=1).astype(np.int64)

        # Register in-flight design matrices for pending delay adjustment
        gram_batch = np.zeros((self.num_arms, self._p, self._p), dtype=np.float64)
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                gram_batch[a] = phi[m].T @ phi[m]
        self._pending_grams.append(gram_batch)
        self._V_pending = sum(self._pending_grams, start=np.zeros_like(self._V_pending))
        self._V_pending = 0.5 * (self._V_pending + np.swapaxes(self._V_pending, -1, -2))
        return actions, np.ones(n, dtype=np.float64)

    def replace_last_pending(self, X: np.ndarray, logged_actions: np.ndarray) -> None:
        """Align the most recently queued pending design tensor with logged OPE actions."""
        if not self._pending_grams:
            return
        phi = self._standardize(X, update_stats=False)
        n = phi.shape[0]
        if n == 0:
            return
        a_log = np.asarray(logged_actions, dtype=np.int64).reshape(n)
        gram_batch = np.zeros((self.num_arms, self._p, self._p), dtype=np.float64)
        for a in range(self.num_arms):
            m = a_log == a
            if np.any(m):
                gram_batch[a] = phi[m].T @ phi[m]
        self._pending_grams.pop()
        self._pending_grams.append(gram_batch)
        self._V_pending = sum(self._pending_grams, start=np.zeros_like(self._V_pending))
        self._V_pending = 0.5 * (self._V_pending + np.swapaxes(self._V_pending, -1, -2))

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        phi = self._standardize(X, update_stats=False)
        n = phi.shape[0]
        if n == 0:
            return
        if self._pending_grams:
            self._pending_grams.popleft()
            if not self._pending_grams:
                self._V_pending.fill(0.0)
            else:
                self._V_pending = sum(self._pending_grams, start=np.zeros_like(self._V_pending))
                self._V_pending = 0.5 * (
                    self._V_pending + np.swapaxes(self._V_pending, -1, -2)
                )
        preds = np.empty(n, dtype=np.float64)
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                th = np.linalg.solve(self._V[a], self._b[a])
                preds[m] = phi[m] @ th
        mse = float(np.mean((rewards - preds) ** 2))
        if not self._sigma2_init:
            self._sigma2_ema = max(mse, 1e-8)
            self._sigma2_init = True
        else:
            rho = float(2.0 ** (-n / 200.0))
            self._sigma2_ema = max(rho * self._sigma2_ema + (1.0 - rho) * mse, 1e-8)

        gn = float(self.gamma**n)
        g2n = float((self.gamma**2) ** n)
        exps = np.arange(n - 1, -1, -1, dtype=np.float64)
        w1 = np.power(self.gamma, exps)
        w2 = np.power(self.gamma**2, exps)
        for a in range(self.num_arms):
            self._V[a] = gn * self._V[a] + (1.0 - gn) * self._eye
            self._V_tilde[a] = g2n * self._V_tilde[a] + (1.0 - g2n) * self._eye
            self._b[a] *= gn
            m = actions == a
            if np.any(m):
                pa = phi[m]
                self._V[a] += (pa.T * w1[m][None, :]) @ pa
                self._V_tilde[a] += (pa.T * w2[m][None, :]) @ pa
                self._b[a] += (pa.T * (w1[m] * rewards[m])[None, :]).sum(axis=1)


class NeuralLinearTSBaseline(OnlineBanditBaseline):
    """Neural-Linear Thompson Sampling (`NeuralTS`, Riquelme et al. / Zhang et al. 2021):
    2-layer ReLU MLP trained online with SGD + discounted Bayesian linear Thompson Sampling head."""

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        hidden_dim: int = 32,
        gamma: float = 0.992,
        v_scale: float = 0.25,
        lr: float = 0.015,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed=seed, feature_map=feature_map)
        self.hidden_dim = int(hidden_dim)
        self.gamma = float(gamma)
        self.v_scale = float(v_scale)
        self.lr = float(lr)

        # 2-layer ReLU trunk (He init)
        d = self.feature_dim
        h = self.hidden_dim
        self._W1 = self.rng.normal(0.0, np.sqrt(2.0 / max(d, 1)), size=(d, h))
        self._b1 = np.zeros(h, dtype=np.float64)
        self._W2 = self.rng.normal(0.0, np.sqrt(2.0 / max(h, 1)), size=(h, h))
        self._b2 = np.zeros(h, dtype=np.float64)

        p = h + 1
        self._p = p
        self._eye = np.eye(p, dtype=np.float64)
        self._V = np.array([self._eye.copy() for _ in range(num_arms)])
        self._b = np.zeros((num_arms, p), dtype=np.float64)
        self._theta = np.zeros((num_arms, p), dtype=np.float64)
        self._sigma2_ema: float = 1.0
        self._sigma2_init: bool = False

    def _embed(self, X_std: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = X_std @ self._W1 + self._b1[None, :]
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ self._W2 + self._b2[None, :]
        h2 = np.maximum(z2, 0.0)
        phi_h = np.hstack([h2, np.ones((X_std.shape[0], 1), dtype=np.float64)])
        return h1, h2, phi_h

    def select_actions(
        self, X: np.ndarray, valid_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        phi_raw = self._standardize(X, update_stats=True)
        _, _, phi_h = self._embed(phi_raw[:, :-1])
        n = phi_h.shape[0]
        vmask = (
            np.ones((n, self.num_arms), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        scale = float(np.sqrt(max(self._sigma2_ema, 1e-8))) if self._sigma2_init else 1.0
        scores = np.empty((n, self.num_arms), dtype=np.float64)
        eye_p = np.eye(self._p, dtype=np.float64)
        for a in range(self.num_arms):
            V_inv = np.linalg.solve(self._V[a], eye_p)
            mu = V_inv @ self._b[a]
            cov = 0.5 * (V_inv + V_inv.T) + 1e-8 * eye_p
            L = np.linalg.cholesky(cov)
            theta_s = mu + (self.v_scale * scale) * (L @ self.rng.normal(0.0, 1.0, size=self._p))
            scores[:, a] = phi_h @ theta_s
        actions = np.argmax(np.where(vmask, scores, -np.inf), axis=1).astype(np.int64)
        return actions, np.ones(n, dtype=np.float64)

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        phi_raw = self._standardize(X, update_stats=False)
        X_s = phi_raw[:, :-1]
        n = X_s.shape[0]
        if n == 0:
            return
        h1, h2, phi_h = self._embed(X_s)
        idx = np.arange(n)
        preds = np.sum(phi_h * self._theta[actions], axis=1)
        err = preds - rewards
        mse = float(np.mean(err**2))
        if not self._sigma2_init:
            self._sigma2_ema = max(mse, 1e-8)
            self._sigma2_init = True
        else:
            rho = float(2.0 ** (-n / 200.0))
            self._sigma2_ema = max(rho * self._sigma2_ema + (1.0 - rho) * mse, 1e-8)

        # 1 clipped online SGD step on shared 2-layer ReLU trunk
        scale_g = 1.0 / max(float(np.sqrt(self._sigma2_ema)) * n, 1e-4)
        d_pred = np.clip(err * scale_g, -0.5, 0.5)
        w_heads = self._theta[actions, :-1]  # (N, h)
        d_h2 = d_pred[:, None] * w_heads
        d_z2 = d_h2 * (h2 > 0.0)
        d_W2 = h1.T @ d_z2
        d_b2 = np.sum(d_z2, axis=0)
        d_h1 = d_z2 @ self._W2.T
        d_z1 = d_h1 * (h1 > 0.0)
        d_W1 = X_s.T @ d_z1
        d_b1 = np.sum(d_z1, axis=0)
        self._W2 -= self.lr * np.clip(d_W2, -1.0, 1.0)
        self._b2 -= self.lr * np.clip(d_b2, -1.0, 1.0)
        self._W1 -= self.lr * np.clip(d_W1, -1.0, 1.0)
        self._b1 -= self.lr * np.clip(d_b1, -1.0, 1.0)

        # Discounted Bayesian last-layer update on refreshed embeddings
        _, _, phi_new = self._embed(X_s)
        gn = float(self.gamma**n)
        exps = np.arange(n - 1, -1, -1, dtype=np.float64)
        w1 = np.power(self.gamma, exps)
        for a in range(self.num_arms):
            self._V[a] = gn * self._V[a] + (1.0 - gn) * self._eye
            self._b[a] *= gn
            m = actions == a
            if np.any(m):
                pa = phi_new[m]
                self._V[a] += (pa.T * w1[m][None, :]) @ pa
                self._b[a] += (pa.T * (w1[m] * rewards[m])[None, :]).sum(axis=1)
            self._theta[a] = np.linalg.solve(self._V[a], self._b[a])
        _ = idx


class GuardedCatBoostBanditBaseline(OnlineBanditBaseline):
    """Static or Rolling per-arm `CatBoostRegressor` with standardized Ridge warmup, valid-arm
    round-robin, and innovation-std UCB parity (zero arm starvation)."""

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        rolling_window: int | None = 2400,
        refit_every: int = 12,
        warmup_rows: int = 320,
        ucb_alpha: float = 0.12,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed=seed, feature_map=feature_map)
        self.rolling_window = rolling_window
        self.refit_every = int(refit_every)
        self.warmup_rows = int(warmup_rows)
        self.ucb_alpha = float(ucb_alpha)
        p = self.feature_dim + 1
        self._p = p
        self._reg_eye = np.eye(p, dtype=np.float64)
        self._reg_eye[-1, -1] = 1e-6
        self._lev_eye = np.eye(p, dtype=np.float64)
        self._lev_pad = self._lev_eye - self._reg_eye
        self._lam = np.array([self._reg_eye.copy() for _ in range(num_arms)])
        self._lev_inv = np.array([np.linalg.inv(self._lev_eye) for _ in range(num_arms)])
        self._b = np.zeros((num_arms, p), dtype=np.float64)
        self._theta = np.zeros((num_arms, p), dtype=np.float64)
        self._models: list[Any | None] = [None] * num_arms
        self._X_h: list[np.ndarray] = []
        self._a_h: list[np.ndarray] = []
        self._r_h: list[np.ndarray] = []
        self._rows: int = 0
        self._steps: int = 0
        self._steps_since_fit: int = 0
        self._fitted: bool = False
        self._pulls = np.zeros(num_arms, dtype=np.int64)
        self._s2_ema: float = 1.0
        self._s2_init: bool = False

    def select_actions(
        self, X: np.ndarray, valid_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        self._steps += 1
        phi = self._standardize(X, update_stats=True)
        n = phi.shape[0]
        vmask = (
            np.ones((n, self.num_arms), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        scores = phi @ self._theta.T
        for a, mdl in enumerate(self._models):
            if mdl is not None:
                scores[:, a] = np.asarray(mdl.predict(X), dtype=np.float64)
        proj = np.matmul(phi[None, :, :], self._lev_inv)
        lev = np.maximum(np.sum(proj * phi[None, :, :], axis=2).T, 1e-8)
        r_sc = float(np.sqrt(max(self._s2_ema, 1e-8))) if self._s2_init else 1.0
        ucb = scores + self.ucb_alpha * r_sc * np.sqrt(lev)
        actions = np.argmax(np.where(vmask, ucb, -np.inf), axis=1).astype(np.int64)
        unpulled = np.flatnonzero(self._pulls < 3)
        if unpulled.size > 0:
            for i in range(n):
                vu = [int(a_u) for a_u in unpulled if vmask[i, int(a_u)]]
                if vu:
                    actions[i] = vu[(i + self._steps) % len(vu)]
        for a in range(self.num_arms):
            self._pulls[a] += int(np.sum(actions == a))
        return actions, np.ones(n, dtype=np.float64)

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        phi = self._standardize(X, update_stats=False)
        n = phi.shape[0]
        if n == 0:
            return
        preds = np.empty(n, dtype=np.float64)
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                mdl = self._models[a]
                if mdl is not None:
                    preds[m] = np.asarray(mdl.predict(X[m]), dtype=np.float64)
                else:
                    preds[m] = phi[m] @ self._theta[a]
        mse = float(np.mean((rewards - preds) ** 2))
        if not self._s2_init:
            self._s2_ema = max(mse, 1e-8)
            self._s2_init = True
        else:
            rho = float(2.0 ** (-n / 200.0))
            self._s2_ema = max(rho * self._s2_ema + (1.0 - rho) * mse, 1e-8)
        eye_p = np.eye(self._p, dtype=np.float64)
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                self._lam[a] += phi[m].T @ phi[m]
                self._b[a] += phi[m].T @ rewards[m]
                self._theta[a] = np.linalg.solve(self._lam[a], self._b[a])
                self._lev_inv[a] = np.linalg.solve(self._lam[a] + self._lev_pad, eye_p)

        self._X_h.append(np.asarray(X, dtype=np.float64))
        self._a_h.append(np.asarray(actions, dtype=np.int64))
        self._r_h.append(np.asarray(rewards, dtype=np.float64))
        self._rows += n
        self._steps_since_fit += 1

        if self.rolling_window is None and self._fitted:
            return
        if self._rows < self.warmup_rows:
            return
        if self._fitted and self._steps_since_fit < self.refit_every:
            return

        X_all = np.vstack(self._X_h)
        a_all = np.concatenate(self._a_h)
        r_all = np.concatenate(self._r_h)
        if self.rolling_window is not None and X_all.shape[0] > self.rolling_window:
            X_all = X_all[-self.rolling_window :]
            a_all = a_all[-self.rolling_window :]
            r_all = r_all[-self.rolling_window :]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for a in range(self.num_arms):
                m = a_all == a
                if int(np.sum(m)) < 25 or float(np.var(r_all[m])) <= 1e-10:
                    self._models[a] = None
                    continue
                cb = CatBoostRegressor(
                    iterations=60,
                    depth=4,
                    learning_rate=0.08,
                    l2_leaf_reg=5.0,
                    random_seed=self.seed + a,
                    thread_count=1,
                    verbose=0,
                    allow_writing_files=False,
                )
                cb.fit(X_all[m], r_all[m])
                self._models[a] = cb
        self._fitted = True
        self._steps_since_fit = 0


class RiverARFOnlineBaseline(OnlineBanditBaseline):
    """Streaming `river.forest.ARFRegressor` per arm with epsilon-greedy/valid-arm exploration."""

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        n_models: int = 5,
        epsilon: float = 0.05,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed=seed, feature_map=feature_map)
        self.epsilon = float(epsilon)
        self._arfs = [
            river_forest.ARFRegressor(n_models=int(n_models), seed=int(seed + a))
            for a in range(num_arms)
        ]
        self._pulls = np.zeros(num_arms, dtype=np.int64)

    def _row_dict(self, x: np.ndarray) -> dict[int, float]:
        return {j: float(v) for j, v in enumerate(x)}

    def select_actions(
        self, X: np.ndarray, valid_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        phi = self._standardize(X, update_stats=True)
        X_s = phi[:, :-1]
        n = X_s.shape[0]
        vmask = (
            np.ones((n, self.num_arms), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        actions = np.empty(n, dtype=np.int64)
        props = np.empty(n, dtype=np.float64)
        for i in range(n):
            valid_idx = np.flatnonzero(vmask[i])
            if valid_idx.size == 1:
                actions[i] = int(valid_idx[0])
                props[i] = 1.0
                continue
            unp = [int(a) for a in valid_idx if self._pulls[int(a)] < 3]
            if unp:
                actions[i] = unp[i % len(unp)]
                props[i] = 1.0
                continue
            xd = self._row_dict(X_s[i])
            preds = np.array([float(self._arfs[int(a)].predict_one(xd)) for a in valid_idx])
            best_local = int(np.argmax(preds))
            if self.rng.uniform() < self.epsilon:
                chosen_local = int(self.rng.integers(0, len(valid_idx)))
                actions[i] = int(valid_idx[chosen_local])
                props[i] = self.epsilon / len(valid_idx) + (
                    (1.0 - self.epsilon) if chosen_local == best_local else 0.0
                )
            else:
                actions[i] = int(valid_idx[best_local])
                props[i] = (1.0 - self.epsilon) + self.epsilon / len(valid_idx)
        for a in range(self.num_arms):
            self._pulls[a] += int(np.sum(actions == a))
        return actions, props

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        phi = self._standardize(X, update_stats=False)
        X_s = phi[:, :-1]
        for i in range(X_s.shape[0]):
            self._arfs[int(actions[i])].learn_one(self._row_dict(X_s[i]), float(rewards[i]))


class DRLearnerUpliftBaseline(OnlineBanditBaseline):
    """Doubly-Robust Causal Uplift Learner (Kennedy 2020 `DR-Learner` with LightGBM):
    estimates control outcome `mu_0(x)` and per-treatment doubly-robust pseudo-outcome CATE
    `tau_a(x) = E[Y(a) - Y(0) | x]` on a rolling window, enforcing hard business guardrails.
    """

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        rolling_window: int = 3000,
        refit_every: int = 12,
        warmup_rows: int = 320,
        explore_eps: float = 0.05,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed=seed, feature_map=feature_map)
        self.rolling_window = int(rolling_window)
        self.refit_every = int(refit_every)
        self.warmup_rows = int(warmup_rows)
        self.explore_eps = float(explore_eps)
        p = self.feature_dim + 1
        self._p = p
        self._reg_eye = np.eye(p, dtype=np.float64)
        self._reg_eye[-1, -1] = 1e-6
        self._lam = np.array([self._reg_eye.copy() for _ in range(num_arms)])
        self._b = np.zeros((num_arms, p), dtype=np.float64)
        self._theta = np.zeros((num_arms, p), dtype=np.float64)

        self._mu0_booster: Any | None = None
        self._cate_boosters: list[Any | None] = [None] * num_arms
        self._X_h: list[np.ndarray] = []
        self._a_h: list[np.ndarray] = []
        self._r_h: list[np.ndarray] = []
        self._p_h: list[np.ndarray] = []
        self._rows: int = 0
        self._steps: int = 0
        self._steps_since_fit: int = 0
        self._fitted: bool = False
        self._pulls = np.zeros(num_arms, dtype=np.int64)

    def select_actions(
        self, X: np.ndarray, valid_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        self._steps += 1
        phi = self._standardize(X, update_stats=True)
        n = phi.shape[0]
        vmask = (
            np.ones((n, self.num_arms), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        scores = phi @ self._theta.T
        if self._mu0_booster is not None:
            mu0 = np.asarray(self._mu0_booster.predict(X), dtype=np.float64)
            scores[:, 0] = mu0
            for a in range(1, self.num_arms):
                cb = self._cate_boosters[a]
                if cb is not None:
                    scores[:, a] = mu0 + np.asarray(cb.predict(X), dtype=np.float64)

        greedy = np.argmax(np.where(vmask, scores, -np.inf), axis=1).astype(np.int64)
        actions = greedy.copy()
        props = np.ones(n, dtype=np.float64)
        for i in range(n):
            valid_idx = np.flatnonzero(vmask[i])
            if valid_idx.size <= 1:
                continue
            unp = [int(a) for a in valid_idx if self._pulls[int(a)] < 5]
            if unp:
                actions[i] = unp[(i + self._steps) % len(unp)]
                props[i] = 1.0 / len(unp)
            elif self.rng.uniform() < self.explore_eps:
                actions[i] = int(valid_idx[int(self.rng.integers(0, len(valid_idx)))])
                props[i] = self.explore_eps / len(valid_idx) + (
                    (1.0 - self.explore_eps) if actions[i] == greedy[i] else 0.0
                )
            else:
                props[i] = (1.0 - self.explore_eps) + self.explore_eps / len(valid_idx)
        for a in range(self.num_arms):
            self._pulls[a] += int(np.sum(actions == a))
        return actions, props

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        phi = self._standardize(X, update_stats=False)
        n = phi.shape[0]
        if n == 0:
            return
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                self._lam[a] += phi[m].T @ phi[m]
                self._b[a] += phi[m].T @ rewards[m]
                self._theta[a] = np.linalg.solve(self._lam[a], self._b[a])

        self._X_h.append(np.asarray(X, dtype=np.float64))
        self._a_h.append(np.asarray(actions, dtype=np.int64))
        self._r_h.append(np.asarray(rewards, dtype=np.float64))
        self._p_h.append(np.asarray(propensities, dtype=np.float64))
        self._rows += n
        self._steps_since_fit += 1
        if self._rows < self.warmup_rows or (self._fitted and self._steps_since_fit < self.refit_every):
            return

        X_all = np.vstack(self._X_h)[-self.rolling_window :]
        a_all = np.concatenate(self._a_h)[-self.rolling_window :]
        r_all = np.concatenate(self._r_h)[-self.rolling_window :]
        p_floor = max(1e-3, 0.5 * self.explore_eps / max(self.num_arms, 1))
        p_all = np.clip(np.concatenate(self._p_h)[-self.rolling_window :], p_floor, 1.0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m0 = a_all == 0
            if int(np.sum(m0)) >= 25 and float(np.var(r_all[m0])) > 1e-10:
                mdl0 = LGBMRegressor(
                    n_estimators=50, num_leaves=7, max_depth=4, learning_rate=0.06,
                    reg_lambda=5.0, random_state=self.seed, n_jobs=1, verbose=-1
                )
                mdl0.fit(X_all[m0], r_all[m0])
                self._mu0_booster = mdl0.booster_
                mu0_hat = np.asarray(self._mu0_booster.predict(X_all), dtype=np.float64)

                for a in range(1, self.num_arms):
                    ma = a_all == a
                    if int(np.sum(ma)) < 25 or float(np.var(r_all[ma])) <= 1e-10:
                        self._cate_boosters[a] = None
                        continue
                    mdla = LGBMRegressor(
                        n_estimators=50, num_leaves=7, max_depth=4, learning_rate=0.06,
                        reg_lambda=5.0, random_state=self.seed + a, n_jobs=1, verbose=-1
                    )
                    mdla.fit(X_all[ma], r_all[ma])
                    mua_hat = np.asarray(mdla.booster_.predict(X_all), dtype=np.float64)
                    # Doubly-robust pseudo-outcome for CATE(a vs 0), clipped for variance stability
                    ipw_a = np.where(ma, (r_all - mua_hat) / p_all, 0.0)
                    ipw_0 = np.where(m0, (r_all - mu0_hat) / p_all, 0.0)
                    dr_pseudo = (mua_hat - mu0_hat) + np.clip(ipw_a - ipw_0, -3.0 * np.std(r_all), 3.0 * np.std(r_all))
                    cate_m = LGBMRegressor(
                        n_estimators=40, num_leaves=7, max_depth=4, learning_rate=0.06,
                        reg_lambda=8.0, random_state=self.seed + 100 + a, n_jobs=1, verbose=-1
                    )
                    cate_m.fit(X_all, dr_pseudo)
                    self._cate_boosters[a] = cate_m.booster_
            else:
                self._mu0_booster = None
                self._cate_boosters = [None] * self.num_arms
        self._fitted = True
        self._steps_since_fit = 0


def _unpack_candidate_pairs(
    X: np.ndarray,
    num_arms: int,
    cand_dim: int,
    shared_dim: int,
) -> np.ndarray:
    X_arr = np.asarray(X, dtype=np.float64)
    n, d_tot = X_arr.shape
    d_s = shared_dim if shared_dim > 0 else (d_tot - num_arms * cand_dim)
    if d_s < 0 or num_arms * cand_dim + d_s != d_tot:
        raise ValueError(
            f"Candidate shape mismatch: X={X_arr.shape}, K={num_arms}, cand_dim={cand_dim}, shared={d_s}"
        )
    Z_c = X_arr[:, : num_arms * cand_dim].reshape(n, num_arms, cand_dim)
    if d_s == 0:
        return Z_c
    X_sh = np.broadcast_to(X_arr[:, num_arms * cand_dim :][:, None, :], (n, num_arms, d_s))
    return np.concatenate([Z_c, X_sh], axis=2)


def _update_pair_stats(
    X_pairs: np.ndarray,
    vmask: np.ndarray,
    n_seen: int,
    f_mean: np.ndarray,
    f_m2: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Symmetrically standardize candidate pairs `(N, K, d_pair)` over valid mask rows."""
    n, k, d_pair = X_pairs.shape
    if n == 0:
        return n_seen, f_mean, f_m2, np.empty((0, k, d_pair), dtype=np.float64)
    valid_rows = X_pairs[vmask]
    if valid_rows.shape[0] > 0:
        m = int(valid_rows.shape[0])
        b_mean = np.mean(valid_rows, axis=0)
        b_m2 = np.sum((valid_rows - b_mean[None, :]) ** 2, axis=0)
        if n_seen == 0:
            f_mean = b_mean
            f_m2 = np.maximum(b_m2, 1e-4)
            n_seen = m
        else:
            nn = n_seen + m
            dm = b_mean - f_mean
            f_mean = f_mean + dm * (m / nn)
            f_m2 = f_m2 + b_m2 + (dm**2) * (n_seen * m / nn)
            n_seen = nn
    var = f_m2 / max(n_seen, 1)
    min_scale = np.maximum(1e-2, 1e-2 * np.abs(f_mean))
    scale = np.maximum(np.sqrt(np.maximum(var, 0.0)), min_scale)
    x_std = np.clip((X_pairs.reshape(n * k, d_pair) - f_mean) / scale, -8.0, 8.0).reshape(
        n, k, d_pair
    )
    return n_seen, f_mean, f_m2, x_std


class SharedCandidateLinearBaseline(OnlineBanditBaseline):
    """Permutation-equivariant candidate-feature baseline supporting LinUCB, D-LinUCB,
    Discounted LinTS, and Delay-Adjusted D-LinUCB over shared `(cand, ctx)` features."""

    def __init__(
        self,
        num_arms: int,
        cand_dim: int,
        shared_dim: int = 0,
        mode: str = "dlints",
        seed: int = 0,
        gamma: float = 0.992,
        param: float = 0.2,
        lam: float = 1.0,
    ) -> None:
        d_pair = int(cand_dim) + int(shared_dim)
        super().__init__(num_arms, d_pair, seed=seed)
        self.cand_dim = int(cand_dim)
        self.shared_dim = int(shared_dim)
        self.mode = mode
        self.gamma = float(gamma)
        self.param = float(param)
        self.lam = float(lam)
        p = d_pair + 1
        self._p = p
        self._eye = np.eye(p, dtype=np.float64) * self.lam
        self._V = self._eye.copy()
        self._V_tilde = self._eye.copy()
        self._V_pending = np.zeros((p, p), dtype=np.float64)
        self._pending_grams: deque[np.ndarray] = deque()
        self._b = np.zeros(p, dtype=np.float64)
        self._sigma2_ema: float = 1.0
        self._sigma2_init: bool = False

    def _standardize_pairs(
        self, X_pairs: np.ndarray, vmask: np.ndarray, update_stats: bool
    ) -> np.ndarray:
        n, k, d_pair = X_pairs.shape
        if n == 0:
            return np.empty((0, k, d_pair + 1), dtype=np.float64)
        if update_stats:
            self._n_seen, self._f_mean, self._f_m2, xs = _update_pair_stats(
                X_pairs, vmask, self._n_seen, self._f_mean, self._f_m2
            )
        else:
            var = self._f_m2 / max(self._n_seen, 1)
            min_scale = np.maximum(1e-2, 1e-2 * np.abs(self._f_mean))
            scale = np.maximum(np.sqrt(np.maximum(var, 0.0)), min_scale)
            xs = np.clip((X_pairs.reshape(n * k, d_pair) - self._f_mean) / scale, -8.0, 8.0).reshape(
                n, k, d_pair
            )
        return np.concatenate([xs, np.ones((n, k, 1), dtype=np.float64)], axis=2)

    def _select_from_pairs(
        self, X_pairs: np.ndarray, vmask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        n, k, _ = X_pairs.shape
        if n == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        eff_mask = ActionMask(vmask).valid_mask
        phi_3d = self._standardize_pairs(X_pairs, eff_mask, update_stats=True)
        phi_flat = phi_3d.reshape(n * k, self._p)
        eye_p = np.eye(self._p, dtype=np.float64)
        scale = float(np.sqrt(max(self._sigma2_ema, 1e-8))) if self._sigma2_init else 1.0

        V_inv = np.linalg.solve(self._V, eye_p)
        mu = V_inv @ self._b

        if self.mode == "dlints":
            cov = 0.5 * (V_inv @ self._V_tilde @ V_inv + (V_inv @ self._V_tilde @ V_inv).T)
            cov += 1e-8 * eye_p
            L = np.linalg.cholesky(cov)
            z = self.rng.normal(0.0, 1.0, size=self._p)
            theta_s = mu + (self.param * scale) * (L @ z)
            scores = (phi_flat @ theta_s).reshape(n, k)
        else:
            if self.mode == "linucb":
                cov = V_inv
            elif self.mode == "delay_adj":
                V_inf_inv = np.linalg.solve(self._V + self._V_pending, eye_p)
                cov = V_inf_inv @ self._V_tilde @ V_inf_inv
            else:
                cov = V_inv @ self._V_tilde @ V_inv
            width = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", phi_flat, cov, phi_flat), 1e-12))
            mult = self.param * (1.0 if self.mode == "linucb" else scale)
            scores = (phi_flat @ mu + mult * width).reshape(n, k)

        actions = np.argmax(np.where(eff_mask, scores, -np.inf), axis=1).astype(np.int64)
        if self.mode == "delay_adj":
            phi_ch = phi_3d[np.arange(n), actions]
            gram = phi_ch.T @ phi_ch
            self._pending_grams.append(gram)
            self._V_pending = sum(self._pending_grams, start=np.zeros((self._p, self._p)))
            self._V_pending = 0.5 * (self._V_pending + self._V_pending.T)
        return actions, np.ones(n, dtype=np.float64)

    def select_candidate_actions(
        self,
        X_shared: np.ndarray | None,
        Z_candidates: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        Z_arr = np.asarray(Z_candidates, dtype=np.float64)
        if Z_arr.ndim != 3 or Z_arr.shape[2] != self.cand_dim:
            raise ValueError(f"Expected Z shape (N, K, {self.cand_dim}), got {Z_arr.shape}")
        n, k, _ = Z_arr.shape
        if self.shared_dim > 0:
            if X_shared is None:
                raise ValueError(f"X_shared required for shared_dim={self.shared_dim}")
            X_sh = np.asarray(X_shared, dtype=np.float64)
            if X_sh.ndim == 1:
                X_sh = X_sh.reshape(1, -1)
            if X_sh.shape != (n, self.shared_dim):
                raise ValueError(f"Expected X_shared {(n, self.shared_dim)}, got {X_sh.shape}")
            X_pairs = np.concatenate(
                [Z_arr, np.broadcast_to(X_sh[:, None, :], (n, k, self.shared_dim))], axis=2
            )
        else:
            X_pairs = Z_arr.copy()
        vmask = (
            np.ones((n, k), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        return self._select_from_pairs(X_pairs, vmask)

    def select_actions(
        self, X: np.ndarray, valid_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        X_pairs = _unpack_candidate_pairs(X, self.num_arms, self.cand_dim, self.shared_dim)
        n, k, _ = X_pairs.shape
        vmask = (
            np.ones((n, k), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        return self._select_from_pairs(X_pairs, vmask)

    def update_from_pairs(
        self,
        X_shared: np.ndarray | None,
        Z_candidates: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
    ) -> None:
        Z_arr = np.asarray(Z_candidates, dtype=np.float64)
        n = Z_arr.shape[0]
        if n == 0:
            return
        if self.mode == "delay_adj" and self._pending_grams:
            self._pending_grams.popleft()
            if not self._pending_grams:
                self._V_pending.fill(0.0)
            else:
                self._V_pending = sum(self._pending_grams, start=np.zeros((self._p, self._p)))
                self._V_pending = 0.5 * (self._V_pending + self._V_pending.T)
        chosen_z = Z_arr[np.arange(n), actions]
        if self.shared_dim > 0 and X_shared is not None:
            X_sh = np.asarray(X_shared, dtype=np.float64).reshape(n, self.shared_dim)
            chosen = np.hstack([chosen_z, X_sh])
        else:
            chosen = chosen_z
        self._update_chosen(chosen, np.asarray(rewards, dtype=np.float64).reshape(n))

    def _update_chosen(self, chosen: np.ndarray, rewards: np.ndarray) -> None:
        n = chosen.shape[0]
        if n == 0:
            return
        var = self._f_m2 / max(self._n_seen, 1)
        min_scale = np.maximum(1e-2, 1e-2 * np.abs(self._f_mean))
        scale_f = np.maximum(np.sqrt(np.maximum(var, 0.0)), min_scale)
        X_c = np.clip((chosen - self._f_mean) / scale_f, -8.0, 8.0)
        phi = np.hstack([X_c, np.ones((n, 1), dtype=np.float64)])

        th = np.linalg.solve(self._V, self._b)
        preds = phi @ th
        mse = float(np.mean((rewards - preds) ** 2))
        if not self._sigma2_init:
            self._sigma2_ema = max(mse, 1e-8)
            self._sigma2_init = True
        else:
            rho = float(2.0 ** (-n / 200.0))
            self._sigma2_ema = max(rho * self._sigma2_ema + (1.0 - rho) * mse, 1e-8)

        if self.mode == "linucb":
            self._V += phi.T @ phi
            self._b += phi.T @ rewards
        else:
            gn = float(self.gamma**n)
            g2n = float((self.gamma**2) ** n)
            exps = np.arange(n - 1, -1, -1, dtype=np.float64)
            w1 = np.power(self.gamma, exps)
            w2 = np.power(self.gamma**2, exps)
            self._V = gn * self._V + (1.0 - gn) * self._eye + (phi.T * w1[None, :]) @ phi
            self._V_tilde = (
                g2n * self._V_tilde + (1.0 - g2n) * self._eye + (phi.T * w2[None, :]) @ phi
            )
            self._b = gn * self._b + (phi.T * (w1 * rewards)[None, :]).sum(axis=1)

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        _ = propensities
        X_pairs = _unpack_candidate_pairs(X, self.num_arms, self.cand_dim, self.shared_dim)
        n = X_pairs.shape[0]
        if n == 0:
            return
        if self.mode == "delay_adj" and self._pending_grams:
            self._pending_grams.popleft()
            if not self._pending_grams:
                self._V_pending.fill(0.0)
            else:
                self._V_pending = sum(self._pending_grams, start=np.zeros((self._p, self._p)))
                self._V_pending = 0.5 * (self._V_pending + self._V_pending.T)
        chosen = X_pairs[np.arange(n), actions]
        self._update_chosen(chosen, np.asarray(rewards, dtype=np.float64).reshape(n))


class SharedCandidateVWSquareCBBaseline(OnlineBanditBaseline):
    """Vowpal Wabbit `--cb_explore_adf --squarecb` over native ADF candidate-feature lines
    with true `-q sc` interaction when shared context features are present."""

    def __init__(
        self,
        num_arms: int,
        cand_dim: int,
        shared_dim: int = 0,
        seed: int = 0,
        gamma_scale: float = 12.0,
        learning_rate: float = 0.25,
    ) -> None:
        d_pair = int(cand_dim) + int(shared_dim)
        super().__init__(num_arms, d_pair, seed=seed)
        self.cand_dim = int(cand_dim)
        self.shared_dim = int(shared_dim)
        q_flag = "-q sc " if self.shared_dim > 0 else ""
        self._vw = VWWorkspace(
            f"--cb_explore_adf --squarecb --gamma_scale {float(gamma_scale)} "
            f"-l {float(learning_rate)} {q_flag}--quiet --random_seed {self.seed}"
        )
        self._r_mean: float = 0.0
        self._r_var: float = 1.0
        self._r_seen: int = 0

    def _scale_reward(self, r_arr: np.ndarray) -> np.ndarray:
        if self._r_seen == 0:
            if r_arr.size >= 4:
                med = float(np.median(r_arr))
                mad = 1.4826 * float(np.median(np.abs(r_arr - med)))
                std0 = max(mad, float(np.std(r_arr)) if mad < 1e-8 else mad, 1e-3)
            else:
                med = float(np.mean(r_arr))
                std0 = max(float(np.std(r_arr)), 1e-3)
            self._r_mean = med
            self._r_var = std0**2
        else:
            r_std_prev = max(float(np.sqrt(max(self._r_var, 1e-8))), 1e-3)
            r_c = np.clip(r_arr - self._r_mean, -4.0 * r_std_prev, 4.0 * r_std_prev) + self._r_mean
            rho = float(2.0 ** (-len(r_arr) / 300.0))
            b_mean = float(np.mean(r_c))
            b_var = float(np.mean((r_c - self._r_mean) ** 2))
            self._r_mean = rho * self._r_mean + (1.0 - rho) * b_mean
            self._r_var = max(rho * self._r_var + (1.0 - rho) * b_var, 1e-6)
        self._r_seen += len(r_arr)
        scale = max(float(np.sqrt(max(self._r_var, 1e-8))), 1e-3)
        return np.clip(0.5 + (r_arr - self._r_mean) / (5.0 * scale), 0.0, 1.0)

    def _standardize_pairs(
        self, X_pairs: np.ndarray, vmask: np.ndarray, update_stats: bool
    ) -> np.ndarray:
        n, k, d_pair = X_pairs.shape
        if n == 0:
            return np.empty((0, k, d_pair), dtype=np.float64)
        if update_stats:
            self._n_seen, self._f_mean, self._f_m2, xs = _update_pair_stats(
                X_pairs, vmask, self._n_seen, self._f_mean, self._f_m2
            )
            return xs
        var = self._f_m2 / max(self._n_seen, 1)
        min_scale = np.maximum(1e-2, 1e-2 * np.abs(self._f_mean))
        scale = np.maximum(np.sqrt(np.maximum(var, 0.0)), min_scale)
        return np.clip((X_pairs.reshape(n * k, d_pair) - self._f_mean) / scale, -8.0, 8.0).reshape(
            n, k, d_pair
        )

    def _format_lines(
        self,
        x_row_pairs: np.ndarray,
        valid_row: np.ndarray,
        labeled_arm: int | None = None,
        cost: float = 0.0,
        prob: float = 1.0,
    ) -> list[str]:
        if self.shared_dim > 0:
            sh = x_row_pairs[0, self.cand_dim :]
            sh_feats = " ".join(
                f"s{j}:{float(v):.5f}" for j, v in enumerate(sh) if abs(float(v)) > 1e-6
            )
            lines = [f"shared |s {sh_feats or 'const:1'}"]
        else:
            lines = ["shared |s const:1"]
        k_cur = x_row_pairs.shape[0]
        for a in range(k_cur):
            if not valid_row[a]:
                continue
            cand = x_row_pairs[a, : self.cand_dim]
            feats = " ".join(
                f"c{j}:{float(v):.5f}" for j, v in enumerate(cand) if abs(float(v)) > 1e-6
            )
            prefix = ""
            if labeled_arm is not None and a == labeled_arm:
                prefix = f"0:{cost:.6f}:{max(prob, 1e-4):.6f} "
            lines.append(f"{prefix}|c {feats or 'c_bias:1'}")
        return lines

    def _select_from_pairs(
        self, X_pairs: np.ndarray, vmask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        n, k, _ = X_pairs.shape
        if n == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        eff_mask = ActionMask(vmask).valid_mask
        Xs = self._standardize_pairs(X_pairs, eff_mask, update_stats=True)
        actions = np.empty(n, dtype=np.int64)
        props = np.empty(n, dtype=np.float64)
        for i in range(n):
            valid_idx = np.flatnonzero(eff_mask[i])
            if valid_idx.size == 1:
                actions[i] = int(valid_idx[0])
                props[i] = 1.0
                continue
            probs = np.maximum(
                np.asarray(self._vw.predict(self._format_lines(Xs[i], eff_mask[i]))), 1e-6
            )
            probs /= float(np.sum(probs))
            c_loc = int(self.rng.choice(len(valid_idx), p=probs))
            actions[i] = int(valid_idx[c_loc])
            props[i] = float(probs[c_loc])
        return actions, props

    def select_candidate_actions(
        self,
        X_shared: np.ndarray | None,
        Z_candidates: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        Z_arr = np.asarray(Z_candidates, dtype=np.float64)
        if Z_arr.ndim != 3 or Z_arr.shape[2] != self.cand_dim:
            raise ValueError(f"Expected Z shape (N, K, {self.cand_dim}), got {Z_arr.shape}")
        n, k, _ = Z_arr.shape
        if self.shared_dim > 0:
            if X_shared is None:
                raise ValueError(f"X_shared required for shared_dim={self.shared_dim}")
            X_sh = np.asarray(X_shared, dtype=np.float64)
            if X_sh.ndim == 1:
                X_sh = X_sh.reshape(1, -1)
            X_pairs = np.concatenate(
                [Z_arr, np.broadcast_to(X_sh[:, None, :], (n, k, self.shared_dim))], axis=2
            )
        else:
            X_pairs = Z_arr.copy()
        vmask = (
            np.ones((n, k), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        return self._select_from_pairs(X_pairs, vmask)

    def select_actions(
        self, X: np.ndarray, valid_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        X_pairs = _unpack_candidate_pairs(X, self.num_arms, self.cand_dim, self.shared_dim)
        n, k, _ = X_pairs.shape
        vmask = (
            np.ones((n, k), dtype=np.bool_)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=np.bool_)
        )
        return self._select_from_pairs(X_pairs, vmask)

    def update(
        self,
        X: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        propensities: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> None:
        X_pairs = _unpack_candidate_pairs(X, self.num_arms, self.cand_dim, self.shared_dim)
        n, k, _ = X_pairs.shape
        if n == 0:
            return
        eff_mask = (
            np.ones((n, k), dtype=np.bool_)
            if valid_mask is None
            else ActionMask(np.asarray(valid_mask, dtype=np.bool_)).valid_mask
        )
        Xs = self._standardize_pairs(X_pairs, eff_mask, update_stats=False)
        norm_r = self._scale_reward(np.asarray(rewards, dtype=np.float64).reshape(-1))
        for i in range(n):
            a_i = int(actions[i])
            if not eff_mask[i, a_i]:
                continue
            cost = 1.0 - float(norm_r[i])
            self._vw.learn(self._format_lines(Xs[i], eff_mask[i], a_i, cost, float(propensities[i])))
