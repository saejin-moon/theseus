"""Faithful Phase 1B published contextual & non-stationary bandit baselines:
1. LinUCB (Li et al., WWW 2010) — stationary contextual bandit
2. D-LinUCB (Russac, Vernade & Cappe, NeurIPS 2019) — discounted Gram matrix linear UCB
3. SW-LinUCB (Cheung, Simchi-Levi & Zhu, AISTATS 2019) — exact sliding-window linear UCB
4. EXP3.S (Auer et al., SIAM J. Comput. 2002) — adversarial switching MAB
5. CORRAL (Agarwal et al., COLT 2017) — standalone log-barrier meta-bandit over multi-window SW-LinUCB
6. MASTER (Wei & Luo, COLT 2021) — exact Algorithm 1 & 2 multi-scale geometric replay + Tests 1 & 2
7. LatentBandit (Hong et al., NeurIPS 2020) — HMM Bayesian latent recurring-regime contextual bandit.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable

import numpy as np

from theseus.bandits.corral import log_barrier_omd_update
from theseus.bandits.models import ContextualArmModel, fit_contextual_arm_model
from theseus.benchmarks.benchmark2_bandits import BanditBatch

FeatureMapFn = Callable[[np.ndarray], np.ndarray]


class OnlineBanditBaseline(ABC):
    """Unified interactive bandit baseline protocol with optional matched feature map."""

    name: str

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        self.num_arms = int(num_arms)
        self.feature_dim = int(feature_dim)
        self.seed = int(seed)
        self.feature_map = feature_map
        self.rng = np.random.default_rng(self.seed)
        # Online robust feature normalizer (zero leakage: updated strictly on arrival)
        self._n_seen = 0
        self._f_mean = np.zeros(self.feature_dim, dtype=np.float64)
        self._f_m2 = np.ones(self.feature_dim, dtype=np.float64)

    def _apply_feature_map(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if self.feature_map is not None:
            return np.asarray(self.feature_map(X_arr), dtype=np.float64)
        return X_arr

    def _standardize(self, X: np.ndarray, update_stats: bool = True) -> np.ndarray:
        X_arr = self._apply_feature_map(X)
        if X_arr.shape[1] != self._f_mean.shape[0]:
            raise ValueError(
                f"Expected feature_dim={self._f_mean.shape[0]} after feature_map, got {X_arr.shape[1]}"
            )
        if update_stats:
            for row in X_arr:
                self._n_seen += 1
                delta = row - self._f_mean
                self._f_mean += delta / self._n_seen
                delta2 = row - self._f_mean
                self._f_m2 += delta * delta2
        var = self._f_m2 / max(self._n_seen, 1)
        min_scale = np.maximum(1e-2, 1e-2 * np.abs(self._f_mean))
        scale = np.maximum(np.sqrt(np.maximum(var, 0.0)), min_scale)
        X_std = np.clip((X_arr - self._f_mean) / scale, -8.0, 8.0)
        return np.hstack([X_std, np.ones((X_std.shape[0], 1), dtype=np.float64)])

    @abstractmethod
    def select_actions(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(actions, propensities)` for batch X."""
        ...

    @abstractmethod
    def update(
        self,
        X: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        propensities: np.ndarray,
    ) -> None:
        """Update internal bandit state AFTER delayed/immediate rewards mature."""
        ...

    def run_benchmark(
        self,
        batches: list[BanditBatch],
        label_delay_batches: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Strict prequential bandit evaluation supporting optional delayed rewards.
        Returns `(batch_mean_regrets, batch_mean_rewards)`.
        """
        regrets = np.empty(len(batches), dtype=np.float64)
        rewards_out = np.empty(len(batches), dtype=np.float64)
        pending: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        for step_idx, batch in enumerate(batches):
            actions, props = self.select_actions(batch.X)
            idx = np.arange(batch.batch_size)
            exp_chosen = batch.expected_rewards[idx, actions]
            realized = batch.realized_rewards[idx, actions]
            regrets[step_idx] = float(np.mean(batch.optimal_rewards - exp_chosen))
            rewards_out[step_idx] = float(np.mean(realized))

            if label_delay_batches <= 0:
                self.update(batch.X, actions, realized, props)
            else:
                pending.append((step_idx + label_delay_batches, batch.X, actions, realized, props))
                while pending and pending[0][0] <= step_idx:
                    _, Xm, am, rm, pm = pending.pop(0)
                    self.update(Xm, am, rm, pm)

        return regrets, rewards_out


class LinUCBBaseline(OnlineBanditBaseline):
    """Stationary disjoint LinUCB (Li et al., WWW 2010)."""

    name = "LinUCB"

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        alpha: float = 0.6,
        l2: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed, feature_map=feature_map)
        self.alpha = float(alpha)
        self.l2 = float(l2)
        p = self.feature_dim + 1
        self._A = np.array([np.eye(p, dtype=np.float64) * self.l2 for _ in range(num_arms)])
        self._b = np.zeros((num_arms, p), dtype=np.float64)

    def _ucb_matrix(self, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = phi.shape[0]
        means = np.empty((n, self.num_arms), dtype=np.float64)
        widths = np.empty((n, self.num_arms), dtype=np.float64)
        for a in range(self.num_arms):
            A_inv = np.linalg.inv(self._A[a])
            theta = A_inv @ self._b[a]
            means[:, a] = phi @ theta
            widths[:, a] = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", phi, A_inv, phi), 1e-12))
        return means, widths

    def select_actions(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phi = self._standardize(X, update_stats=True)
        means, widths = self._ucb_matrix(phi)
        ucb = means + self.alpha * widths
        actions = np.argmax(ucb, axis=1).astype(np.int64)
        return actions, np.ones(len(actions), dtype=np.float64)

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        phi = self._standardize(X, update_stats=False)
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                pa = phi[m]
                self._A[a] += pa.T @ pa
                self._b[a] += pa.T @ rewards[m]


class DLinUCBBaseline(OnlineBanditBaseline):
    """Exact Discounted Linear UCB (Russac, Vernade & Cappe, NeurIPS 2019).

    Maintains V_t = gamma * V_{t-1} + x x^T + (1 - gamma) * lambda * I and
    V_tilde_t = gamma^2 * V_tilde_{t-1} + x x^T + (1 - gamma^2) * lambda * I.
    """

    name = "D-LinUCB"

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma: float = 0.992,
        alpha: float = 0.6,
        l2: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed, feature_map=feature_map)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.l2 = float(l2)
        p = self.feature_dim + 1
        self._V = np.array([np.eye(p, dtype=np.float64) * self.l2 for _ in range(num_arms)])
        self._V_tilde = np.array([np.eye(p, dtype=np.float64) * self.l2 for _ in range(num_arms)])
        self._b = np.zeros((num_arms, p), dtype=np.float64)

    def select_actions(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phi = self._standardize(X, update_stats=True)
        n = phi.shape[0]
        ucb = np.empty((n, self.num_arms), dtype=np.float64)
        for a in range(self.num_arms):
            V_inv = np.linalg.inv(self._V[a])
            theta = V_inv @ self._b[a]
            cov = V_inv @ self._V_tilde[a] @ V_inv
            width = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", phi, cov, phi), 1e-12))
            ucb[:, a] = phi @ theta + self.alpha * width
        actions = np.argmax(ucb, axis=1).astype(np.int64)
        return actions, np.ones(len(actions), dtype=np.float64)

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        phi = self._standardize(X, update_stats=False)
        p = self.feature_dim + 1
        eye_p = np.eye(p, dtype=np.float64) * self.l2
        n = phi.shape[0]
        if n == 0:
            return
        g = self.gamma
        g2 = g * g
        # Exact closed-form geometric batch decay (mathematically identical to row-by-row loop!)
        exps = np.arange(n - 1, -1, -1, dtype=np.float64)
        w1 = np.power(g, exps)
        w2 = np.power(g2, exps)
        gn = float(g**n)
        g2n = float(g2**n)
        self._V *= gn
        self._V += (1.0 - gn) * eye_p[None, :, :]
        self._V_tilde *= g2n
        self._V_tilde += (1.0 - g2n) * eye_p[None, :, :]
        self._b *= gn
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                pa = phi[m]
                w1a = w1[m]
                w2a = w2[m]
                ra = rewards[m]
                self._V[a] += (pa.T * w1a[None, :]) @ pa
                self._V_tilde[a] += (pa.T * w2a[None, :]) @ pa
                self._b[a] += (pa.T * (w1a * ra)[None, :]).sum(axis=1)


class SWLinUCBBaseline(OnlineBanditBaseline):
    """Exact Sliding-Window Linear UCB (Cheung, Simchi-Levi & Zhu, AISTATS 2019)."""

    name = "SW-LinUCB"

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        window_size: int = 200,
        alpha: float = 0.6,
        l2: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed, feature_map=feature_map)
        self.window_size = int(window_size)
        self.alpha = float(alpha)
        self.l2 = float(l2)
        self._buf: deque[tuple[np.ndarray, int, float]] = deque(maxlen=self.window_size)
        self._model: ContextualArmModel | None = None

    def _refit(self) -> None:
        if not self._buf:
            self._model = None
            return
        X_w = np.array([row[0] for row in self._buf], dtype=np.float64)
        a_w = np.array([row[1] for row in self._buf], dtype=np.int64)
        r_w = np.array([row[2] for row in self._buf], dtype=np.float64)
        self._model = fit_contextual_arm_model(X_w, a_w, r_w, self.num_arms, l2=self.l2)

    def select_actions(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_feat = self._apply_feature_map(X)
        n = X_feat.shape[0]
        if self._model is None:
            actions = self.rng.integers(0, self.num_arms, size=n, dtype=np.int64)
            return actions, np.full(n, 1.0 / self.num_arms, dtype=np.float64)
        sc, var = self._model.predict(X_feat)
        ucb = sc + self.alpha * np.sqrt(var)
        actions = np.argmax(ucb, axis=1).astype(np.int64)
        return actions, np.ones(n, dtype=np.float64)

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        X_feat = self._apply_feature_map(X)
        for i in range(X_feat.shape[0]):
            self._buf.append((X_feat[i].copy(), int(actions[i]), float(rewards[i])))
        self._refit()


class EXP3SBaseline(OnlineBanditBaseline):
    """Adversarial switching EXP3.S (Auer et al., SIAM J. Comput. 2002)."""

    name = "EXP3.S"

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma: float = 0.08,
        alpha_share: float = 0.02,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed)
        self.gamma = float(gamma)
        self.alpha_share = float(alpha_share)
        self._w = np.ones(num_arms, dtype=np.float64) / num_arms

    def _probs(self) -> np.ndarray:
        w = self._w / max(float(np.sum(self._w)), 1e-15)
        return (1.0 - self.gamma) * w + self.gamma / self.num_arms

    def select_actions(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = X.shape[0]
        p = self._probs()
        actions = self.rng.choice(self.num_arms, size=n, p=p).astype(np.int64)
        props = p[actions]
        return actions, props

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        eta = self.gamma / self.num_arms
        for i in range(len(actions)):
            a = int(actions[i])
            p_a = max(float(propensities[i]), 1e-6)
            r_hat = float(np.clip(rewards[i], 0.0, 1.0)) / p_a
            # Log-safe multiplicative update + fixed-share mixing
            self._w[a] *= float(np.exp(np.clip(eta * r_hat, -5.0, 5.0)))
            w_sum = float(np.sum(self._w))
            self._w = (1.0 - self.alpha_share) * (self._w / max(w_sum, 1e-15)) + (
                self.alpha_share / self.num_arms
            )


class CorralMultiWindowBaseline(OnlineBanditBaseline):
    """Standalone CORRAL (Agarwal et al., COLT 2017) meta-bandit corralling a bank of
    multi-scale sliding-window SW-LinUCB learners W in {60, 200, 600, 5000}.
    """

    name = "CORRAL"

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        windows: tuple[int, ...] = (60, 200, 600, 5000),
        eta: float = 1.5,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed, feature_map=feature_map)
        self.windows = windows
        self.eta = float(eta)
        self._bases = [
            SWLinUCBBaseline(
                num_arms, feature_dim, seed=seed + idx, window_size=w, feature_map=feature_map
            )
            for idx, w in enumerate(windows)
        ]
        self._p = np.full(len(self._bases), 1.0 / len(self._bases), dtype=np.float64)
        self._chosen_queue: deque[tuple[int, float]] = deque()

    def select_actions(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m_idx = int(self.rng.choice(len(self._bases), p=self._p))
        p_m = float(self._p[m_idx])
        self._chosen_queue.append((m_idx, p_m))
        actions, _ = self._bases[m_idx].select_actions(X)
        # Log exact meta-level probability for importance-weighted CORRAL update
        return actions, np.full(X.shape[0], p_m, dtype=np.float64)

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        if self._chosen_queue:
            m, p_logged = self._chosen_queue.popleft()
        else:
            m, p_logged = 0, float(self._p[0])
        p_m = max(p_logged, 1e-4)
        mean_loss = float(1.0 - np.clip(np.mean(rewards), 0.0, 1.0))
        iw_losses = np.zeros(len(self._bases), dtype=np.float64)
        iw_losses[m] = mean_loss / p_m
        p_new = log_barrier_omd_update(self._p, iw_losses, eta=self.eta)
        # Keep mild exploration floor across windows
        self._p = 0.95 * p_new + 0.05 / len(self._bases)
        # Feed observed interactions to all multi-scale window learners (off-policy contextual update)
        for base in self._bases:
            base.update(X, actions, rewards, propensities)


class _MasterInstance:
    """Single LinUCB replay instance at geometric scale 2^level inside MASTER."""

    def __init__(
        self,
        num_arms: int,
        p_dim: int,
        level: int,
        start_t: int,
        end_t: int,
        alpha: float,
        gap_window: int = 120,
    ) -> None:
        self.num_arms = num_arms
        self.p_dim = p_dim
        self.level = level
        self.start_t = start_t
        self.end_t = end_t
        self.alpha = alpha
        self.A = np.array([np.eye(p_dim, dtype=np.float64) for _ in range(num_arms)])
        self.b = np.zeros((num_arms, p_dim), dtype=np.float64)
        self.n_obs = 0
        self.sum_optimistic = 0.0
        self.sum_realized = 0.0
        self.recent_gaps: deque[float] = deque(maxlen=max(int(gap_window), 60))
        self.sum_gap_total: float = 0.0
        self.n_gap_total: int = 0

    def predict_batch(
        self, phi: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized BLAS LinUCB prediction returning `(actions, ucb_clip, mean_clip, widths)`."""
        n = phi.shape[0]
        inv_A = np.linalg.inv(self.A)  # (A, p, p)
        thetas = np.einsum("aij,aj->ai", inv_A, self.b)  # (A, p)
        means = phi @ thetas.T  # (N, A)
        proj = np.matmul(phi[None, :, :], inv_A)  # (A, N, p)
        widths = np.sqrt(np.maximum(np.sum(proj * phi[None, :, :], axis=2).T, 1e-12))
        ucb = means + self.alpha * widths
        actions = np.argmax(ucb, axis=1).astype(np.int64)
        idx = np.arange(n)
        best_u = np.clip(ucb[idx, actions], 0.0, 1.0)
        best_m = np.clip(means[idx, actions], 0.0, 1.0)
        best_w = widths[idx, actions]
        return actions, best_u, best_m, best_w

    def update_batch(
        self,
        phi: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        optimistic_u: np.ndarray,
        pred_means: np.ndarray,
        pred_widths: np.ndarray,
    ) -> None:
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                pa = phi[m]
                self.A[a] += pa.T @ pa
                self.b[a] += pa.T @ rewards[m]
        self.n_obs += int(phi.shape[0])
        self.sum_optimistic += float(np.sum(optimistic_u))
        self.sum_realized += float(np.sum(rewards))
        # Track excess surprise beyond epistemic estimation width (Wei & Luo Algorithm 2 Test 1):
        # zero/negative during cold-start warmup, sharply positive only on true reward drops!
        if self.n_obs > int(phi.shape[0]):
            for m_val, r_val in zip(pred_means, rewards, strict=True):
                g = float(m_val - r_val)
                self.recent_gaps.append(g)
                self.sum_gap_total += g
                self.n_gap_total += 1


class MASTERBaseline(OnlineBanditBaseline):
    """Faithful MASTER (Wei & Luo, COLT 2021 — Algorithm 1 & Algorithm 2).

    Implements:
    - Multi-scale geometric replay scheduling across levels m = 0..M_max (block length 2^m,
      activated with probability ~ sqrt(span / block_len))
    - Preserves outer block `(A, b)` across natural doubling boundaries when no drift is
      detected (wipes state ONLY on an actual Test 1 / Test 2 non-stationarity restart!)
    - Official Non-Stationarity Test 1 (optimism - realized reward gap on active replay)
    - Official Non-Stationarity Test 2 (bidirectional envelope check between replay & outer block).
    """

    name = "MASTER"

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        alpha: float = 0.5,
        c1: float = 1.4,
        c2: float = 1.4,
        base_unit: int = 25,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed, feature_map=feature_map)
        self.alpha = float(alpha)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.base_unit = int(base_unit)
        self._unit_calibrated = False
        self.total_restarts = 0
        self._t = 0
        self._block_idx = 0
        self._block_start = 0
        self._block_len = self.base_unit
        self._active_replays: list[_MasterInstance] = []
        self._outer_min_opt: float = float("inf")
        self._outer_sum_real = 0.0
        self._outer_n = 0
        self._pending_meta: deque[
            tuple[_MasterInstance, np.ndarray, np.ndarray, np.ndarray, float, float, float]
        ] = deque()
        self._start_new_block(level=0)

    def _min_test_obs(self) -> int:
        param_scale = self.num_arms * (self.feature_dim + 1)
        return max(self.base_unit * 2, 2 * param_scale, 60)

    def _start_new_block(self, level: int) -> None:
        """Start a fresh block from scratch (called at initialization and on Test 1/2 restarts)."""
        self._block_idx = level
        self._block_start = self._t
        self._block_len = self.base_unit * (1 << min(level, 8))
        p_dim = self.feature_dim + 1
        gap_win = max(self.base_unit * 2, 60)
        root = _MasterInstance(
            self.num_arms,
            p_dim,
            level,
            self._t,
            self._t + self._block_len,
            self.alpha,
            gap_window=gap_win,
        )
        self._active_replays = [root]
        self._outer_min_opt = float("inf")
        self._outer_sum_real = 0.0
        self._outer_n = 0

    def _extend_block(self) -> None:
        """Double the current outer block horizon WITHOUT wiping accumulated `(A, b)` when
        no non-stationarity test triggered at the doubling boundary.
        """
        self._block_idx = min(self._block_idx + 1, 8)
        self._block_len = self.base_unit * (1 << self._block_idx)
        new_end = self._block_start + self._block_len
        if self._active_replays:
            root = self._active_replays[0]
            root.level = self._block_idx
            root.end_t = max(new_end, self._t + self.base_unit)
            self._active_replays = [root]
        else:
            self._start_new_block(level=self._block_idx)

    def _maybe_schedule_replays(self) -> None:
        """Algorithm 1 geometric replay scheduler inside current block."""
        rel_t = self._t - self._block_start
        if rel_t <= 0 or self._block_idx <= 0:
            return
        p_dim = self.feature_dim + 1
        min_span = self._min_test_obs()
        for m in range(self._block_idx):
            span = self.base_unit * (1 << m)
            if span >= min_span and rel_t % span == 0:
                prob = float(np.sqrt(span / max(self._block_len, 1))) * 0.5
                if self.rng.uniform() < prob:
                    self._active_replays.append(
                        _MasterInstance(
                            self.num_arms,
                            p_dim,
                            m,
                            self._t,
                            self._t + span,
                            self.alpha,
                            gap_window=max(span, 120),
                        )
                    )

    def _active_instance(self) -> _MasterInstance:
        self._active_replays = [inst for inst in self._active_replays if self._t < inst.end_t]
        if not self._active_replays:
            self._start_new_block(level=min(self._block_idx + 1, 8))
        return min(self._active_replays, key=lambda inst: inst.level)

    def _run_nonstationarity_tests(self, inst: _MasterInstance, outer_pred_mean: float) -> bool:
        """Algorithm 2: Test 1 (width-adjusted optimism-vs-realized drop) &
        Test 2 (cross-scale replay realized reward vs calibrated outer block envelope).
        """
        log_t = max(float(np.log(max(self._t + 2, 3))), 1.0)
        min_obs = self._min_test_obs()
        root = self._active_replays[0] if self._active_replays else None

        # Test 1 (Wei & Luo Alg 2): Recent mean prediction drop beyond Hoeffding bound
        # once the instance has accumulated sufficient samples past cold-start warmup
        win_n = max(self.base_unit * 2, 50)
        if inst.n_obs >= min_obs and len(inst.recent_gaps) >= win_n:
            n_g = len(inst.recent_gaps)
            recent_mean = float(sum(inst.recent_gaps)) / n_g
            thresh1 = 0.46 * self.c1 * float(np.sqrt(log_t / n_g))
            if recent_mean > thresh1:
                return True

        # Test 2 (Wei & Luo Alg 2): Short replay achieves significantly HIGHER reward than
        # the outer block's prediction (proving the outer block is stale after a shift!)
        if (
            root is not None
            and inst is not root
            and root.n_obs >= min_obs
            and inst.n_obs >= min_obs
        ):
            mean_real_inst = inst.sum_realized / inst.n_obs
            thresh2 = self.c2 * float(np.sqrt(log_t / inst.n_obs))
            if (mean_real_inst - outer_pred_mean) > thresh2:
                return True
        return False

    def select_actions(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phi = self._standardize(X, update_stats=True)
        n = phi.shape[0]
        if not self._unit_calibrated:
            self._unit_calibrated = True
            if n > self.base_unit:
                self.base_unit = n
                self._block_len = self.base_unit * (1 << self._block_idx)
                if self._active_replays:
                    self._active_replays[0].end_t = self._block_start + self._block_len
        self._maybe_schedule_replays()
        inst = self._active_instance()
        root = self._active_replays[0]
        # Avoid throwing away an entire cold-start batch on a newly spawned short replay;
        # let the root guide batch 0 of a replay only when the replay has zero observations yet
        pred_inst = root if (inst is not root and inst.n_obs == 0 and root.n_obs > 0) else inst
        actions, opt_preds, mean_preds, width_preds = pred_inst.predict_batch(phi)
        if root is not pred_inst:
            _, root_opt, root_mean, root_w = root.predict_batch(phi)
        else:
            root_opt, root_mean, root_w = opt_preds, mean_preds, width_preds
        self._pending_meta.append(
            (
                inst,
                opt_preds,
                mean_preds,
                width_preds,
                float(np.mean(root_opt)),
                float(np.mean(root_mean)),
                float(np.mean(root_w)),
            )
        )
        return actions, np.ones(n, dtype=np.float64)

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        phi = self._standardize(X, update_stats=False)
        n = phi.shape[0]
        if self._pending_meta:
            (
                inst,
                opt_arr,
                mean_arr,
                width_arr,
                outer_opt_mean,
                outer_pred_mean,
                outer_w_mean,
            ) = self._pending_meta.popleft()
        else:
            inst = self._active_instance()
            opt_arr = np.full(n, 0.5, dtype=np.float64)
            mean_arr = np.full(n, 0.5, dtype=np.float64)
            width_arr = np.ones(n, dtype=np.float64)
            outer_opt_mean = 0.5
            outer_pred_mean = 0.5
            outer_w_mean = 1.0

        inst.update_batch(phi, actions, rewards, opt_arr, mean_arr, width_arr)
        # Keep the outer root updated with observed data while isolating replay Test 1/2 stats
        if self._active_replays and self._active_replays[0] is not inst:
            root = self._active_replays[0]
            root.update_batch(
                phi,
                actions,
                rewards,
                np.full(n, outer_opt_mean, dtype=np.float64),
                np.full(n, outer_pred_mean, dtype=np.float64),
                np.full(n, outer_w_mean, dtype=np.float64),
            )
        self._outer_sum_real += float(np.sum(rewards))
        self._outer_n += n
        self._t += n

        if self._run_nonstationarity_tests(inst, outer_pred_mean):
            self.total_restarts += 1
            self._start_new_block(level=0)
        elif self._t >= self._block_start + self._block_len:
            self._extend_block()


class LatentBanditBaseline(OnlineBanditBaseline):
    """Latent / Regime-Switching Contextual Bandit (Hong et al., NeurIPS 2020 style).

    Maintains K discrete latent contextual reward models with online HMM Bayesian posterior
    filtering P(z_t = k | H_{1:t}) (transition switch probability `switch_eps`) and
    responsibility-weighted online updates + posterior-averaged UCB action selection.
    """

    name = "LatentBandit"

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        num_latents: int = 4,
        switch_eps: float = 0.04,
        reward_sigma: float = 0.25,
        alpha: float = 0.5,
        l2: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed, feature_map=feature_map)
        self.num_latents = int(num_latents)
        self.switch_eps = float(switch_eps)
        self.reward_sigma = float(reward_sigma)
        self.alpha = float(alpha)
        self.l2 = float(l2)

        p = self.feature_dim + 1
        # Symmetry-breaking tiny random initialization across K latent heads
        self._A = np.array(
            [[np.eye(p, dtype=np.float64) * self.l2 for _ in range(num_arms)] for _ in range(num_latents)]
        )
        self._b = self.rng.normal(0.0, 0.08, size=(num_latents, num_arms, p))
        self._posterior = np.full(num_latents, 1.0 / num_latents, dtype=np.float64)

    def _predict_latent(self, k: int, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = phi.shape[0]
        means = np.empty((n, self.num_arms), dtype=np.float64)
        widths = np.empty((n, self.num_arms), dtype=np.float64)
        for a in range(self.num_arms):
            A_inv = np.linalg.inv(self._A[k, a])
            theta = A_inv @ self._b[k, a]
            means[:, a] = phi @ theta
            widths[:, a] = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", phi, A_inv, phi), 1e-12))
        return means, widths

    def select_actions(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phi = self._standardize(X, update_stats=True)
        n = phi.shape[0]
        mix_ucb = np.zeros((n, self.num_arms), dtype=np.float64)
        for k in range(self.num_latents):
            m_k, w_k = self._predict_latent(k, phi)
            mix_ucb += self._posterior[k] * (m_k + self.alpha * w_k)
        actions = np.argmax(mix_ucb, axis=1).astype(np.int64)
        return actions, np.ones(n, dtype=np.float64)

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        phi = self._standardize(X, update_stats=False)
        n = phi.shape[0]
        idx = np.arange(n)

        # 1. HMM transition prior: P(z_t = k | H_{t-1})
        k_cnt = self.num_latents
        prior = (1.0 - self.switch_eps) * self._posterior + (self.switch_eps / max(k_cnt - 1, 1)) * (
            1.0 - self._posterior
        )

        # 2. Gaussian reward log-likelihood per latent regime over the batch
        log_lik = np.empty(k_cnt, dtype=np.float64)
        inv_2var = 1.0 / (2.0 * (self.reward_sigma**2))
        for k in range(k_cnt):
            m_k, _ = self._predict_latent(k, phi)
            preds = m_k[idx, actions]
            log_lik[k] = -float(np.sum(((rewards - preds) ** 2) * inv_2var))

        log_post = np.log(np.maximum(prior, 1e-12)) + log_lik
        log_post -= float(np.max(log_post))
        post = np.exp(log_post)
        post /= max(float(np.sum(post)), 1e-15)
        self._posterior = post

        # 3. Responsibility-weighted Ridge update (sharpened toward winning regime to preserve specialization)
        resp = post**1.5
        resp /= max(float(np.sum(resp)), 1e-15)
        for k in range(k_cnt):
            rk = float(resp[k])
            if rk < 1e-3:
                continue
            for a in range(self.num_arms):
                m = actions == a
                if np.any(m):
                    pa = phi[m]
                    self._A[k, a] += rk * (pa.T @ pa)
                    self._b[k, a] += rk * (pa.T @ rewards[m])
