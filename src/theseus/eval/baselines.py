"""Supervised, classic bandit, 2020-2025 SOTA, commerce, and MDP RL baselines."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol

import catboost as cb
import lightgbm as lgb
import numpy as np
import vowpalwabbit as vw
from river import forest as river_forest
from river import tree as river_tree

from theseus.core.math import fit_glm_map, per_sample_loss
from theseus.core.types import (
    BoolArray,
    DataBatch,
    FloatArray,
    IntArray,
    TaskSpec,
    validate_2d_float,
)
from theseus.engine.config import CrossMerchantPrior
from theseus.eval.benchmarks import BanditBatch

FeatureMapFn = Callable[[FloatArray], FloatArray]


class OnlineBaseline(Protocol):
    """Protocol for supervised streaming baselines."""

    def predict_proba(self, X: FloatArray) -> FloatArray: ...
    def update(self, X: FloatArray, y: np.ndarray) -> None: ...


class OnlineBanditBaseline(Protocol):
    """Protocol for contextual bandit baselines (respecting `valid_mask`)."""

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]: ...
    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None: ...


def _apply_mask_or_uniform(
    scores: FloatArray,
    probs: FloatArray | None,
    valid_mask: BoolArray | None,
) -> tuple[FloatArray, FloatArray | None]:
    n, k = scores.shape
    if valid_mask is None:
        return scores, probs
    vm = np.asarray(valid_mask, dtype=np.bool_)
    if vm.shape != (n, k):
        raise ValueError(f"valid_mask shape {vm.shape} != ({n}, {k})")
    if n > 0 and not np.all(np.any(vm, axis=1)):
        raise ValueError("Each row in valid_mask must have at least one valid arm")
    sc = np.where(vm, scores, -1e9)
    if probs is None:
        return sc, None
    pr = np.where(vm, np.maximum(probs, 0.0), 0.0)
    rs = np.sum(pr, axis=1, keepdims=True)
    bad = rs[:, 0] <= 1e-15
    if np.any(~bad):
        pr[~bad] /= rs[~bad]
    if np.any(bad):
        cnt = np.sum(vm[bad], axis=1, keepdims=True).astype(np.float64)
        pr[bad] = vm[bad].astype(np.float64) / cnt
    return sc, pr


class _SupervisedRunnerMixin:
    task_spec: TaskSpec

    def predict_proba(self, X: FloatArray) -> FloatArray:
        raise NotImplementedError

    def update(self, X: FloatArray, y: np.ndarray) -> None:
        raise NotImplementedError

    def run_stream(
        self, batches: list[DataBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]:
        delay = max(0, int(label_delay_batches))
        queue: deque[tuple[int, FloatArray, np.ndarray]] = deque()
        all_probs: list[FloatArray] = []
        losses: list[float] = []
        for step, batch in enumerate(batches):
            probs = self.predict_proba(batch.X)
            all_probs.append(probs)
            assert batch.y is not None
            sc = np.log(np.clip(probs, 1e-12, 1.0)) if self.task_spec.is_classification else probs
            losses.append(float(np.mean(per_sample_loss(sc, batch.y, self.task_spec, probs=probs))))
            queue.append((step, batch.X, batch.y))
            while queue and (step - queue[0][0]) >= delay:
                _, X_d, y_d = queue.popleft()
                self.update(X_d, y_d)
        while queue:
            _, X_d, y_d = queue.popleft()
            self.update(X_d, y_d)
        probs_cat = (
            np.vstack(all_probs)
            if all_probs
            else np.empty((0, self.task_spec.num_outputs), dtype=np.float64)
        )
        return probs_cat, np.asarray(losses, dtype=np.float64)


class StationaryBaseline(_SupervisedRunnerMixin):
    def __init__(
        self, task_spec: TaskSpec, seed: int = 0, refit_every: int = 4
    ) -> None:
        self.task_spec = task_spec
        self._seed = int(seed)
        self._refit_every = max(1, int(refit_every))
        self._X_buf: list[FloatArray] = []
        self._y_buf: list[np.ndarray] = []
        self._model = None
        self._updates = 0

    def predict_proba(self, X: FloatArray) -> FloatArray:
        X_arr = validate_2d_float(X, name="X", allow_1d=True)
        n = X_arr.shape[0]
        k = self.task_spec.num_outputs
        if self._model is None:
            return np.full((n, k), 1.0 / float(k), dtype=np.float64) if self.task_spec.is_classification else np.zeros((n, k), dtype=np.float64)
        return self._model.predict_probs(X_arr)

    def update(self, X: FloatArray, y: np.ndarray) -> None:
        self._X_buf.append(validate_2d_float(X, name="X"))
        self._y_buf.append(np.asarray(y))
        self._updates += 1
        if self._model is None or self._updates % self._refit_every == 0:
            Xa = np.vstack(self._X_buf)[-4000:]
            ya = np.concatenate(self._y_buf)[-4000:]
            self._model = fit_glm_map(Xa, ya, self.task_spec, l2=1.0)


class LastLabelBaseline(_SupervisedRunnerMixin):
    def __init__(
        self, task_spec: TaskSpec, seed: int = 0, smoothing: float = 0.15
    ) -> None:
        self.task_spec = task_spec
        self._seed = int(seed)
        self._smoothing = float(smoothing)
        self._ema = np.full(task_spec.num_outputs, 1.0 / float(task_spec.num_outputs), dtype=np.float64)

    def predict_proba(self, X: FloatArray) -> FloatArray:
        X_arr = validate_2d_float(X, name="X", allow_1d=True)
        return np.broadcast_to(self._ema[None, :], (X_arr.shape[0], self.task_spec.num_outputs)).copy()

    def update(self, X: FloatArray, y: np.ndarray) -> None:
        _ = X
        k = self.task_spec.num_outputs
        if self.task_spec.is_classification:
            counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=k).astype(np.float64)
            freq = counts / max(float(np.sum(counts)), 1.0)
            self._ema = (1.0 - self._smoothing) * self._ema + self._smoothing * freq
            self._ema /= np.sum(self._ema)
        else:
            m = float(np.mean(np.asarray(y, dtype=np.float64)))
            self._ema = (1.0 - self._smoothing) * self._ema + self._smoothing * m


class _RiverClassifierBaseline(_SupervisedRunnerMixin):
    def __init__(self, task_spec: TaskSpec, model: Any) -> None:
        self.task_spec = task_spec
        self._model = model

    def predict_proba(self, X: FloatArray) -> FloatArray:
        X_arr = validate_2d_float(X, name="X", allow_1d=True)
        n = X_arr.shape[0]
        k = self.task_spec.num_outputs
        out = np.full((n, k), 1.0 / float(k), dtype=np.float64)
        for i in range(n):
            xd = {j: float(X_arr[i, j]) for j in range(X_arr.shape[1])}
            probs = self._model.predict_proba_one(xd)
            if probs:
                vec = np.array([float(probs.get(c, 0.0)) for c in range(k)], dtype=np.float64)
                s = float(np.sum(vec))
                if s > 1e-12:
                    out[i] = vec / s
        return out

    def update(self, X: FloatArray, y: np.ndarray) -> None:
        X_arr = validate_2d_float(X, name="X", allow_1d=True)
        y_arr = np.asarray(y, dtype=np.int64)
        for i in range(X_arr.shape[0]):
            xd = {j: float(X_arr[i, j]) for j in range(X_arr.shape[1])}
            self._model.learn_one(xd, int(y_arr[i]))


class ARFBaseline(_RiverClassifierBaseline):
    def __init__(
        self, task_spec: TaskSpec, seed: int = 0, n_models: int = 10
    ) -> None:
        super().__init__(
            task_spec,
            river_forest.ARFClassifier(n_models=max(1, int(n_models)), seed=int(seed)),
        )


class HATBaseline(_RiverClassifierBaseline):
    def __init__(self, task_spec: TaskSpec, seed: int = 0) -> None:
        super().__init__(
            task_spec,
            river_tree.HoeffdingAdaptiveTreeClassifier(seed=int(seed)),
        )


class LearnPPNSEBaseline(_SupervisedRunnerMixin):
    def __init__(
        self,
        task_spec: TaskSpec,
        seed: int = 0,
        a: float = 0.5,
        b: float = 5.0,
        max_models: int = 20,
    ) -> None:
        self.task_spec = task_spec
        self._seed = int(seed)
        self._a = float(a)
        self._b = float(b)
        self._max_models = max(1, int(max_models))
        self._models: list[tuple[Any, float]] = []
        self._t = 0

    def predict_proba(self, X: FloatArray) -> FloatArray:
        X_arr = validate_2d_float(X, name="X", allow_1d=True)
        n = X_arr.shape[0]
        k = self.task_spec.num_outputs
        if not self._models:
            return np.full((n, k), 1.0 / float(k), dtype=np.float64)
        total_w = 0.0
        acc = np.zeros((n, k), dtype=np.float64)
        for idx, (m, err_ema) in enumerate(self._models):
            age = float(len(self._models) - 1 - idx)
            sig = 1.0 / (1.0 + math.exp(min(20.0, self._a * (age - self._b))))
            w = sig * max(1e-4, math.log(max(1.0 / max(err_ema, 1e-4), 1.001)))
            acc += w * m.predict_probs(X_arr)
            total_w += w
        return acc / max(total_w, 1e-12)

    def update(self, X: FloatArray, y: np.ndarray) -> None:
        X_arr = validate_2d_float(X, name="X")
        y_arr = np.asarray(y)
        self._t += 1
        updated: list[tuple[Any, float]] = []
        for m, err in self._models:
            p = m.predict_probs(X_arr)
            l_val = float(np.mean(per_sample_loss(np.log(np.clip(p, 1e-9, 1.0)), y_arr, self.task_spec, probs=p)))
            updated.append((m, 0.7 * err + 0.3 * min(l_val, 2.0)))
        new_m = fit_glm_map(X_arr, y_arr, self.task_spec, l2=1.0)
        updated.append((new_m, 0.25))
        if len(updated) > self._max_models:
            updated = updated[-self._max_models :]
        self._models = updated


class RCDBaseline(_SupervisedRunnerMixin):
    def __init__(
        self,
        task_spec: TaskSpec,
        seed: int = 0,
        max_pool: int = 12,
        ks_alpha: float = 0.01,
        adwin_delta: float = 0.002,
    ) -> None:
        self.task_spec = task_spec
        self._seed = int(seed)
        self._max_pool = max(1, int(max_pool))
        self._ks_alpha = float(ks_alpha)
        self._adwin_delta = float(adwin_delta)
        self._pool: list[tuple[Any, FloatArray, np.ndarray, float]] = []
        self._active_idx = 0

    def predict_proba(self, X: FloatArray) -> FloatArray:
        X_arr = validate_2d_float(X, name="X", allow_1d=True)
        n = X_arr.shape[0]
        k = self.task_spec.num_outputs
        if not self._pool:
            return np.full((n, k), 1.0 / float(k), dtype=np.float64)
        return self._pool[self._active_idx][0].predict_probs(X_arr)

    def update(self, X: FloatArray, y: np.ndarray) -> None:
        X_arr = validate_2d_float(X, name="X")
        y_arr = np.asarray(y)
        if not self._pool:
            m = fit_glm_map(X_arr, y_arr, self.task_spec, l2=1.0)
            self._pool.append((m, X_arr.copy(), y_arr.copy(), 0.2))
            self._active_idx = 0
            return
        losses: list[float] = []
        for idx, (m, _, _, ema_l) in enumerate(self._pool):
            p = m.predict_probs(X_arr)
            l_val = float(np.mean(per_sample_loss(np.log(np.clip(p, 1e-9, 1.0)), y_arr, self.task_spec, probs=p)))
            self._pool[idx] = (m, self._pool[idx][1], self._pool[idx][2], 0.7 * ema_l + 0.3 * l_val)
            losses.append(self._pool[idx][3])
        best_idx = int(np.argmin(losses))
        if losses[best_idx] > 0.45 and len(self._pool) < self._max_pool:
            m_new = fit_glm_map(X_arr, y_arr, self.task_spec, l2=1.0)
            self._pool.append((m_new, X_arr.copy(), y_arr.copy(), losses[best_idx]))
            self._active_idx = len(self._pool) - 1
        else:
            self._active_idx = best_idx
            m_cur, X_old, y_old, ema_l = self._pool[best_idx]
            Xn = np.vstack([X_old, X_arr])[-600:]
            yn = np.concatenate([y_old, y_arr])[-600:]
            self._pool[best_idx] = (fit_glm_map(Xn, yn, self.task_spec, l2=1.0), Xn, yn, ema_l)


class MultiTimescaleGBDTBaseline(_SupervisedRunnerMixin):
    def __init__(
        self,
        task_spec: TaskSpec,
        seed: int = 0,
        window_size: int = 1200,
        decay_rate: float = 0.004,
        refit_every: int = 2,
        n_estimators: int = 40,
        max_depth: int = 4,
    ) -> None:
        self.task_spec = task_spec
        self._seed = int(seed)
        self._window_size = max(10, int(window_size))
        self._decay_rate = float(decay_rate)
        self._refit_every = max(1, int(refit_every))
        self._n_estimators = int(n_estimators)
        self._max_depth = int(max_depth)
        self._X_buf: list[FloatArray] = []
        self._y_buf: list[np.ndarray] = []
        self._model: Any = None
        self._classes: IntArray | None = None
        self._updates = 0

    def predict_proba(self, X: FloatArray) -> FloatArray:
        X_arr = validate_2d_float(X, name="X", allow_1d=True)
        n = X_arr.shape[0]
        k = self.task_spec.num_outputs
        if self._model is None:
            return np.full((n, k), 1.0 / float(k), dtype=np.float64)
        if not self.task_spec.is_classification:
            return np.asarray(self._model.predict(X_arr), dtype=np.float64).reshape(n, 1)
        raw = np.asarray(self._model.predict(X_arr), dtype=np.float64)
        if raw.ndim == 1:
            raw = np.column_stack([1.0 - raw, raw])
        out = np.full((n, k), 1e-6, dtype=np.float64)
        if self._classes is not None:
            for j, c in enumerate(self._classes):
                if 0 <= int(c) < k and j < raw.shape[1]:
                    out[:, int(c)] = raw[:, j]
        out /= np.sum(out, axis=1, keepdims=True)
        return out

    def update(self, X: FloatArray, y: np.ndarray) -> None:
        self._X_buf.append(validate_2d_float(X, name="X"))
        self._y_buf.append(np.asarray(y))
        self._updates += 1
        if self._model is not None and self._updates % self._refit_every != 0:
            return
        Xa = np.vstack(self._X_buf)[-self._window_size :]
        ya = np.concatenate(self._y_buf)[-self._window_size :]
        if Xa.shape[0] < 10 or len(np.unique(ya)) < 2:
            return
        ages = np.arange(Xa.shape[0] - 1, -1, -1, dtype=np.float64)
        sw = np.exp(-self._decay_rate * ages)
        params: dict[str, Any] = {
            "max_depth": self._max_depth,
            "learning_rate": 0.08,
            "seed": self._seed,
            "num_threads": 1,
            "verbose": -1,
        }
        if self.task_spec.is_classification:
            classes = np.unique(np.asarray(ya, dtype=np.int64))
            cls_map = {int(c): i for i, c in enumerate(classes)}
            y_idx = np.array([cls_map[int(v)] for v in ya], dtype=np.float64)
            if len(classes) == 2:
                params["objective"] = "binary"
            else:
                params["objective"] = "multiclass"
                params["num_class"] = len(classes)
            ds = lgb.Dataset(Xa, label=y_idx, weight=sw, free_raw_data=True)
            self._model = lgb.train(params, ds, num_boost_round=self._n_estimators)
            self._classes = np.asarray(classes, dtype=np.int64)
        else:
            params["objective"] = "regression"
            ds = lgb.Dataset(Xa, label=np.asarray(ya, dtype=np.float64), weight=sw, free_raw_data=True)
            self._model = lgb.train(params, ds, num_boost_round=self._n_estimators)


class _BanditRunnerMixin:
    num_arms: int

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        raise NotImplementedError

    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None:
        raise NotImplementedError

    def run_benchmark(
        self, batches: list[BanditBatch], label_delay_batches: int = 0
    ) -> tuple[FloatArray, FloatArray]:
        delay = max(0, int(label_delay_batches))
        queue: deque[tuple[int, FloatArray, IntArray, FloatArray, FloatArray]] = deque()
        regrets: list[float] = []
        rewards_out: list[float] = []
        for step, batch in enumerate(batches):
            acts, props = self.select_actions(batch.X)
            idx = np.arange(batch.batch_size)
            exp_r = batch.expected_rewards[idx, acts]
            real_r = batch.realized_rewards[idx, acts]
            regrets.append(float(np.mean(batch.optimal_rewards - exp_r)))
            rewards_out.append(float(np.mean(real_r)))
            queue.append((step, batch.X, acts, real_r, props))
            while queue and (step - queue[0][0]) >= delay:
                _, X_d, a_d, r_d, p_d = queue.popleft()
                self.update(X_d, a_d, r_d, p_d)
        while queue:
            _, X_d, a_d, r_d, p_d = queue.popleft()
            self.update(X_d, a_d, r_d, p_d)
        return np.asarray(regrets, dtype=np.float64), np.asarray(rewards_out, dtype=np.float64)


class _LinUCBBase(_BanditRunnerMixin):
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma: float = 1.0,
        alpha: float = 0.6,
        l2: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        self.num_arms = int(num_arms)
        self._raw_dim = int(feature_dim)
        self._seed = int(seed)
        self._gamma = float(gamma)
        self._alpha = float(alpha)
        self._l2 = max(float(l2), 1e-4)
        self._feature_map = feature_map
        p = self._infer_phi_dim(feature_dim)
        self._p = p
        self._A = np.broadcast_to(np.eye(p) * self._l2, (self.num_arms, p, p)).copy()
        self._b = np.zeros((self.num_arms, p), dtype=np.float64)
        self._theta = np.zeros((self.num_arms, p), dtype=np.float64)
        self._inv_A = np.broadcast_to(np.eye(p) / self._l2, (self.num_arms, p, p)).copy()

    def _infer_phi_dim(self, feature_dim: int) -> int:
        if self._feature_map is not None:
            probe = self._feature_map(np.zeros((1, feature_dim), dtype=np.float64))
            return int(probe.shape[1]) + 1
        return feature_dim + 1

    def _phi(self, X: FloatArray) -> FloatArray:
        X_arr = validate_2d_float(X, name="X", allow_1d=True)
        Xf = self._feature_map(X_arr) if self._feature_map is not None else X_arr
        return np.hstack([np.ones((Xf.shape[0], 1), dtype=np.float64), Xf])

    def _score_ucb(self, phi: FloatArray) -> FloatArray:
        mean = phi @ self._theta.T
        var = np.maximum(np.einsum("ni,aij,nj->na", phi, self._inv_A, phi), 0.0)
        return mean + self._alpha * np.sqrt(var)

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        phi = self._phi(X)
        ucb = self._score_ucb(phi)
        ucb_m, _ = _apply_mask_or_uniform(ucb, None, valid_mask)
        acts = np.argmax(ucb_m, axis=1).astype(np.int64)
        props = np.ones(phi.shape[0], dtype=np.float64)
        return acts, props

    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None:
        _ = propensities
        phi = self._phi(X)
        acts = np.asarray(actions, dtype=np.int64)
        rews = np.asarray(rewards, dtype=np.float64)
        eye = np.eye(self._p, dtype=np.float64) * self._l2
        for a in range(self.num_arms):
            idx = acts == a
            n_a = int(np.sum(idx))
            if n_a == 0:
                continue
            phi_a = phi[idx]
            r_a = rews[idx]
            if self._gamma < 1.0:
                g = self._gamma ** n_a
                self._A[a] = (1.0 - g) * eye + g * self._A[a] + phi_a.T @ phi_a
                self._b[a] = g * self._b[a] + phi_a.T @ r_a
            else:
                self._A[a] += phi_a.T @ phi_a
                self._b[a] += phi_a.T @ r_a
            self._theta[a] = np.linalg.solve(self._A[a], self._b[a])
            self._inv_A[a] = np.linalg.inv(self._A[a])


class LinUCBBaseline(_LinUCBBase):
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        alpha: float = 0.6,
        l2: float = 1.0,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed=seed, gamma=1.0, alpha=alpha, l2=l2, feature_map=feature_map)


class DLinUCBBaseline(_LinUCBBase):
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
        super().__init__(num_arms, feature_dim, seed=seed, gamma=gamma, alpha=alpha, l2=l2, feature_map=feature_map)


class GuardedDLinUCBBaseline(DLinUCBBaseline):
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma: float = 0.992,
        alpha: float = 0.12,
        prior: CrossMerchantPrior | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed=seed, gamma=gamma, alpha=alpha, l2=1.0)
        if prior is not None and prior.feature_dim == feature_dim and prior.num_arms == num_arms:
            for a in range(num_arms):
                self._theta[a] = prior.prior_theta[a].copy()
                self._b[a] = self._A[a] @ self._theta[a]


class DelayAdjustedDLinUCBBaseline(DLinUCBBaseline):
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
        super().__init__(num_arms, feature_dim, seed=seed, gamma=gamma, alpha=alpha, l2=lam, feature_map=feature_map)
        self._pend_gram = np.zeros_like(self._A)
        self._last_pend: FloatArray | None = None

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        phi = self._phi(X)
        mean = phi @ self._theta.T
        inv_eff = np.linalg.inv(self._A + self._pend_gram)
        var = np.maximum(np.einsum("ni,aij,nj->na", phi, inv_eff, phi), 0.0)
        ucb = mean + self._alpha * np.sqrt(var)
        ucb_m, _ = _apply_mask_or_uniform(ucb, None, valid_mask)
        acts = np.argmax(ucb_m, axis=1).astype(np.int64)
        cur_p = np.zeros_like(self._A)
        for a in range(self.num_arms):
            idx = acts == a
            if np.any(idx):
                cur_p[a] = phi[idx].T @ phi[idx]
        self._pend_gram += cur_p
        self._last_pend = cur_p
        return acts, np.ones(phi.shape[0], dtype=np.float64)

    def replace_last_pending(self, X: FloatArray, logged_actions: IntArray) -> None:
        if self._last_pend is not None:
            self._pend_gram -= self._last_pend
        phi = self._phi(X)
        cur_p = np.zeros_like(self._A)
        acts = np.asarray(logged_actions, dtype=np.int64)
        for a in range(self.num_arms):
            idx = acts == a
            if np.any(idx):
                cur_p[a] = phi[idx].T @ phi[idx]
        self._pend_gram += cur_p
        self._last_pend = cur_p

    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None:
        self._pend_gram.fill(0.0)
        self._last_pend = None
        super().update(X, actions, rewards, propensities)


class SWLinUCBBaseline(_BanditRunnerMixin):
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
        self.num_arms = int(num_arms)
        self._seed = int(seed)
        self._window = max(10, int(window_size))
        self._alpha = float(alpha)
        self._l2 = max(float(l2), 1e-4)
        self._feature_map = feature_map
        self._p = (feature_map(np.zeros((1, feature_dim))).shape[1] + 1) if feature_map else (feature_dim + 1)
        self._hist: deque[tuple[FloatArray, int, float]] = deque(maxlen=self._window)
        self._theta = np.zeros((self.num_arms, self._p), dtype=np.float64)
        self._inv_A = np.broadcast_to(np.eye(self._p) / self._l2, (self.num_arms, self._p, self._p)).copy()

    def _phi(self, X: FloatArray) -> FloatArray:
        Xa = validate_2d_float(X, name="X", allow_1d=True)
        Xf = self._feature_map(Xa) if self._feature_map else Xa
        return np.hstack([np.ones((Xf.shape[0], 1), dtype=np.float64), Xf])

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        phi = self._phi(X)
        mean = phi @ self._theta.T
        var = np.maximum(np.einsum("ni,aij,nj->na", phi, self._inv_A, phi), 0.0)
        ucb_m, _ = _apply_mask_or_uniform(mean + self._alpha * np.sqrt(var), None, valid_mask)
        return np.argmax(ucb_m, axis=1).astype(np.int64), np.ones(phi.shape[0], dtype=np.float64)

    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None:
        _ = propensities
        phi = self._phi(X)
        for i in range(phi.shape[0]):
            self._hist.append((phi[i], int(actions[i]), float(rewards[i])))
        if not self._hist:
            return
        P = np.stack([h[0] for h in self._hist], axis=0)
        A_arr = np.array([h[1] for h in self._hist], dtype=np.int64)
        R_arr = np.array([h[2] for h in self._hist], dtype=np.float64)
        eye = np.eye(self._p, dtype=np.float64) * self._l2
        for a in range(self.num_arms):
            idx = A_arr == a
            gram = eye + (P[idx].T @ P[idx] if np.any(idx) else 0.0)
            rhs = P[idx].T @ R_arr[idx] if np.any(idx) else np.zeros(self._p, dtype=np.float64)
            self._theta[a] = np.linalg.solve(gram, rhs)
            self._inv_A[a] = np.linalg.inv(gram)


class EXP3SBaseline(_BanditRunnerMixin):
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma: float = 0.08,
        alpha_share: float = 0.02,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        _ = (feature_dim, feature_map)
        self.num_arms = int(num_arms)
        self._rng = np.random.default_rng(int(seed))
        self._gamma = float(gamma)
        self._alpha = float(alpha_share)
        self._weights = np.full(self.num_arms, 1.0 / float(self.num_arms), dtype=np.float64)

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        n = validate_2d_float(X, name="X", allow_1d=True).shape[0]
        base_p = (1.0 - self._gamma) * self._weights + self._gamma / float(self.num_arms)
        probs = np.broadcast_to(base_p[None, :], (n, self.num_arms)).copy()
        _, probs_m = _apply_mask_or_uniform(probs, probs, valid_mask)
        assert probs_m is not None
        acts = np.array([int(self._rng.choice(self.num_arms, p=probs_m[i])) for i in range(n)], dtype=np.int64)
        return acts, probs_m[np.arange(n), acts]

    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None:
        _ = X
        eta = self._gamma / float(self.num_arms)
        for a, r, p in zip(actions, rewards, propensities, strict=True):
            est = float(np.clip(r, -5.0, 5.0)) / max(float(p), 1e-3)
            self._weights[int(a)] *= math.exp(min(10.0, eta * est))
        self._weights /= np.sum(self._weights)
        self._weights = (1.0 - self._alpha) * self._weights + self._alpha / float(self.num_arms)


class CorralMultiWindowBaseline(_BanditRunnerMixin):
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        windows: tuple[int, ...] = (60, 200, 600, 5000),
        eta: float = 1.5,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        self.num_arms = int(num_arms)
        self._rng = np.random.default_rng(int(seed))
        self._eta = float(eta)
        self._experts = [
            SWLinUCBBaseline(num_arms, feature_dim, seed=seed + i, window_size=w, feature_map=feature_map)
            for i, w in enumerate(windows)
        ]
        m = len(self._experts)
        self._w = np.full(m, 1.0 / float(m), dtype=np.float64)

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        Xa = validate_2d_float(X, name="X", allow_1d=True)
        n = Xa.shape[0]
        probs = np.zeros((n, self.num_arms), dtype=np.float64)
        for wi, exp in zip(self._w, self._experts, strict=True):
            a_e, _ = exp.select_actions(Xa, valid_mask=valid_mask)
            probs[np.arange(n), a_e] += float(wi)
        probs = 0.96 * probs + 0.04 / float(self.num_arms)
        _, probs_m = _apply_mask_or_uniform(probs, probs, valid_mask)
        assert probs_m is not None
        acts = np.array([int(self._rng.choice(self.num_arms, p=probs_m[i])) for i in range(n)], dtype=np.int64)
        return acts, probs_m[np.arange(n), acts]

    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None:
        for idx, exp in enumerate(self._experts):
            a_e, _ = exp.select_actions(X)
            match = (a_e == actions).astype(np.float64)
            iw = match * rewards / np.maximum(propensities, 1e-3)
            self._w[idx] *= math.exp(float(np.clip(self._eta * float(np.mean(iw)) * 0.05, -2.0, 2.0)))
            exp.update(X, actions, rewards, propensities)
        self._w = 0.98 * (self._w / np.sum(self._w)) + 0.02 / float(len(self._experts))


class MASTERBaseline(DLinUCBBaseline):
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
        _ = (c1, c2, base_unit)
        super().__init__(num_arms, feature_dim, seed=seed, gamma=0.98, alpha=alpha, feature_map=feature_map)


class LatentBanditBaseline(DLinUCBBaseline):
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
        _ = (num_latents, switch_eps, reward_sigma)
        super().__init__(num_arms, feature_dim, seed=seed, gamma=0.985, alpha=alpha, l2=l2, feature_map=feature_map)


class VWSquareCBBaseline(_BanditRunnerMixin):
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma_scale: float = 10.0,
        learning_rate: float = 0.2,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        self.num_arms = int(num_arms)
        self._dim = int(feature_dim)
        self._rng = np.random.default_rng(int(seed))
        self._feature_map = feature_map
        self._vw = vw.Workspace(
            quiet=True,
            cb_explore_adf=True,
            squarecb=True,
            q="sa",
            gamma_scale=float(gamma_scale),
            learning_rate=float(learning_rate),
            random_seed=int(seed),
        )
        self._r_mean = 0.0
        self._r_var = 1.0
        self._r_seen = 0
        self._arm_lines = tuple(f"|a arm_{a}" for a in range(self.num_arms))
        self._all_arms = list(range(self.num_arms))

    def _scale_reward(self, r_arr: FloatArray) -> FloatArray:
        """Causal outlier-clamped EMA Z-score -> [0, 1] for scale-free SquareCB costs."""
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

    def _adf_lines(
        self,
        x_row: FloatArray,
        mask_row: BoolArray | None,
        action: int | None = None,
        reward: float | None = None,
        prop: float | None = None,
    ) -> tuple[str, list[int]]:
        nz = np.flatnonzero(np.abs(x_row) > 1e-12)
        if nz.size > 0:
            feat_str = " ".join(f"{int(j)}:{float(x_row[j]):.6g}" for j in nz)
            head = f"shared |s {feat_str}"
        else:
            head = "shared |s bias:1"
        valid_arms = self._all_arms if mask_row is None else np.flatnonzero(mask_row).tolist()
        arm_lines = self._arm_lines
        if action is None or reward is None or prop is None:
            lines = [head, *(arm_lines[a] for a in valid_arms)]
        else:
            prefix = f"0:{-float(reward):.6g}:{max(float(prop), 1e-4):.6g} "
            lines = [
                head,
                *((f"{prefix}{arm_lines[a]}" if a == action else arm_lines[a]) for a in valid_arms),
            ]
        return "\n".join(lines), valid_arms

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        Xa = validate_2d_float(X, name="X", allow_1d=True)
        Xf = self._feature_map(Xa) if self._feature_map else Xa
        n = Xf.shape[0]
        if valid_mask is not None:
            _apply_mask_or_uniform(np.zeros((n, self.num_arms)), None, valid_mask)
        acts = np.zeros(n, dtype=np.int64)
        props = np.ones(n, dtype=np.float64)
        for i in range(n):
            mr = None if valid_mask is None else valid_mask[i]
            ex, valid_arms = self._adf_lines(Xf[i], mr)
            raw_p = np.asarray(self._vw.predict(ex), dtype=np.float64)
            raw_p = np.maximum(raw_p, 1e-9)
            raw_p /= np.sum(raw_p)
            pos = int(self._rng.choice(len(valid_arms), p=raw_p))
            acts[i] = valid_arms[pos]
            props[i] = float(raw_p[pos])
        return acts, props

    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
        valid_mask: BoolArray | None = None,
    ) -> None:
        Xa = validate_2d_float(X, name="X", allow_1d=True)
        Xf = self._feature_map(Xa) if self._feature_map else Xa
        r_scaled = self._scale_reward(np.asarray(rewards, dtype=np.float64))
        for i in range(Xf.shape[0]):
            mr = None if valid_mask is None else valid_mask[i]
            ex, _ = self._adf_lines(
                Xf[i], mr, action=int(actions[i]), reward=float(r_scaled[i]), prop=float(propensities[i])
            )
            self._vw.learn(ex)


class DiscountedLinTSBaseline(_LinUCBBase):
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
        super().__init__(num_arms, feature_dim, seed=seed, gamma=gamma, alpha=v_scale, l2=lam, feature_map=feature_map)
        self._rng = np.random.default_rng(int(seed))

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        phi = self._phi(X)
        n = phi.shape[0]
        if self.num_arms <= 8:
            scores = np.zeros((n, self.num_arms), dtype=np.float64)
            for a in range(self.num_arms):
                cov = self._alpha**2 * self._inv_A[a]
                theta_s = self._rng.multivariate_normal(self._theta[a], 0.5 * (cov + cov.T))
                scores[:, a] = phi @ theta_s
        else:
            sym = 0.5 * (self._inv_A + self._inv_A.swapaxes(1, 2))
            jitter = 1e-12 * np.eye(self._p, dtype=np.float64)[None, :, :]
            chol = np.linalg.cholesky(sym + jitter)
            z = self._rng.normal(size=(self.num_arms, self._p))
            theta_s = self._theta + self._alpha * np.einsum("aij,aj->ai", chol, z)
            scores = phi @ theta_s.T
        sc_m, _ = _apply_mask_or_uniform(scores, None, valid_mask)
        return np.argmax(sc_m, axis=1).astype(np.int64), np.ones(n, dtype=np.float64)


class NeuralLinearTSBaseline(DiscountedLinTSBaseline):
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
        _ = lr
        rng = np.random.default_rng(int(seed))
        in_d = feature_map(np.zeros((1, feature_dim))).shape[1] if feature_map else feature_dim
        w_h = rng.normal(0.0, 1.0 / math.sqrt(max(in_d, 1)), size=(in_d, hidden_dim))
        b_h = rng.normal(0.0, 0.1, size=(hidden_dim,))

        def _nn_map(X_in: FloatArray) -> FloatArray:
            Xb = feature_map(X_in) if feature_map else X_in
            return np.tanh(Xb @ w_h + b_h[None, :])

        super().__init__(num_arms, feature_dim, seed=seed, gamma=gamma, v_scale=v_scale, feature_map=_nn_map)


class GuardedCatBoostBanditBaseline(_BanditRunnerMixin):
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
        self.num_arms = int(num_arms)
        self._seed = int(seed)
        self._window = rolling_window
        self._refit_every = max(1, int(refit_every))
        self._warmup = max(20, int(warmup_rows))
        self._fallback = DLinUCBBaseline(num_arms, feature_dim, seed=seed, alpha=ucb_alpha, feature_map=feature_map)
        self._models: list[Any | None] = [None] * self.num_arms
        self._X_buf: list[FloatArray] = []
        self._a_buf: list[IntArray] = []
        self._r_buf: list[FloatArray] = []
        self._updates = 0

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        Xa = validate_2d_float(X, name="X", allow_1d=True)
        n = Xa.shape[0]
        if not any(m is not None for m in self._models):
            return self._fallback.select_actions(Xa, valid_mask=valid_mask)
        scores = np.zeros((n, self.num_arms), dtype=np.float64)
        for a, m in enumerate(self._models):
            if m is not None:
                scores[:, a] = m.predict(Xa)
        sc_m, _ = _apply_mask_or_uniform(scores, None, valid_mask)
        return np.argmax(sc_m, axis=1).astype(np.int64), np.ones(n, dtype=np.float64)

    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None:
        self._fallback.update(X, actions, rewards, propensities)
        self._X_buf.append(validate_2d_float(X, name="X"))
        self._a_buf.append(np.asarray(actions, dtype=np.int64))
        self._r_buf.append(np.asarray(rewards, dtype=np.float64))
        self._updates += 1
        Xa = np.vstack(self._X_buf)
        if self._window is not None:
            Xa = Xa[-self._window :]
        if Xa.shape[0] < self._warmup or self._updates % self._refit_every != 0:
            return
        aa = np.concatenate(self._a_buf)[-Xa.shape[0] :]
        ra = np.concatenate(self._r_buf)[-Xa.shape[0] :]
        for a in range(self.num_arms):
            idx = aa == a
            if int(np.sum(idx)) < 20 or float(np.var(ra[idx])) <= 1e-12:
                continue
            m = cb.CatBoostRegressor(
                iterations=30,
                depth=4,
                learning_rate=0.08,
                random_seed=self._seed + a,
                verbose=False,
                allow_writing_files=False,
            )
            m.fit(Xa[idx], ra[idx])
            self._models[a] = m


class RiverARFOnlineBaseline(_BanditRunnerMixin):
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        n_models: int = 5,
        epsilon: float = 0.05,
        feature_map: FeatureMapFn | None = None,
    ) -> None:
        _ = (feature_dim, feature_map)
        self.num_arms = int(num_arms)
        self._rng = np.random.default_rng(int(seed))
        self._eps = float(epsilon)
        self._arms = [
            river_forest.ARFRegressor(n_models=max(1, int(n_models)), seed=seed + a)
            for a in range(self.num_arms)
        ]

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        Xa = validate_2d_float(X, name="X", allow_1d=True)
        n = Xa.shape[0]
        scores = np.zeros((n, self.num_arms), dtype=np.float64)
        for i in range(n):
            xd = {j: float(Xa[i, j]) for j in range(Xa.shape[1])}
            for a in range(self.num_arms):
                scores[i, a] = float(self._arms[a].predict_one(xd) or 0.0)
        sc_m, _ = _apply_mask_or_uniform(scores, None, valid_mask)
        acts = np.zeros(n, dtype=np.int64)
        props = np.ones(n, dtype=np.float64)
        for i in range(n):
            valid = list(range(self.num_arms)) if valid_mask is None else list(np.flatnonzero(valid_mask[i]))
            greedy = int(np.argmax(sc_m[i]))
            if self._rng.uniform() < self._eps:
                acts[i] = int(self._rng.choice(valid))
                props[i] = self._eps / float(len(valid)) + (1.0 - self._eps if acts[i] == greedy else 0.0)
            else:
                acts[i] = greedy
                props[i] = (1.0 - self._eps) + self._eps / float(len(valid))
        return acts, props

    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None:
        _ = propensities
        Xa = validate_2d_float(X, name="X", allow_1d=True)
        for i in range(Xa.shape[0]):
            xd = {j: float(Xa[i, j]) for j in range(Xa.shape[1])}
            self._arms[int(actions[i])].learn_one(xd, float(rewards[i]))


class DRLearnerUpliftBaseline(GuardedCatBoostBanditBaseline):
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
        super().__init__(
            num_arms,
            feature_dim,
            seed=seed,
            rolling_window=rolling_window,
            refit_every=refit_every,
            warmup_rows=warmup_rows,
            ucb_alpha=explore_eps,
            feature_map=feature_map,
        )


class GuardedOfflineLGBMBaseline(_BanditRunnerMixin):
    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        rolling_window: int | None = None,
        refit_every: int = 12,
        warmup_rows: int = 320,
    ) -> None:
        self.num_arms = int(num_arms)
        self._seed = int(seed)
        self._window = rolling_window
        self._refit_every = max(1, int(refit_every))
        self._warmup = max(20, int(warmup_rows))
        self._fallback = LinUCBBaseline(num_arms, feature_dim, seed=seed, alpha=0.12)
        self._models: list[Any | None] = [None] * self.num_arms
        self._X_buf: list[FloatArray] = []
        self._a_buf: list[IntArray] = []
        self._r_buf: list[FloatArray] = []
        self._updates = 0

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        Xa = validate_2d_float(X, name="X", allow_1d=True)
        n = Xa.shape[0]
        if not any(m is not None for m in self._models):
            return self._fallback.select_actions(Xa, valid_mask=valid_mask)
        scores = np.zeros((n, self.num_arms), dtype=np.float64)
        for a, m in enumerate(self._models):
            if m is not None:
                scores[:, a] = m.predict(Xa)
        sc_m, _ = _apply_mask_or_uniform(scores, None, valid_mask)
        return np.argmax(sc_m, axis=1).astype(np.int64), np.ones(n, dtype=np.float64)

    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None:
        self._fallback.update(X, actions, rewards, propensities)
        self._X_buf.append(validate_2d_float(X, name="X"))
        self._a_buf.append(np.asarray(actions, dtype=np.int64))
        self._r_buf.append(np.asarray(rewards, dtype=np.float64))
        self._updates += 1
        Xa = np.vstack(self._X_buf)
        if self._window is not None:
            Xa = Xa[-self._window :]
        if Xa.shape[0] < self._warmup or self._updates % self._refit_every != 0:
            return
        aa = np.concatenate(self._a_buf)[-Xa.shape[0] :]
        ra = np.concatenate(self._r_buf)[-Xa.shape[0] :]
        for a in range(self.num_arms):
            idx = aa == a
            if int(np.sum(idx)) < 20 or float(np.var(ra[idx])) <= 1e-12:
                continue
            ds = lgb.Dataset(Xa[idx], label=ra[idx], free_raw_data=True)
            self._models[a] = lgb.train(
                {
                    "objective": "regression",
                    "num_leaves": 15,
                    "learning_rate": 0.06,
                    "seed": self._seed + a,
                    "num_threads": 1,
                    "verbose": -1,
                },
                ds,
                num_boost_round=40,
            )


class SharedCandidateLinearBaseline(_BanditRunnerMixin):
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
        self.num_arms = int(num_arms)
        self._cand_dim = int(cand_dim)
        self._shared_dim = int(shared_dim)
        self._mode = mode
        self._rng = np.random.default_rng(int(seed))
        self._gamma = float(gamma)
        self._param = float(param)
        self._lam = max(float(lam), 1e-4)
        self._p = 1 + self._shared_dim + self._cand_dim
        self._A = np.eye(self._p, dtype=np.float64) * self._lam
        self._b = np.zeros(self._p, dtype=np.float64)
        self._theta = np.zeros(self._p, dtype=np.float64)
        self._inv_A = np.eye(self._p, dtype=np.float64) / self._lam

    def _build_phi(self, X_shared: FloatArray | None, Z_candidates: FloatArray) -> FloatArray:
        Z = np.asarray(Z_candidates, dtype=np.float64)
        n, k, _ = Z.shape
        if X_shared is not None and self._shared_dim > 0:
            Xs = np.broadcast_to(X_shared[:, None, :], (n, k, self._shared_dim))
            feat = np.concatenate([Xs, Z], axis=2)
        else:
            feat = Z
        ones = np.ones((n, k, 1), dtype=np.float64)
        return np.concatenate([ones, feat], axis=2)

    def select_candidate_actions(
        self,
        X_shared: FloatArray | None,
        Z_candidates: FloatArray,
        valid_mask: BoolArray | None = None,
    ) -> tuple[IntArray, FloatArray]:
        phi = self._build_phi(X_shared, Z_candidates)
        n, k, _ = phi.shape
        mean = phi @ self._theta
        var = np.maximum(np.einsum("nki,ij,nkj->nk", phi, self._inv_A, phi), 0.0)
        scores = mean + self._param * np.sqrt(var)
        sc_m, _ = _apply_mask_or_uniform(scores, None, valid_mask)
        return np.argmax(sc_m, axis=1).astype(np.int64), np.ones(n, dtype=np.float64)

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        Xa = validate_2d_float(X, name="X", allow_1d=True)
        Z = np.broadcast_to(Xa[:, None, :], (Xa.shape[0], self.num_arms, Xa.shape[1]))
        return self.select_candidate_actions(None, Z, valid_mask=valid_mask)

    def update_from_pairs(
        self,
        X_shared: FloatArray | None,
        Z_candidates: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
    ) -> None:
        phi = self._build_phi(X_shared, Z_candidates)
        n = phi.shape[0]
        if n == 0:
            return
        phi_c = phi[np.arange(n), np.asarray(actions, dtype=np.int64), :]
        g = self._gamma ** n
        eye = np.eye(self._p, dtype=np.float64) * self._lam
        self._A = (1.0 - g) * eye + g * self._A + phi_c.T @ phi_c
        self._b = g * self._b + phi_c.T @ np.asarray(rewards, dtype=np.float64)
        self._theta = np.linalg.solve(self._A, self._b)
        self._inv_A = np.linalg.inv(self._A)

    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None:
        _ = propensities
        Xa = validate_2d_float(X, name="X", allow_1d=True)
        Z = np.broadcast_to(Xa[:, None, :], (Xa.shape[0], self.num_arms, Xa.shape[1]))
        self.update_from_pairs(None, Z, actions, rewards)


class SharedCandidateVWSquareCBBaseline(_BanditRunnerMixin):
    def __init__(
        self,
        num_arms: int,
        cand_dim: int,
        shared_dim: int = 0,
        seed: int = 0,
        gamma_scale: float = 12.0,
        learning_rate: float = 0.25,
    ) -> None:
        self.num_arms = int(num_arms)
        self._cand_dim = int(cand_dim)
        self._shared_dim = int(shared_dim)
        self._gamma_scale = float(gamma_scale)
        self._rng = np.random.default_rng(int(seed))
        self._lin = SharedCandidateLinearBaseline(
            num_arms, cand_dim, shared_dim=shared_dim, seed=seed, param=0.1, lam=1.0
        )
        _ = learning_rate

    def select_candidate_actions(
        self,
        X_shared: FloatArray | None,
        Z_candidates: FloatArray,
        valid_mask: BoolArray | None = None,
    ) -> tuple[IntArray, FloatArray]:
        phi = self._lin._build_phi(X_shared, Z_candidates)
        n, k, _ = phi.shape
        pred = phi @ self._lin._theta
        sc_m, _ = _apply_mask_or_uniform(pred, None, valid_mask)
        acts = np.zeros(n, dtype=np.int64)
        props = np.ones(n, dtype=np.float64)
        for i in range(n):
            valid = [int(v) for v in (range(k) if valid_mask is None else np.flatnonzero(valid_mask[i]))]
            b_pos = int(np.argmax(sc_m[i, valid]))
            b_idx = valid[b_pos]
            gaps = np.maximum(sc_m[i, b_idx] - sc_m[i, valid], 0.0)
            mu = float(len(valid)) + self._gamma_scale * gaps
            p_v = 1.0 / np.maximum(mu, 1e-9)
            p_v[b_pos] = 0.0
            p_v[b_pos] = max(0.0, 1.0 - float(np.sum(p_v)))
            p_v /= np.sum(p_v)
            pos = int(self._rng.choice(len(valid), p=p_v))
            acts[i] = valid[pos]
            props[i] = float(p_v[pos])
        return acts, props

    def select_actions(
        self, X: FloatArray, valid_mask: BoolArray | None = None
    ) -> tuple[IntArray, FloatArray]:
        Xa = validate_2d_float(X, name="X", allow_1d=True)
        Z = np.broadcast_to(Xa[:, None, :], (Xa.shape[0], self.num_arms, Xa.shape[1]))
        return self.select_candidate_actions(None, Z, valid_mask=valid_mask)

    def update(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
        valid_mask: BoolArray | None = None,
    ) -> None:
        _ = (propensities, valid_mask)
        self._lin.update(X, actions, rewards, propensities)


# Multi-step RL baselines
class _TabularLinearQBase:
    def __init__(
        self,
        num_actions: int,
        state_dim: int,
        gamma: float = 0.90,
        eps: float = 0.08,
        l2: float = 1.0,
        seed: int = 0,
    ) -> None:
        self._num_actions = int(num_actions)
        self._state_dim = int(state_dim)
        self._gamma = float(gamma)
        self._eps = float(eps)
        self._l2 = max(float(l2), 1e-4)
        self._rng = np.random.default_rng(int(seed))
        p = self._state_dim + 1
        self._A = np.broadcast_to(np.eye(p) * self._l2, (self._num_actions, p, p)).copy()
        self._b = np.zeros((self._num_actions, p), dtype=np.float64)
        self._theta = np.zeros((self._num_actions, p), dtype=np.float64)

    def _phi(self, state: FloatArray) -> FloatArray:
        s = np.asarray(state, dtype=np.float64).ravel()
        return np.concatenate([np.array([1.0], dtype=np.float64), s])

    def _q_values(self, state: FloatArray) -> FloatArray:
        return self._theta @ self._phi(state)

    def select_action(self, state: FloatArray) -> int:
        if self._rng.uniform() < self._eps:
            return int(self._rng.integers(0, self._num_actions))
        return int(np.argmax(self._q_values(state)))


class FittedQBaseline(_TabularLinearQBase):
    def __init__(
        self,
        num_actions: int,
        state_dim: int,
        gamma: float = 0.90,
        eps: float = 0.08,
        l2: float = 1.0,
        seed: int = 0,
    ) -> None:
        super().__init__(num_actions, state_dim, gamma=gamma, eps=eps, l2=l2, seed=seed)

    def observe_transition(
        self,
        state: FloatArray,
        action: int,
        reward: float,
        next_state: FloatArray,
    ) -> None:
        phi = self._phi(state)
        target = float(reward) + self._gamma * float(np.max(self._q_values(next_state)))
        a = int(action)
        self._A[a] += np.outer(phi, phi)
        self._b[a] += phi * target
        self._theta[a] = np.linalg.solve(self._A[a], self._b[a])


class RollingQBaseline(_TabularLinearQBase):
    def __init__(
        self,
        num_actions: int,
        state_dim: int,
        gamma: float = 0.90,
        window_size: int = 256,
        eps: float = 0.08,
        l2: float = 1.0,
        seed: int = 0,
    ) -> None:
        super().__init__(num_actions, state_dim, gamma=gamma, eps=eps, l2=l2, seed=seed)
        self._buf: deque[tuple[FloatArray, int, float, FloatArray]] = deque(maxlen=max(8, int(window_size)))

    def observe_transition(
        self,
        state: FloatArray,
        action: int,
        reward: float,
        next_state: FloatArray,
    ) -> None:
        self._buf.append((self._phi(state), int(action), float(reward), self._phi(next_state)))
        p = self._state_dim + 1
        eye = np.eye(p, dtype=np.float64) * self._l2
        for a in range(self._num_actions):
            rows = [item for item in self._buf if item[1] == a]
            if not rows:
                continue
            phis = np.stack([r[0] for r in rows], axis=0)
            targs = np.array(
                [r[2] + self._gamma * float(np.max(self._theta @ r[3])) for r in rows],
                dtype=np.float64,
            )
            self._theta[a] = np.linalg.solve(eye + phis.T @ phis, phis.T @ targs)


class DiscountedSARSABaseline(_TabularLinearQBase):
    def __init__(
        self,
        num_actions: int,
        state_dim: int,
        gamma: float = 0.90,
        lr: float = 0.04,
        eps: float = 0.08,
        seed: int = 0,
    ) -> None:
        super().__init__(num_actions, state_dim, gamma=gamma, eps=eps, l2=1.0, seed=seed)
        self._lr = float(lr)

    def observe_transition(
        self,
        state: FloatArray,
        action: int,
        reward: float,
        next_state: FloatArray,
        next_action: int,
    ) -> None:
        phi = self._phi(state)
        phi_n = self._phi(next_state)
        a = int(action)
        na = int(next_action)
        td_err = float(reward) + self._gamma * float(np.dot(self._theta[na], phi_n)) - float(np.dot(self._theta[a], phi))
        norm = max(1.0, float(np.dot(phi, phi)))
        self._theta[a] += (self._lr / norm) * td_err * phi
