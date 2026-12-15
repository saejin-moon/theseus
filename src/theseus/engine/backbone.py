"""Pluggable slow backbone (Ridge/RFF/LGBM), GBDT leaf co-activation projector, and Auto-CV."""

from __future__ import annotations

import math
from typing import Any

import lightgbm as lgb
import numpy as np
from scipy import sparse as sp_sparse

from theseus.core.math import RandomFourierProjection, weighted_logloss
from theseus.core.types import (
    ExpertType,
    FloatArray,
    IntArray,
    ensure_positive_scalar,
    validate_1d_float,
    validate_2d_float,
    validate_weights,
)
from theseus.engine.config import AdaptiveConfig


class GBDTLeafProjector:
    """Fast GBDT leaf-index co-activation embedding via randomized SVD lookup table."""

    embed_dim: int
    seed: int

    def __init__(self, embed_dim: int = 8, seed: int = 0) -> None:
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {embed_dim}")
        self.embed_dim = int(embed_dim)
        self.seed = int(seed)
        self._is_fitted = False
        self._lookup: FloatArray | None = None
        self._arm_tree_offsets: dict[int, list[tuple[int, int]]] = {}
        self._n_trees_total = 0

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def _reset(self) -> None:
        self._is_fitted = False
        self._lookup = None
        self._arm_tree_offsets = {}
        self._n_trees_total = 0

    def fit_from_boosters(
        self,
        boosters: list[Any | None],
        X_raw: FloatArray,
        num_leaves_bound: int | None = None,
    ) -> bool:
        was_fitted = self._is_fitted
        X_arr = validate_2d_float(X_raw, name="X_raw", allow_1d=False)
        active = [(a, b) for a, b in enumerate(boosters) if b is not None]
        if not active or X_arr.shape[0] < 2:
            self._reset()
            return was_fitted

        n = X_arr.shape[0]
        rows_idx: list[np.ndarray] = []
        cols_idx: list[np.ndarray] = []
        offsets: dict[int, list[tuple[int, int]]] = {}
        total_leaves = 0
        n_trees_total = 0
        row_range = np.arange(n, dtype=np.int64)

        for arm_idx, booster in active:
            leaves = np.asarray(booster.predict(X_arr, pred_leaf=True), dtype=np.int64)
            if leaves.ndim == 1:
                leaves = leaves[:, None]
            arm_offs: list[tuple[int, int]] = []
            for t in range(leaves.shape[1]):
                col = np.maximum(leaves[:, t], 0)
                max_l = int(np.max(col)) + 1
                n_l = max(max_l, int(num_leaves_bound)) if num_leaves_bound is not None else max_l
                col = np.minimum(col, n_l - 1)
                arm_offs.append((total_leaves, n_l))
                rows_idx.append(row_range)
                cols_idx.append(total_leaves + col)
                total_leaves += n_l
                n_trees_total += 1
            offsets[arm_idx] = arm_offs

        if total_leaves < 1 or n_trees_total < 1:
            self._reset()
            return was_fitted

        data = np.ones(n * n_trees_total, dtype=np.float64)
        mat = sp_sparse.csr_matrix(
            (data, (np.concatenate(rows_idx), np.concatenate(cols_idx))),
            shape=(n, total_leaves),
        )
        k = min(self.embed_dim, total_leaves, n - 1)
        lookup = np.zeros((total_leaves, self.embed_dim), dtype=np.float64)
        if k >= 1:
            rng = np.random.default_rng(self.seed)
            oversample = min(4, max(0, total_leaves - k))
            omega = rng.normal(size=(total_leaves, k + oversample))
            y_proj = mat @ omega
            q_mat, _ = np.linalg.qr(y_proj, mode="reduced")
            b_mat = q_mat.T @ mat
            _, _, vt = np.linalg.svd(b_mat, full_matrices=False)
            scale = 1.0 / math.sqrt(float(n_trees_total))
            lookup[:, :k] = vt[:k].T * scale

        self._lookup = lookup
        self._arm_tree_offsets = offsets
        self._n_trees_total = n_trees_total
        self._is_fitted = True
        return True

    def transform(
        self,
        boosters: list[Any | None],
        X_raw: FloatArray,
        precomputed_leaves: dict[int, IntArray] | None = None,
    ) -> FloatArray:
        X_arr = validate_2d_float(X_raw, name="X_raw", allow_1d=True)
        n = X_arr.shape[0]
        if n == 0 or not self._is_fitted or self._lookup is None:
            return np.zeros((n, self.embed_dim), dtype=np.float64)

        out = np.zeros((n, self.embed_dim), dtype=np.float64)
        for arm_idx, arm_offs in self._arm_tree_offsets.items():
            if arm_idx >= len(boosters):
                continue
            booster = boosters[arm_idx]
            if booster is None:
                continue
            if precomputed_leaves is not None and arm_idx in precomputed_leaves:
                leaves = np.asarray(precomputed_leaves[arm_idx], dtype=np.int64)
            else:
                leaves = np.asarray(booster.predict(X_arr, pred_leaf=True), dtype=np.int64)
            if leaves.ndim == 1:
                leaves = leaves[:, None]
            for t, (off, n_l) in enumerate(arm_offs):
                if t >= leaves.shape[1]:
                    break
                idx = off + np.clip(leaves[:, t], 0, n_l - 1)
                out += self._lookup[idx]
        return out

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "embed_dim": self.embed_dim,
            "seed": self.seed,
            "is_fitted": self._is_fitted,
            "lookup": None if self._lookup is None else self._lookup.tolist(),
            "arm_tree_offsets": {str(k): v for k, v in self._arm_tree_offsets.items()},
            "n_trees_total": self._n_trees_total,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> GBDTLeafProjector:
        proj = cls(embed_dim=int(state["embed_dim"]), seed=int(state["seed"]))
        proj._is_fitted = bool(state["is_fitted"])
        proj._lookup = None if state["lookup"] is None else np.asarray(state["lookup"], dtype=np.float64)
        proj._arm_tree_offsets = {
            int(k): [(int(o), int(nl)) for o, nl in v]
            for k, v in state["arm_tree_offsets"].items()
        }
        proj._n_trees_total = int(state["n_trees_total"])
        return proj


class AutoCVController:
    """Tracks outlier-clamped MSE or sparse-binary Bernoulli deviance across experts."""

    def __init__(
        self,
        initial_expert: ExpertType = "ridge",
        leaf_active: bool = False,
    ) -> None:
        self._active_expert: ExpertType = initial_expert
        self._leaf_active = bool(leaf_active)
        self._cv_rows = 0
        self._using_deviance: bool | None = None
        self._ema_ridge: float | None = None
        self._ema_lgbm: float | None = None
        self._ema_leaf: float | None = None
        self._dwell_batches = 0
        self._refits_since_switch = 0

    @property
    def active_expert(self) -> ExpertType:
        return self._active_expert

    @property
    def leaf_active(self) -> bool:
        return self._leaf_active

    @property
    def cv_rows(self) -> int:
        return self._cv_rows

    @property
    def using_deviance(self) -> bool | None:
        return self._using_deviance

    def reset_leaf(self) -> None:
        self._leaf_active = False
        self._ema_leaf = None
        if self._active_expert == "lgbm+leaf":
            self._active_expert = "lgbm"

    def _ema_step(self, prev: float | None, val: float, alpha: float) -> float:
        return val if prev is None else (1.0 - alpha) * prev + alpha * val

    def update(
        self,
        err_ridge: FloatArray,
        err_lgbm: FloatArray,
        err_leaf: FloatArray | None,
        scale: float,
        n_obs: int,
        has_any_lgbm: bool,
        leaf_fitted: bool,
        cv_halflife_rows: float,
        cv_min_rows: int,
        cv_hysteresis: float,
        use_fast_auto: bool,
        auto_min_dwell_batches: int,
        auto_binary_cv_deviance: bool,
        is_sparse_binary_rewards: bool,
        rewards: FloatArray | None = None,
        valid_mask: Any = None,
    ) -> None:
        _ = (use_fast_auto, valid_mask)
        if n_obs <= 0:
            return
        want_deviance = bool(
            auto_binary_cv_deviance and is_sparse_binary_rewards and rewards is not None
        )
        if self._using_deviance is not None and want_deviance != self._using_deviance:
            self._ema_ridge = None
            self._ema_lgbm = None
            self._ema_leaf = None
            self._cv_rows = 0
            self._dwell_batches = 0
        self._using_deviance = want_deviance

        self._cv_rows += int(n_obs)
        self._dwell_batches += 1

        cap = 20.0 if want_deviance else (4.0 * max(float(scale), 1e-6)) ** 2
        loss_r = float(np.mean(np.minimum(np.asarray(err_ridge, dtype=np.float64), cap)))
        loss_l = float(np.mean(np.minimum(np.asarray(err_lgbm, dtype=np.float64), cap)))

        alpha = 1.0 - math.exp(-math.log(2.0) * float(n_obs) / max(float(cv_halflife_rows), 1.0))
        self._ema_ridge = self._ema_step(self._ema_ridge, loss_r, alpha)
        if has_any_lgbm:
            self._ema_lgbm = self._ema_step(self._ema_lgbm, loss_l, alpha)
        else:
            self._ema_lgbm = None
        if leaf_fitted and err_leaf is not None and has_any_lgbm:
            loss_lf = float(np.mean(np.minimum(np.asarray(err_leaf, dtype=np.float64), cap)))
            self._ema_leaf = self._ema_step(self._ema_leaf, loss_lf, alpha)
        else:
            self._ema_leaf = None

        if not has_any_lgbm:
            if self._active_expert != "ridge":
                self._active_expert = "ridge"
                self._leaf_active = False
                self._dwell_batches = 0
            return

        if self._cv_rows < int(cv_min_rows) or self._dwell_batches < int(auto_min_dwell_batches):
            return

        candidates: dict[ExpertType, float] = {"ridge": self._ema_ridge}
        if self._ema_lgbm is not None:
            candidates["lgbm"] = self._ema_lgbm
        if leaf_fitted and self._ema_leaf is not None:
            candidates["lgbm+leaf"] = self._ema_leaf

        cur = self._active_expert if self._active_expert in candidates else "ridge"
        best = min(candidates, key=lambda k: candidates[k])
        if best != cur and candidates[best] < candidates[cur] * (1.0 - float(cv_hysteresis)):
            self._active_expert = best
            self._leaf_active = best == "lgbm+leaf"
            self._dwell_batches = 0
            self._refits_since_switch = 0

    def record_refit(self, switched_recently: bool, max_shift_prob: float) -> None:
        if switched_recently or max_shift_prob > 0.3:
            self._refits_since_switch = 0
        else:
            self._refits_since_switch += 1

    def recommended_refit_interval(
        self,
        base_every: int,
        max_shift_prob: float,
        conf_rows: int,
        has_any_lgbm: bool,
        use_fast_auto: bool,
        adaptive_backoff: bool,
        high_dim: bool = False,
    ) -> int:
        _ = (conf_rows, has_any_lgbm, use_fast_auto)
        base = max(1, int(base_every))
        if not adaptive_backoff or max_shift_prob > 0.3:
            return base
        mult = min(4, 1 + self._refits_since_switch // 2)
        if high_dim:
            mult = min(6, mult * 2)
        return base * mult

    def should_throttle_nl_shadow(self, use_fast_auto: bool) -> bool:
        return bool(use_fast_auto and self._active_expert == "ridge" and self._refits_since_switch >= 4)

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "active_expert": self._active_expert,
            "leaf_active": self._leaf_active,
            "cv_rows": self._cv_rows,
            "using_deviance": self._using_deviance,
            "ema_ridge": self._ema_ridge,
            "ema_lgbm": self._ema_lgbm,
            "ema_leaf": self._ema_leaf,
            "dwell_batches": self._dwell_batches,
            "refits_since_switch": self._refits_since_switch,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> AutoCVController:
        ctrl = cls(
            initial_expert=state["active_expert"],
            leaf_active=bool(state["leaf_active"]),
        )
        ctrl._cv_rows = int(state["cv_rows"])
        ctrl._using_deviance = state["using_deviance"]
        ctrl._ema_ridge = state["ema_ridge"]
        ctrl._ema_lgbm = state["ema_lgbm"]
        ctrl._ema_leaf = state["ema_leaf"]
        ctrl._dwell_batches = int(state["dwell_batches"])
        ctrl._refits_since_switch = int(state["refits_since_switch"])
        return ctrl


class PluggableSlowBackbone:
    """Slow backbone supporting `ridge`, `lgbm`, `rff`, and `auto` OOS/deviance-gated promotion."""

    num_arms: int
    feature_dim: int
    config: AdaptiveConfig
    refit_count: int

    def __init__(
        self, num_arms: int, feature_dim: int, config: AdaptiveConfig
    ) -> None:
        if num_arms < 1:
            raise ValueError(f"num_arms must be >= 1, got {num_arms}")
        if feature_dim < 1:
            raise ValueError(f"feature_dim must be >= 1, got {feature_dim}")
        self.num_arms = int(num_arms)
        self.feature_dim = int(feature_dim)
        self.config = config
        self.refit_count = 0

        self._rff: RandomFourierProjection | None = None
        if config.backbone_type == "rff" and config.rff_dim > 0:
            self._rff = RandomFourierProjection(
                input_dim=self.feature_dim,
                rff_dim=config.rff_dim,
                gamma=config.rff_gamma,
                seed=config.seed,
            )
            self._param_dim = 1 + self.feature_dim + config.rff_dim
        else:
            self._param_dim = 1 + self.feature_dim

        l2 = ensure_positive_scalar(config.backbone_l2, name="backbone_l2")
        reg_diag = np.full(self._param_dim, l2, dtype=np.float64)
        reg_diag[0] = max(l2 * 0.1, 1e-4)
        self._reg_diag = reg_diag
        self._A = np.broadcast_to(np.diag(reg_diag), (self.num_arms, self._param_dim, self._param_dim)).copy()
        self._b = np.zeros((self.num_arms, self._param_dim), dtype=np.float64)
        self._theta = np.zeros((self.num_arms, self._param_dim), dtype=np.float64)
        self._inv_A = np.broadcast_to(
            np.diag(1.0 / reg_diag), (self.num_arms, self._param_dim, self._param_dim)
        ).copy()
        self._lgbm_boosters: list[Any | None] = [None] * self.num_arms
        self._lgbm_is_binary: list[bool] = [False] * self.num_arms
        self._res_boosters: list[Any | None] = [None] * self.num_arms

    @property
    def param_dim(self) -> int:
        return self._param_dim

    @property
    def theta(self) -> FloatArray:
        return self._theta.copy()

    @property
    def lgbm_boosters(self) -> list[Any | None]:
        return list(self._lgbm_boosters)

    def has_any_lgbm(self) -> bool:
        return any(b is not None for b in self._lgbm_boosters)

    def has_any_res_booster(self) -> bool:
        return any(b is not None for b in self._res_boosters)

    def backbone_phi(self, X_std: FloatArray) -> FloatArray:
        Xs = validate_2d_float(X_std, name="X_std", allow_1d=True, expected_cols=self.feature_dim)
        n = Xs.shape[0]
        if n == 0:
            return np.empty((0, self._param_dim), dtype=np.float64)
        ones = np.ones((n, 1), dtype=np.float64)
        if self._rff is not None:
            return np.hstack([ones, self._rff.transform(Xs)])
        return np.hstack([ones, Xs])

    def _solve_arm(self, a: int) -> None:
        self._theta[a] = np.linalg.solve(self._A[a], self._b[a])
        self._inv_A[a] = np.linalg.inv(self._A[a])

    def update_ridge(
        self,
        X_std: FloatArray,
        actions: IntArray | None,
        targets: FloatArray,
        sample_weights: FloatArray | None = None,
        gamma: float = 1.0,
    ) -> None:
        Xs = validate_2d_float(X_std, name="X_std", allow_1d=False, expected_cols=self.feature_dim)
        n = Xs.shape[0]
        if n == 0:
            return
        gam = float(min(max(gamma, 1e-4), 1.0))
        reg_mat = np.diag(self._reg_diag) if gam < 0.999999 else None
        phi = self.backbone_phi(Xs)
        w = validate_weights(sample_weights, n, name="sample_weights")
        if actions is None:
            t_arr = np.asarray(targets, dtype=np.float64)
            if t_arr.ndim == 1:
                t_mat = np.broadcast_to(t_arr[:, None], (n, self.num_arms))
            else:
                t_mat = validate_2d_float(t_arr, name="targets", expected_cols=self.num_arms)
            phi_w = phi if w is None else phi * w[:, None]
            gram_add = phi_w.T @ phi
            g_all = (gam ** float(n)) if reg_mat is not None else 1.0
            for a in range(self.num_arms):
                if reg_mat is not None:
                    self._A[a] = g_all * self._A[a] + (1.0 - g_all) * reg_mat + gram_add
                    self._b[a] = g_all * self._b[a] + phi_w.T @ t_mat[:, a]
                else:
                    self._A[a] += gram_add
                    self._b[a] += phi_w.T @ t_mat[:, a]
                self._solve_arm(a)
            return

        acts = np.asarray(actions, dtype=np.int64)
        t_vec = validate_1d_float(targets, expected_len=n, name="targets")
        for a in range(self.num_arms):
            idx = acts == a
            if not np.any(idx):
                continue
            phi_a = phi[idx]
            t_a = t_vec[idx]
            g_a = (gam ** float(phi_a.shape[0])) if reg_mat is not None else 1.0
            if reg_mat is not None:
                self._A[a] = g_a * self._A[a] + (1.0 - g_a) * reg_mat
                self._b[a] = g_a * self._b[a]
            if w is not None:
                w_a = w[idx]
                phi_aw = phi_a * w_a[:, None]
                self._A[a] += phi_aw.T @ phi_a
                self._b[a] += phi_aw.T @ t_a
            else:
                self._A[a] += phi_a.T @ phi_a
                self._b[a] += phi_a.T @ t_a
            self._solve_arm(a)

    def rebuild_ridge(
        self,
        X_std_all: FloatArray,
        actions: IntArray | None,
        targets: FloatArray,
        sample_weights: FloatArray | None = None,
    ) -> None:
        self._A[:] = np.diag(self._reg_diag)[None, :, :]
        self._b.fill(0.0)
        self._theta.fill(0.0)
        self._inv_A[:] = np.diag(1.0 / self._reg_diag)[None, :, :]
        self.update_ridge(X_std_all, actions, targets, sample_weights=sample_weights)

    def _fit_lgbm_model(
        self,
        X_raw: FloatArray,
        y: FloatArray,
        sample_weights: FloatArray | None,
        arm_idx: int,
        is_sparse_binary: bool,
    ) -> Any:
        params: dict[str, Any] = {
            "objective": "binary" if is_sparse_binary else "regression",
            "num_leaves": int(self.config.backbone_num_leaves),
            "learning_rate": float(self.config.backbone_lr),
            "min_data_in_leaf": max(5, min(20, max(5, X_raw.shape[0] // 10))),
            "bin_construct_sample_cnt": min(200000, max(X_raw.shape[0], 100)),
            "seed": int(self.config.seed + arm_idx),
            "num_threads": 1,
            "verbose": -1,
        }
        y_tr = (y > 0.5).astype(np.float64) if is_sparse_binary else y
        ds = lgb.Dataset(X_raw, label=y_tr, weight=sample_weights, free_raw_data=True)
        return lgb.train(params, ds, num_boost_round=int(self.config.backbone_n_estimators))

    def _fit_res_tree_model(self, X_raw: FloatArray, res_y: FloatArray, arm_idx: int) -> Any:
        params: dict[str, Any] = {
            "objective": "regression",
            "num_leaves": 12,
            "max_depth": 4,
            "reg_lambda": 8.0,
            "learning_rate": 0.05,
            "min_data_in_leaf": max(10, min(25, max(10, X_raw.shape[0] // 12))),
            "subsample": 0.85,
            "colsample_bytree": 0.9,
            "seed": int(self.config.seed + 100 + arm_idx),
            "num_threads": 1,
            "verbose": -1,
        }
        ds = lgb.Dataset(X_raw, label=res_y, free_raw_data=True)
        return lgb.train(params, ds, num_boost_round=40)

    def refit_tree_residuals(
        self,
        X_raw: FloatArray,
        X_std: FloatArray,
        actions: IntArray | None,
        targets: FloatArray,
    ) -> None:
        if X_raw.shape[0] < int(self.config.backbone_min_rows):
            return
        phi_all = self.backbone_phi(X_std)
        reg_mat = np.diag(self._reg_diag)
        t_arr = np.asarray(targets, dtype=np.float64)

        for a in range(self.num_arms):
            if actions is None:
                Xr_a = X_raw[-4000:]
                phi_a = phi_all[-4000:]
                y_a = (t_arr[:, a] if t_arr.ndim == 2 else t_arr)[-4000:]
            else:
                idx = np.asarray(actions, dtype=np.int64) == a
                Xr_a = X_raw[idx][-4000:]
                phi_a = phi_all[idx][-4000:]
                y_a = t_arr[idx][-4000:]
            n_a = Xr_a.shape[0]
            if n_a < max(80, int(self.config.backbone_min_arm_rows)) or float(np.var(y_a)) <= 1e-12:
                self._res_boosters[a] = None
                continue

            c1 = n_a // 3
            c2 = (2 * n_a) // 3
            if c1 < 30 or (c2 - c1) < 20 or (n_a - c2) < 20:
                continue
            err_ridge: list[FloatArray] = []
            err_combo: list[FloatArray] = []
            for tr_end, va_end in ((c1, c2), (c2, n_a)):
                tr = slice(0, tr_end)
                va = slice(tr_end, va_end)
                if float(np.var(y_a[tr])) <= 1e-12:
                    continue
                th = np.linalg.solve(reg_mat + phi_a[tr].T @ phi_a[tr], phi_a[tr].T @ y_a[tr])
                p_tr = phi_a[tr] @ th
                p_va = phi_a[va] @ th
                b_res = self._fit_res_tree_model(Xr_a[tr], y_a[tr] - p_tr, a)
                t_va = np.asarray(b_res.predict(Xr_a[va]), dtype=np.float64).ravel()
                t_std = max(float(np.std(y_a[tr] - p_tr)), 1e-3)
                t_va = np.clip(t_va, -2.5 * t_std, 2.5 * t_std)
                err_ridge.append((y_a[va] - p_va) ** 2)
                err_combo.append((y_a[va] - (p_va + t_va)) ** 2)

            if not err_ridge:
                continue
            if float(np.mean(np.concatenate(err_combo))) < 0.96 * float(np.mean(np.concatenate(err_ridge))):
                th_full = np.linalg.solve(reg_mat + phi_a.T @ phi_a, phi_a.T @ y_a)
                self._res_boosters[a] = self._fit_res_tree_model(Xr_a, y_a - (phi_a @ th_full), a)
            else:
                self._res_boosters[a] = None

    def predict_tree_residual(self, X_raw: FloatArray) -> FloatArray | None:
        if not self.has_any_res_booster():
            return None
        n = X_raw.shape[0]
        adj = np.zeros((n, self.num_arms), dtype=np.float64)
        for a, b in enumerate(self._res_boosters):
            if b is not None and n > 0:
                adj[:, a] = np.asarray(b.predict(X_raw), dtype=np.float64).ravel() * 0.85
        return adj

    def _predict_booster(self, booster: Any, X_raw: FloatArray, is_binary: bool) -> FloatArray:
        raw = np.asarray(booster.predict(X_raw), dtype=np.float64).ravel()
        if is_binary:
            return np.clip(raw, 1e-6, 1.0 - 1e-6)
        return raw

    def refit_nonlinear(
        self,
        X_raw: FloatArray,
        X_std: FloatArray,
        actions: IntArray | None,
        targets: FloatArray,
        update_live_ridge: bool = True,
        sample_weights: FloatArray | None = None,
        is_sparse_binary: bool = False,
        force_cv: bool = True,
    ) -> list[int]:
        Xr = validate_2d_float(X_raw, name="X_raw", allow_1d=False)
        Xs = validate_2d_float(X_std, name="X_std", allow_1d=False, expected_cols=self.feature_dim)
        n = Xr.shape[0]
        if update_live_ridge:
            self.rebuild_ridge(Xs, actions, targets, sample_weights=sample_weights)

        self.refit_count += 1
        changed: list[int] = []
        if self.config.backbone_type in ("ridge", "rff"):
            for a in range(self.num_arms):
                if self._lgbm_boosters[a] is not None:
                    self._lgbm_boosters[a] = None
                    self._lgbm_is_binary[a] = False
                    changed.append(a)
            return changed

        if n < int(self.config.backbone_min_rows):
            return changed

        w_all = validate_weights(sample_weights, n, name="sample_weights")
        t_arr = np.asarray(targets, dtype=np.float64)

        for a in range(self.num_arms):
            if actions is None:
                Xr_a = Xr
                Xs_a = Xs
                y_a = t_arr[:, a] if t_arr.ndim == 2 else t_arr
                w_a = w_all
            else:
                idx = np.asarray(actions, dtype=np.int64) == a
                Xr_a = Xr[idx]
                Xs_a = Xs[idx]
                y_a = t_arr[idx]
                w_a = None if w_all is None else w_all[idx]

            n_a = Xr_a.shape[0]
            if n_a < int(self.config.backbone_min_arm_rows) or float(np.var(y_a)) <= 1e-12:
                if self._lgbm_boosters[a] is not None:
                    self._lgbm_boosters[a] = None
                    self._lgbm_is_binary[a] = False
                    changed.append(a)
                continue

            if self.config.backbone_type == "lgbm":
                self._lgbm_boosters[a] = self._fit_lgbm_model(Xr_a, y_a, w_a, a, is_sparse_binary)
                self._lgbm_is_binary[a] = is_sparse_binary
                changed.append(a)
                continue

            # backbone_type == "auto"
            if not force_cv:
                if self._lgbm_boosters[a] is not None:
                    self._lgbm_boosters[a] = self._fit_lgbm_model(
                        Xr_a, y_a, w_a, a, is_sparse_binary
                    )
                    self._lgbm_is_binary[a] = is_sparse_binary
                    changed.append(a)
                continue

            # 2-fold OOS CV comparing Ridge vs LightGBM (1.5% promotion threshold)
            f0 = np.arange(0, n_a, 2, dtype=np.int64)
            f1 = np.arange(1, n_a, 2, dtype=np.int64)
            phi_a = self.backbone_phi(Xs_a)
            ridge_preds = np.empty(n_a, dtype=np.float64)
            lgbm_preds = np.empty(n_a, dtype=np.float64)
            reg_mat = np.diag(self._reg_diag)

            for tr, va in ((f0, f1), (f1, f0)):
                w_tr = np.ones(len(tr), dtype=np.float64) if w_a is None else w_a[tr]
                phi_tr_w = phi_a[tr] * w_tr[:, None]
                theta_f = np.linalg.solve(reg_mat + phi_tr_w.T @ phi_a[tr], phi_tr_w.T @ y_a[tr])
                ridge_preds[va] = phi_a[va] @ theta_f
                b_f = self._fit_lgbm_model(Xr_a[tr], y_a[tr], None if w_a is None else w_a[tr], a, is_sparse_binary)
                lgbm_preds[va] = self._predict_booster(b_f, Xr_a[va], is_sparse_binary)

            w_eval = np.ones(n_a, dtype=np.float64) if w_a is None else w_a
            w_sum = max(float(np.sum(w_eval)), 1e-15)
            if is_sparse_binary:
                ridge_p = np.clip(ridge_preds, 1e-6, 1.0 - 1e-6)
                ridge_cv = weighted_logloss(y_a, ridge_p, w_eval)
                lgbm_cv = weighted_logloss(y_a, lgbm_preds, w_eval)
            else:
                ridge_cv = float(np.sum(w_eval * ((ridge_preds - y_a) ** 2)) / w_sum)
                lgbm_cv = float(np.sum(w_eval * ((lgbm_preds - y_a) ** 2)) / w_sum)

            if lgbm_cv < 0.985 * ridge_cv:
                self._lgbm_boosters[a] = self._fit_lgbm_model(Xr_a, y_a, w_a, a, is_sparse_binary)
                self._lgbm_is_binary[a] = is_sparse_binary
                changed.append(a)
            elif self._lgbm_boosters[a] is not None:
                self._lgbm_boosters[a] = None
                self._lgbm_is_binary[a] = False
                changed.append(a)

        return changed

    def predict_ridge_only(self, X_std: FloatArray) -> tuple[FloatArray, FloatArray]:
        return self.predict_ridge_with_pending(X_std, None)

    def predict_ridge_with_pending(
        self, X_std: FloatArray, pend_gram: FloatArray | None
    ) -> tuple[FloatArray, FloatArray]:
        Xs = validate_2d_float(X_std, name="X_std", allow_1d=True, expected_cols=self.feature_dim)
        n = Xs.shape[0]
        if n == 0:
            return (
                np.empty((0, self.num_arms), dtype=np.float64),
                np.empty((0, self.num_arms), dtype=np.float64),
            )
        phi = self.backbone_phi(Xs)
        mean = phi @ self._theta.T
        if pend_gram is None:
            inv_mats = self._inv_A
        else:
            inv_mats = np.linalg.inv(self._A + pend_gram)
        var = np.maximum(np.einsum("ni,aij,nj->na", phi, inv_mats, phi), 0.0)
        return mean, var

    def predict_ridge_chosen(self, X_std: FloatArray, actions: IntArray) -> FloatArray:
        mean, _ = self.predict_ridge_only(X_std)
        if mean.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        acts = np.asarray(actions, dtype=np.int64)
        return mean[np.arange(mean.shape[0]), acts]

    def predict_chosen_lgbm(
        self,
        X_raw: FloatArray,
        actions: IntArray,
        ridge_chosen: FloatArray,
        precomputed_leaves: dict[int, IntArray] | None = None,
    ) -> FloatArray:
        _ = precomputed_leaves
        Xr = validate_2d_float(X_raw, name="X_raw", allow_1d=True)
        out = np.asarray(ridge_chosen, dtype=np.float64).copy()
        if Xr.shape[0] == 0:
            return out
        acts = np.asarray(actions, dtype=np.int64)
        for a in range(self.num_arms):
            booster = self._lgbm_boosters[a]
            if booster is None:
                continue
            idx = acts == a
            if np.any(idx):
                out[idx] = self._predict_booster(booster, Xr[idx], self._lgbm_is_binary[a])
        return out

    def predict(
        self,
        X_raw: FloatArray,
        X_std: FloatArray,
        pend_gram: FloatArray | None = None,
        precomputed_leaves: dict[int, IntArray] | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        _ = precomputed_leaves
        Xr = validate_2d_float(X_raw, name="X_raw", allow_1d=True)
        mean, var = self.predict_ridge_with_pending(X_std, pend_gram)
        if Xr.shape[0] == 0:
            return mean, var
        for a in range(self.num_arms):
            booster = self._lgbm_boosters[a]
            if booster is not None:
                mean[:, a] = self._predict_booster(booster, Xr, self._lgbm_is_binary[a])
        return mean, var

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "num_arms": self.num_arms,
            "feature_dim": self.feature_dim,
            "refit_count": self.refit_count,
            "param_dim": self._param_dim,
            "reg_diag": self._reg_diag.tolist(),
            "A": self._A.tolist(),
            "b": self._b.tolist(),
            "theta": self._theta.tolist(),
            "inv_A": self._inv_A.tolist(),
            "lgbm_boosters": [
                None if b is None else b.model_to_string() for b in self._lgbm_boosters
            ],
            "lgbm_is_binary": list(self._lgbm_is_binary),
            "res_boosters": [
                None if b is None else b.model_to_string() for b in self._res_boosters
            ],
        }

    @classmethod
    def from_state_dict(
        cls, state: dict[str, Any], config: AdaptiveConfig
    ) -> PluggableSlowBackbone:
        bb = cls(
            num_arms=int(state["num_arms"]),
            feature_dim=int(state["feature_dim"]),
            config=config,
        )
        bb.refit_count = int(state["refit_count"])
        bb._reg_diag = np.asarray(state["reg_diag"], dtype=np.float64)
        bb._A = np.asarray(state["A"], dtype=np.float64)
        bb._b = np.asarray(state["b"], dtype=np.float64)
        bb._theta = np.asarray(state["theta"], dtype=np.float64)
        bb._inv_A = np.asarray(state["inv_A"], dtype=np.float64)
        bb._lgbm_is_binary = [bool(x) for x in state["lgbm_is_binary"]]
        bb._lgbm_boosters = [
            None if s is None else lgb.Booster(model_str=s)
            for s in state["lgbm_boosters"]
        ]
        bb._res_boosters = [
            None if s is None else lgb.Booster(model_str=s)
            for s in state.get("res_boosters", [None] * bb.num_arms)
        ]
        return bb
