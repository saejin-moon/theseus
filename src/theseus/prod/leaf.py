"""GBDT Leaf-Embedding Online Projector for `theseus.prod`.

Extracts a top-k randomized-SVD lookup embedding of LightGBM leaf co-activations from
`booster.predict(X, pred_leaf=True)` at slow refits, enabling low-millisecond online
nonlinear residual adaptation inside `DelayCalibratedLinearResidual` without violating
exact additive explanation identities (`base_score + recent_shift_delta == predicted_value`).
"""

from __future__ import annotations

from typing import Any

import numpy as np


class ProdGBDTLeafProjector:
    """Fast GBDT leaf-index co-activation embedding via randomized SVD table lookup."""

    def __init__(self, embed_dim: int = 8, seed: int = 0) -> None:
        self.embed_dim = max(int(embed_dim), 1)
        self.seed = int(seed)
        self._active_arms: list[int] = []
        self._offsets: list[np.ndarray] = []
        self._max_leaves: list[np.ndarray] = []
        self._proj_table: np.ndarray | None = None
        self._mean_vec: np.ndarray | None = None
        self._std_vec: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self._proj_table is not None and len(self._active_arms) > 0

    def fit_from_boosters(
        self,
        boosters: list[Any | None],
        X_raw: np.ndarray,
    ) -> bool:
        """Build a compact leaf-index lookup projection table from active LightGBM boosters."""
        was_fitted = self.is_fitted
        n = int(X_raw.shape[0])
        active = [(a, b) for a, b in enumerate(boosters) if b is not None]
        if not active or n < 30:
            self._active_arms = []
            self._proj_table = None
            return was_fitted

        if n > 2000:
            step = max(n // 2000, 1)
            X_fit = np.ascontiguousarray(X_raw[::step][:2000], dtype=np.float64)
        else:
            X_fit = np.ascontiguousarray(X_raw, dtype=np.float64)
        nf = int(X_fit.shape[0])

        all_leaf_blocks: list[np.ndarray] = []
        active_arms: list[int] = []
        offsets_list: list[np.ndarray] = []
        max_leaves_list: list[np.ndarray] = []
        cursor = 0

        for a, booster in active:
            raw_leaves = np.asarray(
                booster.predict(X_fit, pred_leaf=True, validate_features=False),
                dtype=np.int64,
            )
            if raw_leaves.ndim == 1:
                raw_leaves = raw_leaves.reshape(nf, 1)
            raw_leaves = np.maximum(raw_leaves, 0)
            n_trees = raw_leaves.shape[1]
            max_l = np.maximum(np.max(raw_leaves, axis=0) + 1, 2)
            trees_info = booster.dump_model().get("tree_info", [])
            if len(trees_info) >= n_trees:
                model_max_l = np.array(
                    [max(int(trees_info[t_i].get("num_leaves", 2)), 2) for t_i in range(n_trees)],
                    dtype=np.int64,
                )
                max_l = np.maximum(max_l, model_max_l)
            offs = np.empty(n_trees, dtype=np.int64)
            for t_i in range(n_trees):
                offs[t_i] = cursor
                cursor += int(max_l[t_i])
            active_arms.append(a)
            offsets_list.append(offs)
            max_leaves_list.append(max_l)
            all_leaf_blocks.append(raw_leaves + offs[None, :])

        total_leaves = cursor
        if total_leaves <= 2:
            self._active_arms = []
            self._proj_table = None
            return was_fitted

        rng = np.random.default_rng(self.seed + 413)
        proj_r = min(max(self.embed_dim * 3, 16), total_leaves, nf)
        omega = rng.normal(0.0, 1.0 / np.sqrt(proj_r), size=(total_leaves, proj_r))

        Z = np.zeros((nf, proj_r), dtype=np.float64)
        total_trees = 0
        for blk in all_leaf_blocks:
            total_trees += blk.shape[1]
            Z += omega[blk].sum(axis=1)
        Z /= max(float(total_trees), 1.0)
        Zc = Z - np.mean(Z, axis=0, keepdims=True)

        _, _, vt = np.linalg.svd(Zc, full_matrices=False)
        k_use = min(self.embed_dim, vt.shape[0])
        basis = vt[:k_use].T
        proj_table = np.zeros((total_leaves, self.embed_dim), dtype=np.float64)
        proj_table[:, :k_use] = (omega @ basis) / max(float(total_trees), 1.0)

        emb_fit = np.zeros((nf, self.embed_dim), dtype=np.float64)
        for blk in all_leaf_blocks:
            emb_fit += proj_table[blk].sum(axis=1)
        mean_v = np.mean(emb_fit, axis=0)
        std_v = np.maximum(np.std(emb_fit, axis=0), 1e-3)

        self._active_arms = active_arms
        self._offsets = offsets_list
        self._max_leaves = max_leaves_list
        self._proj_table = proj_table
        self._mean_vec = mean_v
        self._std_vec = std_v
        return True

    def transform(
        self,
        boosters: list[Any | None],
        X_raw: np.ndarray,
        precomputed_leaves: dict[int, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Hot Path: O(N * T * k) standardized leaf co-activation lookup."""
        n = int(X_raw.shape[0])
        if (
            n == 0
            or self._proj_table is None
            or self._mean_vec is None
            or self._std_vec is None
            or not self._active_arms
        ):
            return np.zeros((n, self.embed_dim), dtype=np.float64)

        X_c: np.ndarray | None = None
        emb = np.zeros((n, self.embed_dim), dtype=np.float64)
        for a, offs, max_l in zip(self._active_arms, self._offsets, self._max_leaves, strict=True):
            raw_leaves = precomputed_leaves.get(a) if precomputed_leaves is not None else None
            if raw_leaves is None:
                booster = boosters[a] if a < len(boosters) else None
                if booster is None:
                    continue
                if X_c is None:
                    X_c = (
                        X_raw
                        if (X_raw.dtype == np.float64 and X_raw.flags.c_contiguous)
                        else np.ascontiguousarray(X_raw, dtype=np.float64)
                    )
                raw_leaves = np.asarray(
                    booster.predict(X_c, pred_leaf=True, validate_features=False),
                    dtype=np.int64,
                )
                if raw_leaves.ndim == 1:
                    raw_leaves = raw_leaves.reshape(n, 1)
                if precomputed_leaves is not None:
                    precomputed_leaves[a] = raw_leaves
            if raw_leaves.ndim == 1:
                raw_leaves = raw_leaves.reshape(n, 1)
            n_trees = min(raw_leaves.shape[1], offs.shape[0])
            leaves = np.clip(raw_leaves[:, :n_trees], 0, max_l[:n_trees][None, :] - 1)
            idx_mat = leaves + offs[:n_trees][None, :]
            emb += self._proj_table[idx_mat].sum(axis=1)

        out = (emb - self._mean_vec[None, :]) / self._std_vec[None, :]
        return np.clip(out, -6.0, 6.0)
