"""Externalized HistoricalStore (O(1) bounded arrays + immutable coarse-era firewall) and
RegimeBank (frame-consistent cross-regime invariant MAP prior, raw slice storage for
recompilation, 0%-traffic shadow incubation, pointer hysteresis, and dormancy culling).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from theseus.core.math_utils import (
    LinearGLMModel,
    compute_feature_stats,
    fit_glm_map,
    per_sample_loss,
)
from theseus.core.types import TaskSpec


class HistoricalStore:
    """Bounded contiguous data store partitioning history into immutable coarse eras for Agent 1."""

    def __init__(self, min_era_size: int = 200, max_rows: int = 12000) -> None:
        self.min_era_size = int(min_era_size)
        self.max_rows = int(max_rows)
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._t: np.ndarray | None = None
        self._total_seen = 0
        self._offset = 0  # absolute row index of self._X[0]
        self._era_boundaries: list[tuple[int, int]] = []  # absolute [start, end) immutable eras
        self._current_era_start = 0

    @property
    def total_rows(self) -> int:
        return 0 if self._X is None else int(self._X.shape[0])

    @property
    def total_seen(self) -> int:
        return self._total_seen

    @property
    def num_finalized_eras(self) -> int:
        return len(self._era_boundaries)

    def append(self, X: np.ndarray, y: np.ndarray, timestamps: np.ndarray) -> None:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        t_arr = np.asarray(timestamps, dtype=np.float64)
        if self._X is None or self._y is None or self._t is None:
            self._X = X_arr.copy()
            self._y = y_arr.copy()
            self._t = t_arr.copy()
        else:
            self._X = np.vstack([self._X, X_arr])
            self._y = np.concatenate([self._y, y_arr], axis=0)
            self._t = np.concatenate([self._t, t_arr], axis=0)
        self._total_seen += int(X_arr.shape[0])

        # Enforce hard max_rows bound cleanly (no unbounded RAM growth)
        if self._X.shape[0] > self.max_rows:
            drop = self._X.shape[0] - self.max_rows
            self._X = self._X[drop:].copy()
            self._y = self._y[drop:].copy()
            self._t = self._t[drop:].copy()
            self._offset += drop
            # Trim expired era boundaries
            self._era_boundaries = [
                (max(s, self._offset), e)
                for (s, e) in self._era_boundaries
                if e - max(s, self._offset) >= max(20, self.min_era_size // 4)
            ]
            self._current_era_start = max(self._current_era_start, self._offset)

    def get_all(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._X is None or self._y is None or self._t is None:
            raise ValueError("HistoricalStore is empty")
        return self._X, self._y, self._t

    def get_recent(self, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
        if self._X is None or self._y is None:
            raise ValueError("HistoricalStore is empty")
        k = min(max(int(n_rows), 1), self._X.shape[0])
        return self._X[-k:], self._y[-k:]

    def maybe_finalize_era(self) -> bool:
        """Finalize the current era ONLY if it meets minimum support N_min."""
        if self._total_seen - self._current_era_start >= self.min_era_size:
            self._era_boundaries.append((self._current_era_start, self._total_seen))
            self._current_era_start = self._total_seen
            return True
        return False

    def get_finalized_eras(
        self,
        tail_guard: int = 100,
        include_unfinalized_tail: bool = False,
    ) -> tuple[list[tuple[int, np.ndarray, np.ndarray]], bool]:
        """Return `(eras, are_finalized)`.

        - When `include_unfinalized_tail=False` (Anti-Recency Firewall ON):
          returns ONLY finalized immutable coarse eras (or coarse guarded prefix blocks
          older than `tail_guard` before first finalization).
        - When `include_unfinalized_tail=True` (explicit `use_firewall=False` ablation):
          appends the unfinalized recent tail directly as an era so the ablation genuinely
          tests firewall leakage rather than a synthetic penalty.
        """
        if self._X is None or self._y is None or self._X.shape[0] == 0:
            return [], False

        if self._era_boundaries:
            eras: list[tuple[int, np.ndarray, np.ndarray]] = []
            for era_id, (abs_s, abs_e) in enumerate(self._era_boundaries):
                loc_s = max(0, abs_s - self._offset)
                loc_e = max(0, abs_e - self._offset)
                if loc_e > loc_s:
                    eras.append((era_id, self._X[loc_s:loc_e], self._y[loc_s:loc_e]))
            if include_unfinalized_tail:
                tail_s = max(0, self._current_era_start - self._offset)
                if self._X.shape[0] > tail_s:
                    eras.append((len(self._era_boundaries), self._X[tail_s:], self._y[tail_s:]))
            return eras, True

        if include_unfinalized_tail:
            return [(0, self._X, self._y)], False

        n = self._X.shape[0]
        guarded_end = max(0, n - int(tail_guard))
        if guarded_end >= 2 * self.min_era_size:
            mid = guarded_end // 2
            return [
                (0, self._X[:mid], self._y[:mid]),
                (1, self._X[mid:guarded_end], self._y[mid:guarded_end]),
            ], False
        if guarded_end >= self.min_era_size:
            return [(0, self._X[:guarded_end], self._y[:guarded_end])], False
        return [(0, self._X, self._y)], False


@dataclass
class RegimeEntry:
    """Single regime specialist stored in RegimeBank with bounded raw slice for recompilation."""

    regime_id: int
    X_raw: np.ndarray
    y_raw: np.ndarray
    model: LinearGLMModel
    created_step: int
    last_active_step: int
    is_mature: bool = True
    incubation_remaining: int = 0
    incubation_losses: list[float] = field(default_factory=list)
    last_eval_loss: float = 1.0
    ema_eval_loss: float | None = None
    dispatch_count: int = 0


class RegimeBank:
    """External dynamic pool of regime specialists with:
    - Common-frame cross-regime Empirical-Bayes invariant MAP prior
    - Raw slice storage for deterministic feature-transform recompilation
    - 0%-traffic shadow incubation before global admission
    - Pointer hysteresis and dormancy culling.
    """

    def __init__(
        self,
        task_spec: TaskSpec,
        max_regimes: int = 12,
        slice_cap: int = 600,
        l2: float = 0.5,
        fisher_prior_strength: float = 6.0,
        fisher_damping: float = 0.25,
        fisher_temp: float = 0.5,
        hysteresis_eps: float = 0.05,
        incubation_batches: int = 1,
        dormancy_batches: int = 80,
        use_fisher_prior: bool = True,
        use_hysteresis: bool = True,
    ) -> None:
        self.task_spec = task_spec
        self.max_regimes = int(max_regimes)
        self.slice_cap = int(slice_cap)
        self.l2 = float(l2)
        self.fisher_prior_strength = float(fisher_prior_strength)
        self.fisher_damping = float(fisher_damping)
        self.fisher_temp = float(fisher_temp)
        self.hysteresis_eps = float(hysteresis_eps)
        self.incubation_batches = int(incubation_batches)
        self.dormancy_batches = int(dormancy_batches)
        self.use_fisher_prior = bool(use_fisher_prior)
        self.use_hysteresis = bool(use_hysteresis)

        self.entries: dict[int, RegimeEntry] = {}
        self._next_id = 0
        self.active_regime_id: int | None = None
        self.total_spawns = 0
        self.total_switches = 0
        self.total_culls = 0

    @property
    def mature_entries(self) -> list[RegimeEntry]:
        return [e for e in self.entries.values() if e.is_mature]

    @property
    def incubating_entries(self) -> list[RegimeEntry]:
        return [e for e in self.entries.values() if not e.is_mature]

    def get_active_entry(self) -> RegimeEntry | None:
        if self.active_regime_id is None:
            return None
        entry = self.entries.get(self.active_regime_id)
        if entry is not None and entry.is_mature:
            return entry
        mature = self.mature_entries
        if not mature:
            return None
        self.active_regime_id = mature[0].regime_id
        return mature[0]

    def compute_invariant_map_prior(
        self,
        target_mean: np.ndarray,
        target_scale: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Compute frame-consistent cross-regime MAP prior in `(target_mean, target_scale)` space.

        Transforms every mature specialist's `(W_k, b_k, H_k)` into the EXACT target
        standardized coordinate frame before aggregating:
        - When >= 2 mature regimes exist, uses Empirical-Bayes inverse inter-regime variance
          precision: coordinates that AGREE across regimes receive high precision (transferring
          true cross-regime invariants), while coordinates that flipped across regimes receive
          low precision (freeing the new specialist to adapt without fighting old contradictions!).
        - When 1 mature regime exists, uses mild curvature-weighted prior transfer.
        """
        if not self.use_fisher_prior:
            return None
        feature_dim = int(target_mean.shape[0])
        compatible = [e for e in self.mature_entries if e.model.weights.shape[0] == feature_dim]
        if not compatible:
            return None

        W_aligned = []
        b_aligned = []
        H_aligned = []
        for entry in compatible:
            w_t, b_t, h_t = entry.model.transform_to_frame(target_mean, target_scale)
            W_aligned.append(w_t)
            b_aligned.append(b_t)
            H_aligned.append(h_t / max(entry.model.n_effective, 1.0))

        W_stack = np.stack(W_aligned, axis=0)  # (K, d, K_out)
        b_stack = np.stack(b_aligned, axis=0)  # (K, K_out)
        H_stack = np.stack(H_aligned, axis=0)  # (K, d, K_out)

        if len(compatible) >= 2:
            # Empirical Bayes across regimes: high precision ONLY on cross-regime invariant coords!
            mu_w = np.mean(W_stack, axis=0)
            mu_b = np.mean(b_stack, axis=0)
            var_w = np.var(W_stack, axis=0)
            var_b = np.var(b_stack, axis=0)
            # Invariant coords (var_w ~ 0) get high precision; flipped coords (var_w >> 0) relax to base l2
            inv_signal_w = 1.0 / (var_w + self.fisher_damping)
            inv_signal_b = 1.0 / (var_b + self.fisher_damping)
            prec_w = np.clip(self.fisher_prior_strength * inv_signal_w, self.l2, 40.0)
            prec_b = np.clip(self.fisher_prior_strength * 0.25 * inv_signal_b, self.l2 * 0.1, 10.0)
            return mu_w, mu_b, prec_w, prec_b

        # Single parent: gentle curvature-damped prior in exact aligned frame
        mu_w = W_stack[0]
        mu_b = b_stack[0]
        curv_w = np.clip(H_stack[0] + self.fisher_damping, self.fisher_damping, 2.0)
        prec_w = 0.5 * self.fisher_prior_strength * curv_w + self.l2
        prec_b = np.full_like(mu_b, self.l2 * 0.5)
        return mu_w, mu_b, prec_w, prec_b

    def _fit_with_optional_prior(
        self,
        X_feat: np.ndarray,
        y: np.ndarray,
        use_prior: bool = True,
    ) -> LinearGLMModel:
        f_mean, f_scale = compute_feature_stats(X_feat)
        prior = (
            self.compute_invariant_map_prior(f_mean, f_scale)
            if (use_prior and self.use_fisher_prior)
            else None
        )
        if prior is None:
            return fit_glm_map(
                X_feat,
                y,
                self.task_spec,
                l2=self.l2,
                feature_mean=f_mean,
                feature_scale=f_scale,
            )
        mu_w, mu_b, prec_w, prec_b = prior
        return fit_glm_map(
            X_feat,
            y,
            self.task_spec,
            l2=self.l2,
            prior_mean_w=mu_w,
            prior_mean_b=mu_b,
            prior_precision_w=prec_w,
            prior_precision_b=prec_b,
            feature_mean=f_mean,
            feature_scale=f_scale,
        )

    def spawn_regime(
        self,
        X_raw: np.ndarray,
        X_feat: np.ndarray,
        y: np.ndarray,
        step: int,
        immediate_mature: bool = False,
    ) -> RegimeEntry:
        """Spawn a new regime specialist initialized via frame-consistent invariant MAP prior."""
        X_r = np.asarray(X_raw[-self.slice_cap :], dtype=np.float64).copy()
        X_f = np.asarray(X_feat[-self.slice_cap :], dtype=np.float64)
        y_r = np.asarray(y[-self.slice_cap :]).copy()

        first_ever = len(self.entries) == 0
        model = self._fit_with_optional_prior(X_f, y_r, use_prior=not first_ever)
        is_mature = first_ever or immediate_mature or (self.incubation_batches <= 0)
        rid = self._next_id
        self._next_id += 1

        scores, _ = model.predict(X_f)
        init_loss = float(np.mean(per_sample_loss(scores, y_r, self.task_spec)))

        entry = RegimeEntry(
            regime_id=rid,
            X_raw=X_r,
            y_raw=y_r,
            model=model,
            created_step=step,
            last_active_step=step,
            is_mature=is_mature,
            incubation_remaining=0 if is_mature else self.incubation_batches,
            last_eval_loss=init_loss,
            ema_eval_loss=init_loss,
        )
        self.entries[rid] = entry
        self.total_spawns += 1
        if first_ever:
            self.active_regime_id = rid
        self._enforce_capacity()
        return entry

    def append_to_active(
        self,
        X_raw: np.ndarray,
        X_feat_fn: Callable[[np.ndarray], np.ndarray],
        y: np.ndarray,
        step: int,
    ) -> None:
        """Update the active regime's bounded slice and statelessly refit its head."""
        active = self.get_active_entry()
        if active is None:
            return
        X_new = np.vstack([active.X_raw, X_raw])[-self.slice_cap :]
        y_new = np.concatenate([active.y_raw, y], axis=0)[-self.slice_cap :]
        active.X_raw = X_new
        active.y_raw = y_new
        active.model = fit_glm_map(X_feat_fn(X_new), y_new, self.task_spec, l2=self.l2)
        active.last_active_step = step
        active.dispatch_count += 1

    def step_incubation(
        self,
        X_raw: np.ndarray,
        X_feat: np.ndarray,
        y: np.ndarray,
        step: int,
        X_feat_fn: Callable[[np.ndarray], np.ndarray],
    ) -> list[int]:
        """0%-traffic shadow incubation: score & calibrate incubating specialists before admission."""
        promoted: list[int] = []
        active = self.get_active_entry()
        active_loss = float("inf")
        if active is not None:
            a_scores, _ = active.model.predict(X_feat)
            active_loss = float(np.mean(per_sample_loss(a_scores, y, self.task_spec)))

        to_cull: list[int] = []
        for entry in list(self.incubating_entries):
            scores, _ = entry.model.predict(X_feat)
            loss = float(np.mean(per_sample_loss(scores, y, self.task_spec)))
            entry.incubation_losses.append(loss)
            entry.last_eval_loss = loss
            entry.ema_eval_loss = loss
            entry.X_raw = np.vstack([entry.X_raw, X_raw])[-self.slice_cap :]
            entry.y_raw = np.concatenate([entry.y_raw, y], axis=0)[-self.slice_cap :]
            entry.model = self._fit_with_optional_prior(
                X_feat_fn(entry.X_raw), entry.y_raw, use_prior=True
            )
            entry.incubation_remaining -= 1

            if entry.incubation_remaining <= 0:
                mean_inc_loss = float(np.mean(entry.incubation_losses))
                if np.isfinite(mean_inc_loss) and mean_inc_loss <= active_loss * 1.15 + 0.05:
                    entry.is_mature = True
                    entry.last_active_step = step
                    entry.ema_eval_loss = mean_inc_loss
                    promoted.append(entry.regime_id)
                else:
                    to_cull.append(entry.regime_id)

        for rid in to_cull:
            self.entries.pop(rid, None)
            self.total_culls += 1

        # Immediately hand active pointer to newly graduated specialist if it beat incumbent
        if promoted:
            best_prom = min(promoted, key=lambda r: self.entries[r].last_eval_loss)
            if self.entries[best_prom].last_eval_loss < active_loss:
                if self.active_regime_id != best_prom:
                    self.total_switches += 1
                self.active_regime_id = best_prom
        return promoted

    def select_active_regime(
        self,
        X_feat: np.ndarray,
        y: np.ndarray,
        step: int,
    ) -> tuple[int | None, float]:
        """Match incoming labeled batch against all mature specialists using bounded-lag
        EMA filtering + THIEF state-dependent pointer hysteresis.
        """
        mature = self.mature_entries
        if not mature:
            return None, float("inf")

        raw_losses: dict[int, float] = {}
        ema_losses: dict[int, float] = {}
        for entry in mature:
            scores, _ = entry.model.predict(X_feat)
            loss = float(np.mean(per_sample_loss(scores, y, self.task_spec)))
            entry.last_eval_loss = loss
            if entry.ema_eval_loss is None:
                entry.ema_eval_loss = loss
            else:
                # Cap stale history penalty so a returning dormant regime snaps back immediately!
                prev_capped = min(entry.ema_eval_loss, loss + 0.25)
                entry.ema_eval_loss = 0.75 * loss + 0.25 * prev_capped
            raw_losses[entry.regime_id] = loss
            ema_losses[entry.regime_id] = entry.ema_eval_loss

        best_id = min(ema_losses, key=lambda rid: ema_losses[rid])
        best_ema = ema_losses[best_id]

        if self.active_regime_id is None or self.active_regime_id not in ema_losses:
            self.active_regime_id = best_id
            self.entries[best_id].last_active_step = step
            return best_id, raw_losses[best_id]

        curr_id = self.active_regime_id
        curr_ema = ema_losses[curr_id]
        if best_id != curr_id:
            barrier = (
                max(self.hysteresis_eps, self.hysteresis_eps * abs(curr_ema))
                if self.use_hysteresis
                else 0.0
            )
            if best_ema < curr_ema - barrier:
                self.active_regime_id = best_id
                self.total_switches += 1

        chosen_id = self.active_regime_id
        self.entries[chosen_id].last_active_step = step
        return chosen_id, raw_losses[chosen_id]

    def cull_dormant(self, step: int) -> list[int]:
        """Prune specialists inactive for > dormancy_batches (always keeping >= 1)."""
        if len(self.mature_entries) <= 1:
            return []
        culled: list[int] = []
        for entry in list(self.mature_entries):
            if len(self.mature_entries) <= 1:
                break
            if entry.regime_id == self.active_regime_id:
                continue
            if (step - entry.last_active_step) > self.dormancy_batches:
                self.entries.pop(entry.regime_id, None)
                culled.append(entry.regime_id)
                self.total_culls += 1
        return culled

    def _enforce_capacity(self) -> None:
        while len(self.entries) > self.max_regimes:
            candidates = [
                e for e in self.entries.values() if e.regime_id != self.active_regime_id
            ]
            if not candidates:
                break
            stalest = min(candidates, key=lambda e: (e.last_active_step, -e.last_eval_loss))
            self.entries.pop(stalest.regime_id, None)
            self.total_culls += 1

    def recompile_all(self, feature_fn: Callable[[np.ndarray], np.ndarray]) -> None:
        """Deterministically recompile every stored specialist when feature dimensionality changes."""
        for entry in self.entries.values():
            X_new_feat = feature_fn(entry.X_raw)
            entry.model = fit_glm_map(X_new_feat, entry.y_raw, self.task_spec, l2=self.l2)
