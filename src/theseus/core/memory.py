"""Bounded history stores, non-deadlocking delayed-feedback queue, and dynamic RegimeBank."""

from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from theseus.core.math import (
    ContextualArmModel,
    LinearGLMModel,
    fit_contextual_arm_model,
    fit_glm_map,
    per_sample_loss,
)
from theseus.core.types import (
    FloatArray,
    IntArray,
    TaskSpec,
    ensure_finite_array,
    ensure_positive_scalar,
    validate_1d_float,
    validate_2d_float,
    validate_actions,
)


class NonDeadlockingDelayQueue[T]:
    """Min-heap maturation queue keyed strictly by `t_decision` ascending."""

    total_pushed: int
    total_popped: int
    last_popped_t: int | None
    out_of_order_arrivals: int

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, T, FloatArray]] = []
        self._seq = 0
        self._max_pushed_t: int | None = None
        self.total_pushed = 0
        self.total_popped = 0
        self.last_popped_t = None
        self.out_of_order_arrivals = 0

    def __len__(self) -> int:
        return len(self._heap)

    def push(self, t_decision: int, item: T, feedback: FloatArray) -> None:
        fb = ensure_finite_array(feedback, name="feedback", dtype=np.float64).copy()
        t_int = int(t_decision)
        if self._max_pushed_t is not None and t_int < self._max_pushed_t:
            self.out_of_order_arrivals += 1
        elif self._max_pushed_t is None or t_int > self._max_pushed_t:
            self._max_pushed_t = t_int
        heapq.heappush(self._heap, (t_int, self._seq, item, fb))
        self._seq += 1
        self.total_pushed += 1

    def pop_ready(self, max_t: int | None = None) -> list[tuple[int, T, FloatArray]]:
        out: list[tuple[int, T, FloatArray]] = []
        while self._heap:
            t_d = self._heap[0][0]
            if max_t is not None and t_d > max_t:
                break
            t_d, _, item, fb = heapq.heappop(self._heap)
            self.total_popped += 1
            self.last_popped_t = t_d
            out.append((t_d, item, fb))
        return out

    def flush(self) -> list[tuple[int, T, FloatArray]]:
        return self.pop_ready(max_t=None)


class HistoricalStore:
    """Bounded contiguous data store partitioning history into immutable coarse eras."""

    min_era_size: int
    max_rows: int

    def __init__(self, min_era_size: int = 200, max_rows: int = 12000) -> None:
        if min_era_size < 1:
            raise ValueError(f"min_era_size must be >= 1, got {min_era_size}")
        if max_rows < 1:
            raise ValueError(f"max_rows must be >= 1, got {max_rows}")
        self.min_era_size = int(min_era_size)
        self.max_rows = int(max_rows)
        self._X_chunks: list[FloatArray] = []
        self._y_chunks: list[np.ndarray] = []
        self._ts_chunks: list[FloatArray] = []
        self._total_rows = 0
        self._total_seen = 0
        self._base_seen = 0
        self._last_finalized_seen = 0
        self._next_era_id = 0
        self._eras: list[tuple[int, int, int]] = []

    @property
    def total_rows(self) -> int:
        return self._total_rows

    @property
    def total_seen(self) -> int:
        return self._total_seen

    @property
    def num_finalized_eras(self) -> int:
        return len(self._eras)

    def _compact(self) -> tuple[FloatArray, np.ndarray, FloatArray]:
        if not self._X_chunks:
            return (
                np.empty((0, 1), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        if len(self._X_chunks) > 1:
            self._X_chunks = [np.vstack(self._X_chunks)]
            self._y_chunks = [np.concatenate(self._y_chunks)]
            self._ts_chunks = [np.concatenate(self._ts_chunks)]
        return self._X_chunks[0], self._y_chunks[0], self._ts_chunks[0]

    def append(self, X: FloatArray, y: np.ndarray, timestamps: FloatArray) -> None:
        X_arr = validate_2d_float(X, name="X", allow_1d=False)
        n = X_arr.shape[0]
        y_arr = ensure_finite_array(y, name="y", dtype=None)
        if y_arr.ndim != 1 or y_arr.shape[0] != n:
            raise ValueError(f"y must be 1D of length {n}")
        ts_arr = validate_1d_float(timestamps, expected_len=n, name="timestamps")
        if n == 0:
            return
        self._X_chunks.append(X_arr.copy())
        self._y_chunks.append(y_arr.copy())
        self._ts_chunks.append(ts_arr.copy())
        self._total_rows += n
        self._total_seen += n

        if self._total_rows > self.max_rows:
            X_all, y_all, ts_all = self._compact()
            drop = self._total_rows - self.max_rows
            self._X_chunks = [X_all[drop:]]
            self._y_chunks = [y_all[drop:]]
            self._ts_chunks = [ts_all[drop:]]
            self._total_rows = self.max_rows
            self._base_seen += drop
            self._eras = [
                (eid, max(s, self._base_seen), e)
                for (eid, s, e) in self._eras
                if e > self._base_seen
            ]

    def get_all(self) -> tuple[FloatArray, np.ndarray, FloatArray]:
        X_all, y_all, ts_all = self._compact()
        return X_all.copy(), y_all.copy(), ts_all.copy()

    def get_recent(self, n_rows: int) -> tuple[FloatArray, np.ndarray]:
        if n_rows <= 0 or self._total_rows == 0:
            d = self._X_chunks[0].shape[1] if self._X_chunks else 1
            return np.empty((0, d), dtype=np.float64), np.empty(0, dtype=np.float64)
        X_all, y_all, _ = self._compact()
        k = min(int(n_rows), self._total_rows)
        return X_all[-k:].copy(), y_all[-k:].copy()

    def maybe_finalize_era(self) -> bool:
        if self._total_seen - self._last_finalized_seen >= self.min_era_size:
            start_s = max(self._last_finalized_seen, self._base_seen)
            if self._total_seen > start_s:
                self._eras.append((self._next_era_id, start_s, self._total_seen))
                self._next_era_id += 1
                self._last_finalized_seen = self._total_seen
                return True
        return False

    def get_finalized_eras(
        self,
        tail_guard: int = 100,
        include_unfinalized_tail: bool = False,
    ) -> tuple[list[tuple[int, FloatArray, np.ndarray]], bool]:
        if self._total_rows == 0:
            return [], False
        X_all, y_all, _ = self._compact()
        result: list[tuple[int, FloatArray, np.ndarray]] = []
        has_fin = len(self._eras) > 0
        for eid, s_seen, e_seen in self._eras:
            lo = max(0, s_seen - self._base_seen)
            hi = min(self._total_rows, e_seen - self._base_seen)
            if hi > lo:
                result.append((eid, X_all[lo:hi].copy(), y_all[lo:hi].copy()))
        if include_unfinalized_tail:
            tail_s = max(self._last_finalized_seen, self._base_seen)
            lo = max(0, tail_s - self._base_seen)
            if lo < self._total_rows:
                result.append((self._next_era_id, X_all[lo:].copy(), y_all[lo:].copy()))
        elif has_fin and tail_guard > 0 and self._last_finalized_seen == self._total_seen:
            # Trim tail_guard from the end only when unfinalized tail is empty and requested guard < total
            guard_end = self._total_rows - int(tail_guard)
            if 0 < guard_end < self._total_rows:
                trimmed: list[tuple[int, FloatArray, np.ndarray]] = []
                rem = guard_end
                for eid, Xe, ye in result:
                    if rem <= 0:
                        break
                    take = min(rem, Xe.shape[0])
                    if take > 0:
                        trimmed.append((eid, Xe[:take], ye[:take]))
                        rem -= take
                if trimmed:
                    result = trimmed
        return result, has_fin


@dataclass
class RegimeEntry:
    """Single supervised regime specialist stored in `RegimeBank`."""

    regime_id: int
    X_raw: FloatArray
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
    """Dynamic pool of supervised regime specialists with shadow incubation and hysteresis."""

    task_spec: TaskSpec
    max_regimes: int
    slice_cap: int
    entries: dict[int, RegimeEntry]
    active_regime_id: int | None
    total_spawns: int
    total_switches: int
    total_culls: int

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
        self.max_regimes = max(1, int(max_regimes))
        self.slice_cap = max(1, int(slice_cap))
        self._l2 = ensure_positive_scalar(l2, name="l2")
        self._fisher_prior_strength = max(0.0, float(fisher_prior_strength))
        self._fisher_damping = max(0.0, float(fisher_damping))
        self._fisher_temp = ensure_positive_scalar(fisher_temp, name="fisher_temp")
        self._hysteresis_eps = max(0.0, float(hysteresis_eps))
        self._incubation_batches = max(0, int(incubation_batches))
        self._dormancy_batches = max(1, int(dormancy_batches))
        self._use_fisher_prior = bool(use_fisher_prior)
        self._use_hysteresis = bool(use_hysteresis)
        self.entries = {}
        self.active_regime_id = None
        self.total_spawns = 0
        self.total_switches = 0
        self.total_culls = 0
        self._next_id = 0

    @property
    def mature_entries(self) -> list[RegimeEntry]:
        return [e for e in self.entries.values() if e.is_mature]

    @property
    def incubating_entries(self) -> list[RegimeEntry]:
        return [e for e in self.entries.values() if not e.is_mature]

    def get_active_entry(self) -> RegimeEntry | None:
        if self.active_regime_id is None:
            return None
        return self.entries.get(self.active_regime_id)

    def compute_invariant_map_prior(
        self,
        target_mean: FloatArray,
        target_scale: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray] | None:
        mature = self.mature_entries
        if not mature:
            return None
        d = mature[0].model.weights.shape[0]
        k_out = self.task_spec.num_outputs
        losses = np.array([max(e.ema_eval_loss or e.last_eval_loss, 0.0) for e in mature], dtype=np.float64)
        scaled = -losses / self._fisher_temp
        scaled -= np.max(scaled)
        weights = np.exp(scaled)
        weights /= np.sum(weights)

        mu_w = np.zeros((d, k_out), dtype=np.float64)
        mu_b = np.zeros(k_out, dtype=np.float64)
        prec_w = np.full((d, k_out), self._l2, dtype=np.float64)
        prec_b = np.full(k_out, max(self._l2 * 0.1, 1e-4), dtype=np.float64)

        for w_e, ent in zip(weights, mature, strict=True):
            w_t, b_t, h_t = ent.model.transform_to_frame(target_mean, target_scale)
            mu_w += w_e * w_t
            mu_b += w_e * b_t
            prec_w += self._fisher_prior_strength * self._fisher_damping * w_e * np.maximum(h_t, 0.0)
            prec_b += self._fisher_prior_strength * self._fisher_damping * w_e * np.maximum(
                ent.model.diag_hessian_b, 0.0
            )
        return mu_w, mu_b, np.maximum(prec_w, 1e-4), np.maximum(prec_b, 1e-4)

    def _evict_one_if_full(self) -> None:
        if len(self.entries) < self.max_regimes:
            return
        candidates = [
            e for e in self.entries.values() if e.regime_id != self.active_regime_id
        ]
        if not candidates:
            candidates = list(self.entries.values())
        victim = min(candidates, key=lambda e: (e.is_mature, e.last_active_step))
        del self.entries[victim.regime_id]
        if self.active_regime_id == victim.regime_id:
            self.active_regime_id = None
        self.total_culls += 1

    def spawn_regime(
        self,
        X_raw: FloatArray,
        X_feat: FloatArray,
        y: np.ndarray,
        step: int,
        immediate_mature: bool = False,
    ) -> RegimeEntry:
        self._evict_one_if_full()
        Xr = validate_2d_float(X_raw, name="X_raw")[-self.slice_cap :].copy()
        Xf = validate_2d_float(X_feat, name="X_feat")[-self.slice_cap :].copy()
        yr = np.asarray(y)[-self.slice_cap :].copy()
        model = fit_glm_map(Xf, yr, self.task_spec, l2=self._l2)
        rid = self._next_id
        self._next_id += 1
        mature = bool(immediate_mature or self._incubation_batches <= 0)
        rem = 0 if mature else self._incubation_batches
        entry = RegimeEntry(
            regime_id=rid,
            X_raw=Xr,
            y_raw=yr,
            model=model,
            created_step=int(step),
            last_active_step=int(step),
            is_mature=mature,
            incubation_remaining=rem,
        )
        self.entries[rid] = entry
        self.total_spawns += 1
        if mature and self.active_regime_id is None:
            self.active_regime_id = rid
        return entry

    def append_to_active(
        self,
        X_raw: FloatArray,
        X_feat_fn: Callable[[FloatArray], FloatArray],
        y: np.ndarray,
        step: int,
    ) -> None:
        active = self.get_active_entry()
        if active is None:
            return
        Xr = validate_2d_float(X_raw, name="X_raw")
        yr = np.asarray(y)
        if Xr.shape[0] == 0:
            return
        active.X_raw = np.vstack([active.X_raw, Xr])[-self.slice_cap :]
        active.y_raw = np.concatenate([active.y_raw, yr])[-self.slice_cap :]
        active.model = fit_glm_map(
            X_feat_fn(active.X_raw), active.y_raw, self.task_spec, l2=self._l2
        )
        active.last_active_step = int(step)

    def step_incubation(
        self,
        X_raw: FloatArray,
        X_feat: FloatArray,
        y: np.ndarray,
        step: int,
        X_feat_fn: Callable[[FloatArray], FloatArray],
    ) -> list[int]:
        Xr = validate_2d_float(X_raw, name="X_raw")
        Xf = validate_2d_float(X_feat, name="X_feat")
        yr = np.asarray(y)
        promoted: list[int] = []
        for ent in self.incubating_entries:
            sc, _ = ent.model.predict(Xf, temper=True)
            loss_val = float(np.mean(per_sample_loss(sc, yr, self.task_spec))) if Xf.shape[0] > 0 else 1.0
            ent.incubation_losses.append(loss_val)
            if Xr.shape[0] > 0:
                ent.X_raw = np.vstack([ent.X_raw, Xr])[-self.slice_cap :]
                ent.y_raw = np.concatenate([ent.y_raw, yr])[-self.slice_cap :]
                ent.model = fit_glm_map(
                    X_feat_fn(ent.X_raw), ent.y_raw, self.task_spec, l2=self._l2
                )
            ent.incubation_remaining -= 1
            if ent.incubation_remaining <= 0:
                ent.is_mature = True
                ent.last_eval_loss = float(np.mean(ent.incubation_losses))
                ent.ema_eval_loss = ent.last_eval_loss
                ent.last_active_step = int(step)
                promoted.append(ent.regime_id)
        return promoted

    def select_active_regime(
        self,
        X_feat: FloatArray,
        y: np.ndarray,
        step: int,
    ) -> tuple[int | None, float]:
        mature = self.mature_entries
        if not mature:
            return None, 1.0
        Xf = validate_2d_float(X_feat, name="X_feat")
        yr = np.asarray(y)
        for ent in mature:
            if Xf.shape[0] > 0:
                sc, _ = ent.model.predict(Xf, temper=True)
                loss_val = float(np.mean(per_sample_loss(sc, yr, self.task_spec)))
            else:
                loss_val = ent.last_eval_loss
            ent.last_eval_loss = loss_val
            if ent.ema_eval_loss is None:
                ent.ema_eval_loss = loss_val
            else:
                ent.ema_eval_loss = 0.75 * loss_val + 0.25 * min(ent.ema_eval_loss, loss_val + 0.25)

        best = min(mature, key=lambda e: e.ema_eval_loss if e.ema_eval_loss is not None else e.last_eval_loss)
        chosen = best
        cur = self.get_active_entry()
        if (
            self._use_hysteresis
            and cur is not None
            and cur.is_mature
            and cur.ema_eval_loss is not None
            and best.ema_eval_loss is not None
            and (cur.ema_eval_loss - best.ema_eval_loss) < self._hysteresis_eps
        ):
            chosen = cur
        if self.active_regime_id != chosen.regime_id:
            if self.active_regime_id is not None:
                self.total_switches += 1
            self.active_regime_id = chosen.regime_id
        chosen.last_active_step = int(step)
        chosen.dispatch_count += 1
        return chosen.regime_id, float(chosen.last_eval_loss)

    def cull_dormant(self, step: int) -> list[int]:
        culled: list[int] = []
        mature = sorted(self.mature_entries, key=lambda e: e.last_active_step)
        for ent in mature:
            if len(self.mature_entries) <= 1:
                break
            if ent.regime_id == self.active_regime_id:
                continue
            if (int(step) - ent.last_active_step) > self._dormancy_batches:
                del self.entries[ent.regime_id]
                culled.append(ent.regime_id)
                self.total_culls += 1
        return culled

    def recompile_all(self, feature_fn: Callable[[FloatArray], FloatArray]) -> None:
        for ent in self.entries.values():
            Xf = feature_fn(ent.X_raw)
            ent.model = fit_glm_map(Xf, ent.y_raw, self.task_spec, l2=self._l2)


class BanditHistoricalStore:
    """Bounded store of `(X, actions, rewards, propensities)` partitioned into coarse eras."""

    min_era_size: int
    max_rows: int

    def __init__(self, min_era_size: int = 200, max_rows: int = 12000) -> None:
        if min_era_size < 1:
            raise ValueError(f"min_era_size must be >= 1, got {min_era_size}")
        if max_rows < 1:
            raise ValueError(f"max_rows must be >= 1, got {max_rows}")
        self.min_era_size = int(min_era_size)
        self.max_rows = int(max_rows)
        self._X_chunks: list[FloatArray] = []
        self._a_chunks: list[IntArray] = []
        self._r_chunks: list[FloatArray] = []
        self._p_chunks: list[FloatArray] = []
        self._total_rows = 0
        self._total_seen = 0
        self._base_seen = 0
        self._last_finalized_seen = 0

    @property
    def total_rows(self) -> int:
        return self._total_rows

    @property
    def total_seen(self) -> int:
        return self._total_seen

    def _compact(self) -> tuple[FloatArray, IntArray, FloatArray, FloatArray]:
        if not self._X_chunks:
            return (
                np.empty((0, 1), dtype=np.float64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        if len(self._X_chunks) > 1:
            self._X_chunks = [np.vstack(self._X_chunks)]
            self._a_chunks = [np.concatenate(self._a_chunks)]
            self._r_chunks = [np.concatenate(self._r_chunks)]
            self._p_chunks = [np.concatenate(self._p_chunks)]
        return self._X_chunks[0], self._a_chunks[0], self._r_chunks[0], self._p_chunks[0]

    def append(
        self,
        X: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> None:
        X_arr = validate_2d_float(X, name="X", allow_1d=False)
        n = X_arr.shape[0]
        a_arr = np.asarray(actions, dtype=np.int64)
        if a_arr.ndim != 1 or a_arr.shape[0] != n:
            raise ValueError(f"actions must be 1D of length {n}")
        r_arr = validate_1d_float(rewards, expected_len=n, name="rewards")
        p_arr = validate_1d_float(propensities, expected_len=n, name="propensities")
        if n > 0 and np.any((p_arr <= 0.0) | (p_arr > 1.0 + 1e-9)):
            raise ValueError("propensities must satisfy 0 < p <= 1")
        if n == 0:
            return
        self._X_chunks.append(X_arr.copy())
        self._a_chunks.append(a_arr.copy())
        self._r_chunks.append(r_arr.copy())
        self._p_chunks.append(p_arr.copy())
        self._total_rows += n
        self._total_seen += n

        if self._total_rows > self.max_rows:
            Xa, aa, ra, pa = self._compact()
            drop = self._total_rows - self.max_rows
            self._X_chunks = [Xa[drop:]]
            self._a_chunks = [aa[drop:]]
            self._r_chunks = [ra[drop:]]
            self._p_chunks = [pa[drop:]]
            self._total_rows = self.max_rows
            self._base_seen += drop

    def get_recent(
        self, n_rows: int
    ) -> tuple[FloatArray, IntArray, FloatArray, FloatArray]:
        if n_rows <= 0 or self._total_rows == 0:
            d = self._X_chunks[0].shape[1] if self._X_chunks else 1
            return (
                np.empty((0, d), dtype=np.float64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        Xa, aa, ra, pa = self._compact()
        k = min(int(n_rows), self._total_rows)
        return Xa[-k:].copy(), aa[-k:].copy(), ra[-k:].copy(), pa[-k:].copy()

    def maybe_finalize_era(self) -> bool:
        if self._total_seen - self._last_finalized_seen >= self.min_era_size:
            self._last_finalized_seen = self._total_seen
            return True
        return False

    def get_anchor_data(
        self,
        tail_guard: int = 80,
        include_unfinalized_tail: bool = False,
        max_rows: int = 4000,
    ) -> tuple[FloatArray, IntArray, FloatArray]:
        if self._total_rows == 0:
            return (
                np.empty((0, 1), dtype=np.float64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
            )
        Xa, aa, ra, _ = self._compact()
        if include_unfinalized_tail:
            end_idx = self._total_rows
        else:
            fin_local = max(0, self._last_finalized_seen - self._base_seen)
            guard_local = max(0, self._total_rows - max(0, int(tail_guard)))
            end_idx = min(fin_local, guard_local) if self._last_finalized_seen > 0 else 0
        if end_idx <= 0:
            return (
                np.empty((0, Xa.shape[1]), dtype=np.float64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float64),
            )
        start_idx = max(0, end_idx - max(1, int(max_rows)))
        return Xa[start_idx:end_idx].copy(), aa[start_idx:end_idx].copy(), ra[start_idx:end_idx].copy()


@dataclass
class BanditRegimeEntry:
    """Single contextual bandit regime specialist stored in `BanditRegimeBank`."""

    regime_id: int
    X_raw: FloatArray
    a_raw: IntArray
    r_raw: FloatArray
    model: ContextualArmModel
    created_step: int
    last_active_step: int
    is_mature: bool = True
    incubation_remaining: int = 0
    incubation_losses: list[float] = field(default_factory=list)
    last_eval_loss: float = 0.25
    ema_eval_loss: float | None = None


class BanditRegimeBank:
    """Dynamic pool of contextual bandit regime specialists."""

    num_arms: int
    max_regimes: int
    slice_cap: int
    l2: float
    entries: dict[int, BanditRegimeEntry]
    active_regime_id: int | None
    total_spawns: int
    total_switches: int
    total_culls: int

    def __init__(
        self,
        num_arms: int,
        max_regimes: int = 12,
        slice_cap: int = 800,
        l2: float = 1.0,
        hysteresis_eps: float = 0.015,
        incubation_batches: int = 1,
        dormancy_batches: int = 80,
        use_hysteresis: bool = True,
    ) -> None:
        if num_arms < 1:
            raise ValueError(f"num_arms must be >= 1, got {num_arms}")
        self.num_arms = int(num_arms)
        self.max_regimes = max(1, int(max_regimes))
        self.slice_cap = max(1, int(slice_cap))
        self.l2 = ensure_positive_scalar(l2, name="l2")
        self._hysteresis_eps = max(0.0, float(hysteresis_eps))
        self._incubation_batches = max(0, int(incubation_batches))
        self._dormancy_batches = max(1, int(dormancy_batches))
        self._use_hysteresis = bool(use_hysteresis)
        self.entries = {}
        self.active_regime_id = None
        self.total_spawns = 0
        self.total_switches = 0
        self.total_culls = 0
        self._next_id = 0

    @property
    def mature_entries(self) -> list[BanditRegimeEntry]:
        return [e for e in self.entries.values() if e.is_mature]

    @property
    def incubating_entries(self) -> list[BanditRegimeEntry]:
        return [e for e in self.entries.values() if not e.is_mature]

    def get_active_entry(self) -> BanditRegimeEntry | None:
        if self.active_regime_id is None:
            return None
        return self.entries.get(self.active_regime_id)

    def _evict_one_if_full(self) -> None:
        if len(self.entries) < self.max_regimes:
            return
        candidates = [
            e for e in self.entries.values() if e.regime_id != self.active_regime_id
        ]
        if not candidates:
            candidates = list(self.entries.values())
        victim = min(candidates, key=lambda e: (e.is_mature, e.last_active_step))
        del self.entries[victim.regime_id]
        if self.active_regime_id == victim.regime_id:
            self.active_regime_id = None
        self.total_culls += 1

    def _bandit_mse(self, model: ContextualArmModel, X: FloatArray, a: IntArray, r: FloatArray) -> float:
        if X.shape[0] == 0:
            return 0.25
        pred, _ = model.predict(X)
        chosen = pred[np.arange(X.shape[0]), a]
        return float(np.mean((chosen - r) ** 2))

    def spawn_regime(
        self,
        X: FloatArray,
        a: IntArray,
        r: FloatArray,
        step: int,
        immediate_mature: bool = False,
    ) -> BanditRegimeEntry:
        self._evict_one_if_full()
        Xr = validate_2d_float(X, name="X")[-self.slice_cap :].copy()
        ar = validate_actions(a[-self.slice_cap :], Xr.shape[0], self.num_arms, name="a").copy()
        rr = validate_1d_float(r[-self.slice_cap :], expected_len=Xr.shape[0], name="r").copy()
        model = fit_contextual_arm_model(Xr, ar, rr, num_arms=self.num_arms, l2=self.l2)
        rid = self._next_id
        self._next_id += 1
        mature = bool(immediate_mature or self._incubation_batches <= 0)
        rem = 0 if mature else self._incubation_batches
        entry = BanditRegimeEntry(
            regime_id=rid,
            X_raw=Xr,
            a_raw=ar,
            r_raw=rr,
            model=model,
            created_step=int(step),
            last_active_step=int(step),
            is_mature=mature,
            incubation_remaining=rem,
        )
        self.entries[rid] = entry
        self.total_spawns += 1
        if mature and self.active_regime_id is None:
            self.active_regime_id = rid
        return entry

    def append_to_active(
        self, X: FloatArray, a: IntArray, r: FloatArray, step: int
    ) -> None:
        active = self.get_active_entry()
        if active is None:
            return
        Xr = validate_2d_float(X, name="X")
        ar = validate_actions(a, Xr.shape[0], self.num_arms, name="a")
        rr = validate_1d_float(r, expected_len=Xr.shape[0], name="r")
        if Xr.shape[0] == 0:
            return
        active.X_raw = np.vstack([active.X_raw, Xr])[-self.slice_cap :]
        active.a_raw = np.concatenate([active.a_raw, ar])[-self.slice_cap :]
        active.r_raw = np.concatenate([active.r_raw, rr])[-self.slice_cap :]
        active.model = fit_contextual_arm_model(
            active.X_raw, active.a_raw, active.r_raw, num_arms=self.num_arms, l2=self.l2
        )
        active.last_active_step = int(step)

    def step_incubation(
        self, X: FloatArray, a: IntArray, r: FloatArray, step: int
    ) -> list[int]:
        Xr = validate_2d_float(X, name="X")
        ar = validate_actions(a, Xr.shape[0], self.num_arms, name="a")
        rr = validate_1d_float(r, expected_len=Xr.shape[0], name="r")
        promoted: list[int] = []
        for ent in self.incubating_entries:
            loss_val = self._bandit_mse(ent.model, Xr, ar, rr)
            ent.incubation_losses.append(loss_val)
            if Xr.shape[0] > 0:
                ent.X_raw = np.vstack([ent.X_raw, Xr])[-self.slice_cap :]
                ent.a_raw = np.concatenate([ent.a_raw, ar])[-self.slice_cap :]
                ent.r_raw = np.concatenate([ent.r_raw, rr])[-self.slice_cap :]
                ent.model = fit_contextual_arm_model(
                    ent.X_raw, ent.a_raw, ent.r_raw, num_arms=self.num_arms, l2=self.l2
                )
            ent.incubation_remaining -= 1
            if ent.incubation_remaining <= 0:
                ent.is_mature = True
                ent.last_eval_loss = float(np.mean(ent.incubation_losses))
                ent.ema_eval_loss = ent.last_eval_loss
                ent.last_active_step = int(step)
                promoted.append(ent.regime_id)
        return promoted

    def select_active_regime(
        self, X: FloatArray, a: IntArray, r: FloatArray, step: int
    ) -> tuple[int | None, float]:
        mature = self.mature_entries
        if not mature:
            return None, 0.25
        Xr = validate_2d_float(X, name="X")
        ar = validate_actions(a, Xr.shape[0], self.num_arms, name="a")
        rr = validate_1d_float(r, expected_len=Xr.shape[0], name="r")
        for ent in mature:
            loss_val = self._bandit_mse(ent.model, Xr, ar, rr)
            ent.last_eval_loss = loss_val
            if ent.ema_eval_loss is None:
                ent.ema_eval_loss = loss_val
            else:
                ent.ema_eval_loss = 0.75 * loss_val + 0.25 * min(ent.ema_eval_loss, loss_val + 0.03)

        best = min(mature, key=lambda e: e.ema_eval_loss if e.ema_eval_loss is not None else e.last_eval_loss)
        chosen = best
        cur = self.get_active_entry()
        if (
            self._use_hysteresis
            and cur is not None
            and cur.is_mature
            and cur.ema_eval_loss is not None
            and best.ema_eval_loss is not None
            and (cur.ema_eval_loss - best.ema_eval_loss) < self._hysteresis_eps
        ):
            chosen = cur
        if self.active_regime_id != chosen.regime_id:
            if self.active_regime_id is not None:
                self.total_switches += 1
            self.active_regime_id = chosen.regime_id
        chosen.last_active_step = int(step)
        return chosen.regime_id, float(chosen.last_eval_loss)

    def cull_dormant(self, step: int) -> list[int]:
        culled: list[int] = []
        mature = sorted(self.mature_entries, key=lambda e: e.last_active_step)
        for ent in mature:
            if len(self.mature_entries) <= 1:
                break
            if ent.regime_id == self.active_regime_id:
                continue
            if (int(step) - ent.last_active_step) > self._dormancy_batches:
                del self.entries[ent.regime_id]
                culled.append(ent.regime_id)
                self.total_culls += 1
        return culled
