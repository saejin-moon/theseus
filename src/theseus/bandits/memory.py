"""BanditHistoricalStore, BanditRegimeBank, and Partial-Feedback 2-Fold OOS
Bidirectional Transfer Conflict for non-stationary contextual bandits.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from theseus.bandits.models import ContextualArmModel, fit_contextual_arm_model
from theseus.drift.monitor import TransferConflictResult


class BanditHistoricalStore:
    """Bounded contiguous store of (X, actions, rewards, propensities, t_decision)
    partitioned into immutable finalized coarse eras (Anti-Recency Firewall).
    """

    def __init__(self, min_era_size: int = 200, max_rows: int = 12000) -> None:
        self.min_era_size = int(min_era_size)
        self.max_rows = int(max_rows)
        self._X: np.ndarray | None = None
        self._a: np.ndarray | None = None
        self._r: np.ndarray | None = None
        self._p: np.ndarray | None = None
        self._total_seen = 0
        self._offset = 0
        self._era_boundaries: list[tuple[int, int]] = []
        self._current_era_start = 0

    @property
    def total_rows(self) -> int:
        return 0 if self._X is None else int(self._X.shape[0])

    @property
    def total_seen(self) -> int:
        return self._total_seen

    def append(
        self,
        X: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        propensities: np.ndarray,
    ) -> None:
        X_arr = np.asarray(X, dtype=np.float64)
        a_arr = np.asarray(actions, dtype=np.int64).reshape(-1)
        r_arr = np.asarray(rewards, dtype=np.float64).reshape(-1)
        p_arr = np.asarray(propensities, dtype=np.float64).reshape(-1)
        if self._X is None:
            self._X = X_arr.copy()
            self._a = a_arr.copy()
            self._r = r_arr.copy()
            self._p = p_arr.copy()
        else:
            assert self._a is not None and self._r is not None and self._p is not None
            self._X = np.vstack([self._X, X_arr])
            self._a = np.concatenate([self._a, a_arr])
            self._r = np.concatenate([self._r, r_arr])
            self._p = np.concatenate([self._p, p_arr])
        self._total_seen += int(X_arr.shape[0])

        if self._X.shape[0] > self.max_rows:
            drop = self._X.shape[0] - self.max_rows
            self._X = self._X[drop:].copy()
            assert self._a is not None and self._r is not None and self._p is not None
            self._a = self._a[drop:].copy()
            self._r = self._r[drop:].copy()
            self._p = self._p[drop:].copy()
            self._offset += drop
            self._era_boundaries = [
                (max(s, self._offset), e)
                for (s, e) in self._era_boundaries
                if e - max(s, self._offset) >= max(20, self.min_era_size // 4)
            ]
            self._current_era_start = max(self._current_era_start, self._offset)

    def get_recent(self, n_rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._X is None or self._a is None or self._r is None or self._p is None:
            raise ValueError("BanditHistoricalStore is empty")
        k = min(max(int(n_rows), 1), self._X.shape[0])
        return self._X[-k:], self._a[-k:], self._r[-k:], self._p[-k:]

    def maybe_finalize_era(self) -> bool:
        if self._total_seen - self._current_era_start >= self.min_era_size:
            self._era_boundaries.append((self._current_era_start, self._total_seen))
            self._current_era_start = self._total_seen
            return True
        return False

    def get_anchor_data(
        self,
        tail_guard: int = 80,
        include_unfinalized_tail: bool = False,
        max_rows: int = 4000,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return firewalled coarse-era (X, actions, rewards) for Agent 1 (Invariant Anchor)."""
        if self._X is None or self._a is None or self._r is None:
            raise ValueError("BanditHistoricalStore is empty")
        n = self._X.shape[0]
        if include_unfinalized_tail:
            end = n
        elif self._era_boundaries:
            end = max(1, min(n, self._era_boundaries[-1][1] - self._offset))
        else:
            guarded = n - int(tail_guard)
            end = guarded if guarded >= self.min_era_size else n

        X_s, a_s, r_s = self._X[:end], self._a[:end], self._r[:end]
        if X_s.shape[0] > max_rows:
            idx = np.linspace(0, X_s.shape[0] - 1, max_rows, dtype=np.int64)
            return X_s[idx], a_s[idx], r_s[idx]
        return X_s, a_s, r_s


def bandit_bidirectional_transfer_conflict(
    old_X: np.ndarray,
    old_a: np.ndarray,
    old_r: np.ndarray,
    new_X: np.ndarray,
    new_a: np.ndarray,
    new_r: np.ndarray,
    old_model: ContextualArmModel,
    new_model: ContextualArmModel,
    num_arms: int,
    tau: float = 0.012,
    z_threshold: float = 1.645,
    l2: float = 1.2,
) -> TransferConflictResult:
    """Partial-feedback 2-fold OOS Bidirectional Transfer Conflict on observed arm MSE."""
    n_old = old_X.shape[0]
    n_new = new_X.shape[0]
    if n_old < 20 or n_new < 20:
        return TransferConflictResult(False, 0.0, 0.0, 0.0)

    # Direction 1 (OOS on old slice when n_old < 180)
    if n_old < 180:
        oa, ob = np.arange(0, n_old, 2), np.arange(1, n_old, 2)
        mo_a = fit_contextual_arm_model(old_X[oa], old_a[oa], old_r[oa], num_arms, l2=l2)
        mo_b = fit_contextual_arm_model(old_X[ob], old_a[ob], old_r[ob], num_arms, l2=l2)
        pred_old_oo = np.empty(n_old, dtype=np.float64)
        pred_old_oo[ob] = mo_a.predict(old_X[ob])[0][np.arange(len(ob)), old_a[ob]]
        pred_old_oo[oa] = mo_b.predict(old_X[oa])[0][np.arange(len(oa)), old_a[oa]]
    else:
        pred_old_oo = old_model.predict(old_X)[0][np.arange(n_old), old_a]
    loss_old_by_old = (old_r - pred_old_oo) ** 2
    pred_old_by_new = new_model.predict(old_X)[0][np.arange(n_old), old_a]
    loss_old_by_new = (old_r - pred_old_by_new) ** 2
    deg_vec = loss_old_by_new - loss_old_by_old

    # Direction 2 (strictly 2-fold OOS on new slice)
    na, nb = np.arange(0, n_new, 2), np.arange(1, n_new, 2)
    mn_a = fit_contextual_arm_model(new_X[na], new_a[na], new_r[na], num_arms, l2=l2)
    mn_b = fit_contextual_arm_model(new_X[nb], new_a[nb], new_r[nb], num_arms, l2=l2)
    pred_new_oos = np.empty(n_new, dtype=np.float64)
    pred_new_oos[nb] = mn_a.predict(new_X[nb])[0][np.arange(len(nb)), new_a[nb]]
    pred_new_oos[na] = mn_b.predict(new_X[na])[0][np.arange(len(na)), new_a[na]]
    loss_new_oos = (new_r - pred_new_oos) ** 2

    pred_new_by_old = old_model.predict(new_X)[0][np.arange(n_new), new_a]
    loss_new_by_old = (new_r - pred_new_by_old) ** 2
    imp_vec = loss_new_by_old - loss_new_oos

    mean_deg = float(np.mean(deg_vec))
    se_deg = float(np.std(deg_vec, ddof=1) / np.sqrt(n_old))
    mean_imp = float(np.mean(imp_vec))
    se_imp = float(np.std(imp_vec, ddof=1) / np.sqrt(n_new))

    old_sig = (mean_deg > tau) and (mean_deg - z_threshold * se_deg > 0.0)
    new_sig = (mean_imp > tau) and (mean_imp - z_threshold * se_imp > 0.0)
    return TransferConflictResult(
        triggered=bool(old_sig and new_sig),
        old_degradation=mean_deg,
        new_improvement=mean_imp,
        conflict_score=float(min(max(mean_deg, 0.0), max(mean_imp, 0.0))),
        new_oos_loss=float(np.mean(loss_new_oos)),
    )


@dataclass
class BanditRegimeEntry:
    regime_id: int
    X_raw: np.ndarray
    a_raw: np.ndarray
    r_raw: np.ndarray
    model: ContextualArmModel
    created_step: int
    last_active_step: int
    is_mature: bool = True
    incubation_remaining: int = 0
    incubation_losses: list[float] = field(default_factory=list)
    last_eval_loss: float = 0.25
    ema_eval_loss: float | None = None


class BanditRegimeBank:
    """Dynamic pool of contextual bandit regime specialists with 0%-traffic shadow
    incubation, bounded-lag EMA pointer hysteresis, and dormancy culling.
    """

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
        self.num_arms = int(num_arms)
        self.max_regimes = int(max_regimes)
        self.slice_cap = int(slice_cap)
        self.l2 = float(l2)
        self.hysteresis_eps = float(hysteresis_eps)
        self.incubation_batches = int(incubation_batches)
        self.dormancy_batches = int(dormancy_batches)
        self.use_hysteresis = bool(use_hysteresis)

        self.entries: dict[int, BanditRegimeEntry] = {}
        self._next_id = 0
        self.active_regime_id: int | None = None
        self.total_spawns = 0
        self.total_switches = 0
        self.total_culls = 0

    @property
    def mature_entries(self) -> list[BanditRegimeEntry]:
        return [e for e in self.entries.values() if e.is_mature]

    @property
    def incubating_entries(self) -> list[BanditRegimeEntry]:
        return [e for e in self.entries.values() if not e.is_mature]

    def get_active_entry(self) -> BanditRegimeEntry | None:
        if self.active_regime_id is not None:
            e = self.entries.get(self.active_regime_id)
            if e is not None and e.is_mature:
                return e
        mature = self.mature_entries
        if not mature:
            return None
        self.active_regime_id = mature[0].regime_id
        return mature[0]

    def _obs_mse(self, model: ContextualArmModel, X: np.ndarray, a: np.ndarray, r: np.ndarray) -> float:
        preds = model.predict(X)[0][np.arange(len(a)), a]
        return float(np.mean((r - preds) ** 2))

    def spawn_regime(
        self,
        X: np.ndarray,
        a: np.ndarray,
        r: np.ndarray,
        step: int,
        immediate_mature: bool = False,
    ) -> BanditRegimeEntry:
        Xr = np.asarray(X[-self.slice_cap :], dtype=np.float64).copy()
        ar = np.asarray(a[-self.slice_cap :], dtype=np.int64).copy()
        rr = np.asarray(r[-self.slice_cap :], dtype=np.float64).copy()
        model = fit_contextual_arm_model(Xr, ar, rr, self.num_arms, l2=self.l2)
        first_ever = len(self.entries) == 0
        is_mature = first_ever or immediate_mature or (self.incubation_batches <= 0)
        rid = self._next_id
        self._next_id += 1
        loss0 = self._obs_mse(model, Xr, ar, rr)
        entry = BanditRegimeEntry(
            regime_id=rid,
            X_raw=Xr,
            a_raw=ar,
            r_raw=rr,
            model=model,
            created_step=step,
            last_active_step=step,
            is_mature=is_mature,
            incubation_remaining=0 if is_mature else self.incubation_batches,
            last_eval_loss=loss0,
            ema_eval_loss=loss0,
        )
        self.entries[rid] = entry
        self.total_spawns += 1
        if first_ever:
            self.active_regime_id = rid
        self._enforce_capacity()
        return entry

    def append_to_active(self, X: np.ndarray, a: np.ndarray, r: np.ndarray, step: int) -> None:
        active = self.get_active_entry()
        if active is None:
            return
        active.X_raw = np.vstack([active.X_raw, X])[-self.slice_cap :]
        active.a_raw = np.concatenate([active.a_raw, a])[-self.slice_cap :]
        active.r_raw = np.concatenate([active.r_raw, r])[-self.slice_cap :]
        active.model = fit_contextual_arm_model(
            active.X_raw, active.a_raw, active.r_raw, self.num_arms, l2=self.l2
        )
        active.last_active_step = step

    def step_incubation(self, X: np.ndarray, a: np.ndarray, r: np.ndarray, step: int) -> list[int]:
        """0%-live-traffic counterfactual MSE shadow incubation."""
        promoted: list[int] = []
        active = self.get_active_entry()
        active_loss = self._obs_mse(active.model, X, a, r) if active is not None else float("inf")
        to_cull: list[int] = []

        for entry in list(self.incubating_entries):
            loss = self._obs_mse(entry.model, X, a, r)
            entry.incubation_losses.append(loss)
            entry.last_eval_loss = loss
            entry.ema_eval_loss = loss
            entry.X_raw = np.vstack([entry.X_raw, X])[-self.slice_cap :]
            entry.a_raw = np.concatenate([entry.a_raw, a])[-self.slice_cap :]
            entry.r_raw = np.concatenate([entry.r_raw, r])[-self.slice_cap :]
            entry.model = fit_contextual_arm_model(
                entry.X_raw, entry.a_raw, entry.r_raw, self.num_arms, l2=self.l2
            )
            entry.incubation_remaining -= 1
            if entry.incubation_remaining <= 0:
                mean_inc = float(np.mean(entry.incubation_losses))
                if np.isfinite(mean_inc) and mean_inc <= active_loss * 1.08 + 0.008:
                    entry.is_mature = True
                    entry.last_active_step = step
                    promoted.append(entry.regime_id)
                else:
                    to_cull.append(entry.regime_id)

        for rid in to_cull:
            self.entries.pop(rid, None)
            self.total_culls += 1

        if promoted:
            best_p = min(promoted, key=lambda r_id: self.entries[r_id].last_eval_loss)
            if self.entries[best_p].last_eval_loss < active_loss:
                if self.active_regime_id != best_p:
                    self.total_switches += 1
                self.active_regime_id = best_p
        return promoted

    def select_active_regime(
        self, X: np.ndarray, a: np.ndarray, r: np.ndarray, step: int
    ) -> tuple[int | None, float]:
        """Score all mature specialists on observed (x, a, r) MSE with bounded-lag EMA + pointer hysteresis."""
        mature = self.mature_entries
        if not mature:
            return None, float("inf")

        raw_losses: dict[int, float] = {}
        ema_losses: dict[int, float] = {}
        for entry in mature:
            loss = self._obs_mse(entry.model, X, a, r)
            entry.last_eval_loss = loss
            if entry.ema_eval_loss is None:
                entry.ema_eval_loss = loss
            else:
                prev_capped = min(entry.ema_eval_loss, loss + 0.03)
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

        chosen = self.active_regime_id
        self.entries[chosen].last_active_step = step
        return chosen, raw_losses[chosen]

    def cull_dormant(self, step: int) -> list[int]:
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
            cands = [e for e in self.entries.values() if e.regime_id != self.active_regime_id]
            if not cands:
                break
            stalest = min(cands, key=lambda e: (e.last_active_step, -e.last_eval_loss))
            self.entries.pop(stalest.regime_id, None)
            self.total_culls += 1
