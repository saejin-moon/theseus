"""TheseusBanditLoop: Phase 1B interactive contextual bandit orchestrator with:
- Unified Mixture Propensity Logging (MetaArbiter + ActiveProbeAgent + ActionMask)
- Strict t_decision-ordered delayed-reward queue feeding truncated O(R_max) BOCPD
- Proactive CovariateShiftDetector running at predict_batch() during [t - D, t] delay gap
- Partial-feedback 2-fold OOS Bidirectional Transfer Conflict + 0%-traffic shadow incubation
- Counterfactual Switch-DR CORRAL updates & dynamic-base per-arm residual scout.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass

import numpy as np

from theseus.bandits.corral import BanditCandidate, CorralArbiter
from theseus.bandits.memory import (
    BanditHistoricalStore,
    BanditRegimeBank,
    bandit_bidirectional_transfer_conflict,
)
from theseus.bandits.models import (
    ActiveProbeAgent,
    ContextualArmModel,
    fit_contextual_arm_model,
)
from theseus.core.types import (
    ActionMask,
    ConstraintFilter,
    ReactiveCritiquePacket,
    SpecialistOutput,
    TheseusConfig,
    apply_action_mask,
)
from theseus.drift.monitor import (
    BOCPDMonitor,
    CovariateShiftDetector,
    TransferConflictResult,
)


@dataclass(frozen=True)
class BanditDecisionPacket:
    """Immutable decision snapshot recorded at t_decision for delayed-feedback maturation."""

    t_decision: int
    X: np.ndarray
    actions: np.ndarray
    propensities: np.ndarray
    q_ensemble_pre: np.ndarray
    candidates: list[BanditCandidate]
    selected_candidate: str
    hot_ms: float


class TheseusBanditLoop:
    """Domain-agnostic 3+1 rapid-adaptation contextual bandit loop (Hard Code Nothing)."""

    def __init__(
        self,
        num_arms: int,
        config: TheseusConfig | None = None,
        constraint_filter: ConstraintFilter | None = None,
    ) -> None:
        self.num_arms = int(num_arms)
        self.config = config or TheseusConfig()
        self.constraint_filter = constraint_filter
        self.rng = np.random.default_rng(self.config.seed)

        self.store = BanditHistoricalStore(min_era_size=self.config.min_era_size)
        self.bank = BanditRegimeBank(
            num_arms=self.num_arms,
            max_regimes=self.config.max_regimes,
            slice_cap=max(self.config.regime_slice_cap, 1000),
            l2=max(self.config.regime_l2, 1.0),
            hysteresis_eps=0.004,
            incubation_batches=self.config.incubation_batches,
            dormancy_batches=self.config.dormancy_batches,
            use_hysteresis=self.config.use_hysteresis,
        )
        self.bocpd = BOCPDMonitor(
            hazard=self.config.bocpd_hazard,
            max_run_length=self.config.bocpd_max_run_length,
        )
        self.cov_shift = CovariateShiftDetector()
        self.probe_agent = ActiveProbeAgent(
            num_arms=self.num_arms,
            min_budget=self.config.probe_min_budget,
            max_budget=self.config.probe_max_budget,
        )
        self.arbiter = CorralArbiter(num_arms=self.num_arms, config=self.config)

        # Frozen Hot-Path snapshots
        self._anchor_model: ContextualArmModel | None = None
        self._anchor_residual: ContextualArmModel | None = None
        self._regime_residual: ContextualArmModel | None = None
        self._scout_standalone: ContextualArmModel | None = None

        self._reactive = ReactiveCritiquePacket(
            changepoint_prob=0.0,
            expected_run_length=1.0,
            covariate_shift_score=0.0,
            transfer_conflict_score=0.0,
            transfer_conflict_triggered=False,
            residual_shrinkage=0.25,
            active_regime_id=None,
            brier_reliability=0.0,
            brier_resolution=0.0,
            brier_uncertainty=0.0,
        )

        # Strict t_decision-ordered heap for delayed reward maturation
        self._matured_heap: list[tuple[int, int, BanditDecisionPacket, np.ndarray]] = []
        self._heap_seq = 0
        self._next_expected_t = 0
        self._last_cov_shift = 0.0
        self._warm_step = 0
        self._last_spawn_step = -1000
        self._last_anchor_rows = 0
        self._ref_mse_ema: float | None = None
        self._anomaly_streak = 0
        self._decision_count = 0

    def _build_mask(self, X: np.ndarray) -> ActionMask | None:
        if self.constraint_filter is None:
            return None
        return ActionMask(np.asarray(self.constraint_filter.get_mask(X, self.num_arms), dtype=np.bool_))

    def select_actions(self, X: np.ndarray, t_decision: int | None = None) -> BanditDecisionPacket:
        """Hot Path: select actions from unified masked propensity p_final(a | x) (< 2 ms)."""
        t0 = time.perf_counter()
        X_arr = np.asarray(X, dtype=np.float64)
        n = X_arr.shape[0]
        t_dec = self._decision_count if t_decision is None else int(t_decision)
        self._decision_count += 1
        mask = self._build_mask(X_arr)

        # Proactive covariate shift runs immediately on arrival (covers delayed-feedback gap!)
        self._last_cov_shift = self.cov_shift.score_and_update(X_arr)

        if self._anchor_model is None:
            uniform = np.full((n, self.num_arms), 1.0 / self.num_arms, dtype=np.float64)
            q0 = np.zeros((n, self.num_arms), dtype=np.float64)
            _, p_final = apply_action_mask(q0, uniform, mask)
            assert p_final is not None
            actions = self._sample_rows(p_final)
            props = p_final[np.arange(n), actions]
            hot_ms = (time.perf_counter() - t0) * 1000.0
            return BanditDecisionPacket(
                t_decision=t_dec,
                X=X_arr,
                actions=actions,
                propensities=props,
                q_ensemble_pre=q0,
                candidates=[],
                selected_candidate="cold_start",
                hot_ms=hot_ms,
            )

        # 1. Agent 1: Invariant Anchor
        a_sc, a_var = self._anchor_model.predict(X_arr)
        anchor_out = SpecialistOutput("anchor", a_sc, a_var)

        # 2. Agent 2: Active Regime Specialist
        regime_out: SpecialistOutput | None = None
        if self.config.use_regime_pool:
            active_e = self.bank.get_active_entry()
            if active_e is not None:
                r_sc, r_var = active_e.model.predict(X_arr)
                regime_out = SpecialistOutput("regime", r_sc, r_var)
            else:
                regime_out = SpecialistOutput("regime", a_sc.copy(), a_var * 2.0)

        # 3. Agent 3: Dynamic-base per-arm residual scout + standalone
        anchor_delta: SpecialistOutput | None = None
        regime_delta: SpecialistOutput | None = None
        scout_standalone: SpecialistOutput | None = None
        if self.config.use_residual:
            if self._anchor_residual is not None:
                d_sc, d_var = self._anchor_residual.predict(X_arr)
                anchor_delta = SpecialistOutput("anchor_delta", d_sc, d_var, is_residual=True)
            if self._regime_residual is not None:
                d_sc, d_var = self._regime_residual.predict(X_arr)
                regime_delta = SpecialistOutput("regime_delta", d_sc, d_var, is_residual=True)
            if self._scout_standalone is not None:
                s_sc, s_var = self._scout_standalone.predict(X_arr)
                scout_standalone = SpecialistOutput("scout_standalone", s_sc, s_var)

        candidates = self.arbiter.build_candidates(
            anchor_out=anchor_out,
            regime_out=regime_out,
            anchor_delta=anchor_delta,
            regime_delta=regime_delta,
            scout_standalone=scout_standalone,
            mask=mask,
        )

        # 4. Agent 4: Context-Space Epistemic Active Probe
        p_probe: np.ndarray | None = None
        gamma: np.ndarray | None = None
        if self.config.use_active_probe:
            probe_inputs = [anchor_out]
            if regime_out is not None:
                probe_inputs.append(regime_out)
            if scout_standalone is not None:
                probe_inputs.append(scout_standalone)
            p_probe, gamma = self.probe_agent.propose(probe_inputs, self._reactive, mask=mask)

        # Compose ONE unified masked & floored propensity distribution BEFORE sampling!
        p_final, q_ens, selected = self.arbiter.compose_unified_policy(
            candidates, p_probe, gamma, mask=mask
        )
        actions = self._sample_rows(p_final)
        props = p_final[np.arange(n), actions]
        hot_ms = (time.perf_counter() - t0) * 1000.0
        return BanditDecisionPacket(
            t_decision=t_dec,
            X=X_arr,
            actions=actions,
            propensities=props,
            q_ensemble_pre=q_ens,
            candidates=candidates,
            selected_candidate=selected,
            hot_ms=hot_ms,
        )

    def _sample_rows(self, probs: np.ndarray) -> np.ndarray:
        cdf = np.cumsum(probs, axis=1)
        cdf[:, -1] = 1.0
        u = self.rng.uniform(0.0, 1.0, size=(probs.shape[0], 1))
        return np.argmax(cdf >= u, axis=1).astype(np.int64)

    def observe_feedback(self, packet: BanditDecisionPacket, rewards: np.ndarray) -> int:
        """Queue matured feedback keyed by `t_decision` and process strictly in order!

        Returns the number of in-order batches ingested into BOCPD & Warm Path.
        """
        r_arr = np.asarray(rewards, dtype=np.float64).reshape(packet.X.shape[0])
        self._heap_seq += 1
        heapq.heappush(self._matured_heap, (packet.t_decision, self._heap_seq, packet, r_arr))
        processed = 0
        # Drain strictly contiguous/ordered t_decision packets so BOCPD never sees out-of-order shocks
        while self._matured_heap and self._matured_heap[0][0] <= self._next_expected_t:
            t_dec, _, pkt, rew = heapq.heappop(self._matured_heap)
            self._ingest_in_order(pkt, rew)
            self._next_expected_t = max(self._next_expected_t, t_dec + 1)
            processed += 1
        return processed

    def flush_pending(self) -> int:
        """Process any remaining queued feedback in strict t_decision ascending order."""
        processed = 0
        while self._matured_heap:
            t_dec, _, pkt, rew = heapq.heappop(self._matured_heap)
            self._ingest_in_order(pkt, rew)
            self._next_expected_t = max(self._next_expected_t, t_dec + 1)
            processed += 1
        return processed

    def _ingest_in_order(self, packet: BanditDecisionPacket, rewards: np.ndarray) -> None:
        self._warm_step += 1
        X, a, r, props = packet.X, packet.actions, rewards, packet.propensities
        n = X.shape[0]
        idx = np.arange(n)

        # 1. Update CORRAL log-barrier weights via unbiased Switch-DR (using pre-feedback q_ensemble_pre!)
        if packet.candidates:
            self.arbiter.update(packet.candidates, packet.q_ensemble_pre, a, r, props)

        # 2. Compute active-model reward-prediction MSE and update truncated O(R_max) BOCPD
        d = X.shape[1]
        param_scale = self.num_arms * (d + 1)
        # Domain-agnostic sample-complexity scaling (proportional only to A * (d + 1))
        self.bank.slice_cap = max(self.config.regime_slice_cap, 12 * param_scale, 1000)
        if self._anchor_model is not None:
            ref_m = (
                self.bank.get_active_entry().model
                if (self.config.use_regime_pool and self.bank.get_active_entry() is not None)
                else self._anchor_model
            )
            ref_pred = ref_m.predict(X)[0][idx, a]
            ref_mse = float(np.mean((r - ref_pred) ** 2))
        else:
            ref_mse = float(np.mean((r - packet.q_ensemble_pre[idx, a]) ** 2))
        bocpd_state = self.bocpd.update(ref_mse)

        # 3. Append to bounded store
        self.store.append(X, a, r, props)

        # 4. BanditRegimeBank lifecycle (clean post-shift slices + 0%-traffic shadow incubation)
        conflict = TransferConflictResult(False, 0.0, 0.0, 0.0)
        if self.config.use_regime_pool:
            if len(self.bank.entries) == 0:
                if self.store.total_rows >= max(25, n):
                    Xi, ai, ri, _ = self.store.get_recent(self.store.total_rows)
                    self.bank.spawn_regime(Xi, ai, ri, step=self._warm_step, immediate_mature=True)
            else:
                promoted = self.bank.step_incubation(X, a, r, step=self._warm_step)
                if promoted:
                    self._ref_mse_ema = None
                    self._anomaly_streak = 0
                    self.arbiter.on_regime_switch()

                prev_id = self.bank.active_regime_id
                chosen_id, best_mse = self.bank.select_active_regime(X, a, r, step=self._warm_step)
                switched = (prev_id is not None) and (chosen_id != prev_id)

                if self._ref_mse_ema is None:
                    self._ref_mse_ema = best_mse
                mse_margin = max(0.012, 0.25 * self._ref_mse_ema)
                clean_recurring = switched and (best_mse <= self._ref_mse_ema + mse_margin)
                if clean_recurring:
                    self.arbiter.on_regime_switch()
                anomalous = (
                    (best_mse > self._ref_mse_ema + mse_margin)
                    or (
                        bocpd_state.changepoint_prob >= self.config.bocpd_shift_threshold
                        and not clean_recurring
                    )
                    or (self._last_cov_shift >= 2.2 and not clean_recurring)
                )

                if clean_recurring:
                    self.store.maybe_finalize_era()
                    self._anomaly_streak = 0
                    self._ref_mse_ema = 0.5 * self._ref_mse_ema + 0.5 * best_mse
                elif anomalous:
                    self._anomaly_streak += 1
                else:
                    self._anomaly_streak = 0
                    self._ref_mse_ema = 0.85 * self._ref_mse_ema + 0.15 * best_mse

                cooldown_ok = (
                    self._warm_step - self._last_spawn_step
                ) >= self.config.spawn_cooldown_batches
                active_e = self.bank.get_active_entry()
                min_spawn_rows = max(40, param_scale)

                spawned = False
                if (
                    active_e is not None
                    and active_e.X_raw.shape[0] >= min_spawn_rows
                    and cooldown_ok
                    and not clean_recurring
                    and not self.bank.incubating_entries
                    and self._anomaly_streak >= 2
                    and self.store.total_rows >= min_spawn_rows
                ):
                    post_batches = min(self._anomaly_streak, 4)
                    slice_n = min(self.store.total_rows, max(post_batches * n, min_spawn_rows))
                    Xn, an, rn, _ = self.store.get_recent(slice_n)
                    cand_m = fit_contextual_arm_model(Xn, an, rn, self.num_arms, l2=self.bank.l2)
                    conflict = bandit_bidirectional_transfer_conflict(
                        active_e.X_raw,
                        active_e.a_raw,
                        active_e.r_raw,
                        Xn,
                        an,
                        rn,
                        active_e.model,
                        cand_m,
                        num_arms=self.num_arms,
                        tau=0.012,
                        z_threshold=self.config.conflict_z,
                    )
                    best_bank_on_new = min(
                        self.bank._obs_mse(e.model, Xn, an, rn) for e in self.bank.mature_entries
                    )
                    novel = (best_bank_on_new - conflict.new_oos_loss) > 0.010
                    if conflict.triggered and novel:
                        self.store.maybe_finalize_era()
                        self.bank.spawn_regime(
                            Xn, an, rn, step=self._warm_step, immediate_mature=False
                        )
                        self._last_spawn_step = self._warm_step
                        self._anomaly_streak = 0
                        spawned = True

                # Allow newly promoted regimes to finish warming up without starvation; protect mature regimes during anomalies
                warming_up = (
                    active_e is not None and active_e.X_raw.shape[0] < 2 * param_scale
                )
                if (
                    not spawned
                    and (not anomalous or warming_up)
                    and not conflict.triggered
                    and not self.bank.incubating_entries
                ):
                    self.bank.append_to_active(X, a, r, step=self._warm_step)

                self.bank.cull_dormant(step=self._warm_step)
        else:
            if bocpd_state.changepoint_prob >= self.config.bocpd_shift_threshold:
                self.store.maybe_finalize_era()

        # 5. Update ReactiveCritiquePacket
        shift_strength = max(
            bocpd_state.changepoint_prob,
            min(1.0, self._last_cov_shift / 2.0),
            1.0 if conflict.triggered else 0.0,
        )
        self._reactive = ReactiveCritiquePacket(
            changepoint_prob=bocpd_state.changepoint_prob,
            expected_run_length=bocpd_state.expected_run_length,
            covariate_shift_score=self._last_cov_shift,
            transfer_conflict_score=conflict.conflict_score,
            transfer_conflict_triggered=conflict.triggered,
            residual_shrinkage=float(np.clip(shift_strength, 0.15, 1.0)),
            active_regime_id=self.bank.active_regime_id,
            brier_reliability=0.0,
            brier_resolution=0.0,
            brier_uncertainty=0.0,
        )

        # 6. Refit Agent 1 (Firewalled Anchor — Occam's Razor lean regularized coarse-era fit)
        if self._anchor_model is None or not self.config.use_firewall or (
            self.store.total_seen - self._last_anchor_rows
        ) >= max(n * 4, 100):
            Xa, aa, ra = self.store.get_anchor_data(
                tail_guard=self.config.recent_window_min * 2,
                include_unfinalized_tail=(not self.config.use_firewall),
                max_rows=self.config.max_anchor_rows,
            )
            sw_a: np.ndarray | None = None
            if not self.config.use_firewall:
                decay = float(np.log(2.0) / max(bocpd_state.expected_run_length * n, 25.0))
                ages = np.arange(Xa.shape[0] - 1, -1, -1, dtype=np.float64)
                sw_a = np.exp(-decay * ages)
                sw_a *= Xa.shape[0] / max(float(np.sum(sw_a)), 1e-12)
            self._anchor_model = fit_contextual_arm_model(
                Xa, aa, ra, self.num_arms, l2=self.config.anchor_l2, sample_weights=sw_a
            )
            self._last_anchor_rows = self.store.total_seen

        # 7. Refit Agent 3 (Dynamic-Base Per-Arm Fast Residual Scout + Standalone)
        if self.config.use_residual and self._anchor_model is not None:
            rec_cap = max(self.config.recent_window_max, 4 * param_scale)
            rec_n = min(self.store.total_rows, rec_cap)
            if rec_n >= 15:
                Xr, ar, rr, _ = self.store.get_recent(rec_n)
                eff_span = max(
                    float(self.config.recent_window_min),
                    min(
                        float(rec_cap),
                        bocpd_state.expected_run_length * max(float(n), 1.0),
                    ),
                )
                ages = np.arange(rec_n - 1, -1, -1, dtype=np.float64)
                decay = np.log(2.0) / max(eff_span * 0.5, 5.0)
                w_rec = np.exp(-decay * ages)
                w_rec *= rec_n / max(float(np.sum(w_rec)), 1e-12)
                adaptive_l2 = float(self.config.residual_base_l2) / float(
                    np.clip(self._reactive.residual_shrinkage, 0.15, 1.0)
                )

                # Dynamic base predictions recomputed fresh against CURRENT frozen models!
                idx_r = np.arange(rec_n)
                anc_base = self._anchor_model.predict(Xr)[0][idx_r, ar]
                self._anchor_residual = fit_contextual_arm_model(
                    Xr,
                    ar,
                    rr,
                    self.num_arms,
                    l2=adaptive_l2,
                    sample_weights=w_rec,
                    offset_for_chosen=anc_base,
                )

                active_e = self.bank.get_active_entry() if self.config.use_regime_pool else None
                if active_e is not None:
                    reg_base = active_e.model.predict(Xr)[0][idx_r, ar]
                    self._regime_residual = fit_contextual_arm_model(
                        Xr,
                        ar,
                        rr,
                        self.num_arms,
                        l2=adaptive_l2,
                        sample_weights=w_rec,
                        offset_for_chosen=reg_base,
                    )
                else:
                    self._regime_residual = None

                self._scout_standalone = fit_contextual_arm_model(
                    Xr,
                    ar,
                    rr,
                    self.num_arms,
                    l2=max(adaptive_l2 * 0.35, 0.3),
                    sample_weights=w_rec,
                )
