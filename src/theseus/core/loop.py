"""TheseusLoop: Phase 1A prequential orchestrator uniting the Hot Path (<2ms) and
Warm Path (micro-batch BOCPD, OOS Bidirectional Transfer Conflict, frame-consistent
RegimeBank, dynamic-base logit residual scout, Fixed-Share Meta-Arbiter, and Firewalled Critic).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable

import numpy as np

from theseus.agents.specialists import (
    FastResidualScoutAgent,
    InvariantAnchorAgent,
    RegimePoolAgent,
)
from theseus.arbiter.meta_arbiter import MetaArbiter
from theseus.core.math_utils import (
    LinearGLMModel,
    RandomFourierProjection,
    classification_accuracy,
    fit_glm_map,
    per_sample_loss,
)
from theseus.core.memory import HistoricalStore, RegimeBank
from theseus.core.types import (
    ActionMask,
    ConstraintFilter,
    DataBatch,
    GlobalCritiquePacket,
    HybridCandidate,
    LoopStepRecord,
    ReactiveCritiquePacket,
    SpecialistOutput,
    TaskSpec,
    TheseusConfig,
    apply_action_mask,
)
from theseus.critic.decomposed_critic import DecomposedCritic
from theseus.drift.monitor import (
    BidirectionalTransferConflict,
    BOCPDMonitor,
    CovariateShiftDetector,
    TransferConflictResult,
)


class TheseusLoop:
    """Domain-agnostic prequential rapid-adaptation loop (Hard Code Nothing invariant)."""

    def __init__(
        self,
        task_spec: TaskSpec,
        config: TheseusConfig | None = None,
        constraint_filter: ConstraintFilter | None = None,
        feature_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.task_spec = task_spec
        self.config = config or TheseusConfig()
        self.constraint_filter = constraint_filter
        self._custom_feature_fn = feature_fn
        self._rff: RandomFourierProjection | None = None

        self.store = HistoricalStore(min_era_size=self.config.min_era_size)
        self.bank = RegimeBank(
            task_spec=task_spec,
            max_regimes=self.config.max_regimes,
            slice_cap=self.config.regime_slice_cap,
            l2=self.config.regime_l2,
            fisher_prior_strength=self.config.fisher_prior_strength,
            fisher_damping=self.config.fisher_damping,
            fisher_temp=self.config.fisher_temp,
            hysteresis_eps=self.config.hysteresis_eps,
            incubation_batches=self.config.incubation_batches,
            dormancy_batches=self.config.dormancy_batches,
            use_fisher_prior=self.config.use_fisher_prior,
            use_hysteresis=self.config.use_hysteresis,
        )
        self.bocpd = BOCPDMonitor(
            hazard=self.config.bocpd_hazard,
            max_run_length=self.config.bocpd_max_run_length,
        )
        self.cov_shift = CovariateShiftDetector()
        self.conflict_detector = BidirectionalTransferConflict(
            tau=self.config.conflict_tau,
            z_threshold=self.config.conflict_z,
            l2=max(self.config.regime_l2 * 2.0, 1.0),
        )

        self.anchor_agent = InvariantAnchorAgent(task_spec, self.config)
        self.regime_agent = RegimePoolAgent(task_spec)
        self.scout_agent = FastResidualScoutAgent(task_spec, self.config)

        self.arbiter = MetaArbiter(task_spec, self.config)
        self.critic = DecomposedCritic(task_spec, self.config)

        self._anchor_model: LinearGLMModel | None = None
        self._anchor_residual_model: LinearGLMModel | None = None
        self._regime_residual_model: LinearGLMModel | None = None
        self._scout_standalone_model: LinearGLMModel | None = None

        self._global_critique = GlobalCritiquePacket(num_finalized_eras=0)
        self._reactive_critique = ReactiveCritiquePacket(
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

        self._step = 0
        self._last_spawn_step = -1000
        self._last_anchor_era_count = -1
        self._last_anchor_rows = 0
        self._last_hot_ms = 0.0
        self._last_cov_shift = 0.0
        self._ref_loss_ema: float | None = None
        self._anomaly_streak = 0

    def transform_features(self, X_raw: np.ndarray) -> np.ndarray:
        """Apply optional feature_fn or domain-agnostic RFF projection."""
        X_arr = np.asarray(X_raw, dtype=np.float64)
        if self._custom_feature_fn is not None:
            return np.asarray(self._custom_feature_fn(X_arr), dtype=np.float64)
        if self.config.rff_dim > 0:
            if self._rff is None:
                self._rff = RandomFourierProjection(
                    input_dim=X_arr.shape[1],
                    rff_dim=self.config.rff_dim,
                    gamma=self.config.rff_gamma,
                    seed=self.config.seed,
                )
            return self._rff.transform(X_arr)
        return X_arr

    def set_feature_fn(self, feature_fn: Callable[[np.ndarray], np.ndarray]) -> None:
        """Swap feature transform and cleanly reset/recompile ALL dimension-dependent state."""
        self._custom_feature_fn = feature_fn
        self._rff = None
        self.cov_shift.reset()
        self.arbiter.reset_gate()
        self.critic.clear_era_baselines()
        self.bank.recompile_all(self.transform_features)
        self._anchor_model = None
        self._anchor_residual_model = None
        self._regime_residual_model = None
        self._scout_standalone_model = None
        self._last_anchor_era_count = -1
        self._last_anchor_rows = 0

    def _build_mask(self, X_raw: np.ndarray) -> ActionMask | None:
        if self.constraint_filter is None:
            return None
        raw_mask = self.constraint_filter.get_mask(X_raw, self.task_spec.num_outputs)
        return ActionMask(np.asarray(raw_mask, dtype=np.bool_))

    def predict_batch(
        self,
        X_raw: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None, list[HybridCandidate], str]:
        """Hot Path: stateless prediction across 3 specialists + Meta-Arbiter (<2ms target)."""
        t0 = time.perf_counter()
        X_arr = np.asarray(X_raw, dtype=np.float64)
        n = X_arr.shape[0]
        k_out = self.task_spec.num_outputs
        mask = self._build_mask(X_arr)
        X_feat = self.transform_features(X_arr)

        # Proactive covariate-shift check at prediction time (works BEFORE delayed labels arrive!)
        self._last_cov_shift = self.cov_shift.score_and_update(X_feat)

        if self._anchor_model is None:
            zero_scores = np.zeros((n, k_out), dtype=np.float64)
            init_probs = (
                np.full((n, k_out), 1.0 / k_out, dtype=np.float64)
                if self.task_spec.is_classification
                else None
            )
            m_scores, m_probs = apply_action_mask(zero_scores, init_probs, mask)
            cold_cand = HybridCandidate(
                name="cold_start",
                scores=m_scores,
                probs=m_probs,
                epistemic_var=np.ones((n, k_out), dtype=np.float64),
                components=(),
            )
            self._last_hot_ms = (time.perf_counter() - t0) * 1000.0
            return m_scores, m_probs, [cold_cand], "cold_start"

        anchor_out = self.anchor_agent.predict(self._anchor_model, X_feat)

        regime_out: SpecialistOutput | None = None
        if self.config.use_regime_pool:
            active_entry = self.bank.get_active_entry()
            regime_out = self.regime_agent.predict(active_entry, X_feat, anchor_out)

        anchor_delta: SpecialistOutput | None = None
        regime_delta: SpecialistOutput | None = None
        scout_standalone: SpecialistOutput | None = None
        if self.config.use_residual:
            if self._anchor_residual_model is not None:
                anchor_delta = self.scout_agent.predict_delta(
                    self._anchor_residual_model, X_feat, name="anchor_delta"
                )
            if self._regime_residual_model is not None:
                regime_delta = self.scout_agent.predict_delta(
                    self._regime_residual_model, X_feat, name="regime_delta"
                )
            if self._scout_standalone_model is not None:
                scout_standalone = self.scout_agent.predict_standalone(
                    self._scout_standalone_model, X_feat
                )

        candidates = self.arbiter.build_candidates(
            X_feat=X_feat,
            anchor_out=anchor_out,
            regime_out=regime_out,
            anchor_delta=anchor_delta,
            regime_delta=regime_delta,
            scout_standalone=scout_standalone,
            mask=mask,
        )
        ens_scores, ens_probs, selected = self.arbiter.combine(candidates, mask=mask)
        self._last_hot_ms = (time.perf_counter() - t0) * 1000.0
        return ens_scores, ens_probs, candidates, selected

    def update_batch(
        self,
        batch: DataBatch,
        ens_scores: np.ndarray,
        ens_probs: np.ndarray | None,
        candidates: list[HybridCandidate],
        selected_candidate: str,
    ) -> LoopStepRecord:
        """Warm Path: evaluate outcomes with pre-update weights, detect drift/conflict,
        manage RegimeBank with clean post-shift slices, refit stateless heads, emit critiques.
        """
        assert batch.y is not None, "update_batch requires ground-truth labels y"
        t0 = time.perf_counter()
        self._step += 1
        X_raw = batch.X
        y = batch.y
        X_feat = self.transform_features(X_raw)
        cov_score = self._last_cov_shift

        # 1. Snapshot PRE-UPDATE weights for strictly leak-free paired LOO attribution!
        pre_update_weights = self.arbiter.weights

        step_loss = float(
            np.mean(per_sample_loss(ens_scores, y, self.task_spec, probs=ens_probs))
        )
        acc = (
            classification_accuracy(ens_probs, y)
            if (self.task_spec.is_classification and ens_probs is not None)
            else None
        )

        # Update Meta-Arbiter weights AFTER snapshotting pre_update_weights
        if candidates and candidates[0].name != "cold_start":
            self.arbiter.update(X_feat, y, candidates)

        # 2. Feed active-specialist surprise into truncated O(R_max) BOCPD
        if self._anchor_model is not None:
            ref_model = (
                self.bank.get_active_entry().model
                if (self.config.use_regime_pool and self.bank.get_active_entry() is not None)
                else self._anchor_model
            )
            ref_scores, _ = ref_model.predict(X_feat)
            ref_loss = float(np.mean(per_sample_loss(ref_scores, y, self.task_spec)))
        else:
            ref_loss = step_loss
        bocpd_state = self.bocpd.update(ref_loss)

        # 3. Append labeled data to bounded HistoricalStore
        self.store.append(X_raw, y, batch.timestamps)

        # 4. RegimeBank lifecycle
        conflict_result = TransferConflictResult(False, 0.0, 0.0, 0.0)
        if self.config.use_regime_pool:
            if len(self.bank.entries) == 0:
                if self.store.total_rows >= max(20, batch.batch_size):
                    X_init, y_init = self.store.get_recent(self.store.total_rows)
                    self.bank.spawn_regime(
                        X_init,
                        self.transform_features(X_init),
                        y_init,
                        step=self._step,
                        immediate_mature=True,
                    )
            else:
                # 0%-traffic shadow incubation step for immature spawns
                promoted_ids = self.bank.step_incubation(
                    X_raw, X_feat, y, step=self._step, X_feat_fn=self.transform_features
                )
                if promoted_ids:
                    self._ref_loss_ema = None
                    self._anomaly_streak = 0

                # Match all mature bank specialists on current batch (catches recurring & silent shifts!)
                if batch.batch_size >= 15:
                    X_match_feat, y_match = X_feat, y
                else:
                    match_n = min(self.store.total_rows, 25)
                    X_match_raw, y_match = self.store.get_recent(match_n)
                    X_match_feat = self.transform_features(X_match_raw)
                prev_active_id = self.bank.active_regime_id
                chosen_id, best_bank_loss = self.bank.select_active_regime(
                    X_match_feat, y_match, step=self._step
                )
                switched_to_existing = (prev_active_id is not None) and (
                    chosen_id != prev_active_id
                )

                # Scale-aware anomaly margin (works for both cross-entropy and arbitrary-scale MSE)
                if self._ref_loss_ema is None:
                    self._ref_loss_ema = best_bank_loss
                loss_margin = (
                    0.12
                    if self.task_spec.is_classification
                    else max(0.12, 0.25 * abs(self._ref_loss_ema))
                )
                clean_recurring_match = switched_to_existing and (
                    best_bank_loss <= self._ref_loss_ema + loss_margin
                )
                anomalous_batch = (
                    (best_bank_loss > self._ref_loss_ema + loss_margin)
                    or (
                        bocpd_state.changepoint_prob >= self.config.bocpd_shift_threshold
                        and not clean_recurring_match
                    )
                    or (cov_score >= 1.5 and not clean_recurring_match)
                )

                if clean_recurring_match:
                    # Finalize previous era on confirmed recurring switches too so eras stay pure!
                    self.store.maybe_finalize_era()
                    self._anomaly_streak = 0
                    self._ref_loss_ema = 0.5 * self._ref_loss_ema + 0.5 * best_bank_loss
                elif anomalous_batch:
                    self._anomaly_streak += 1
                else:
                    self._anomaly_streak = 0
                    self._ref_loss_ema = 0.85 * self._ref_loss_ema + 0.15 * best_bank_loss

                cooldown_ok = (
                    self._step - self._last_spawn_step
                ) >= self.config.spawn_cooldown_batches
                active_entry = self.bank.get_active_entry()

                spawned = False
                if (
                    active_entry is not None
                    and cooldown_ok
                    and not clean_recurring_match
                    and not self.bank.incubating_entries
                    and self._anomaly_streak >= 2
                    and self.store.total_rows >= 40
                ):
                    # STRICTLY pure post-anomaly batches — NEVER grab old pre-shift rows!
                    post_shift_batches = min(self._anomaly_streak, 4)
                    slice_n = min(self.store.total_rows, post_shift_batches * batch.batch_size)
                    X_new_raw, y_new = self.store.get_recent(slice_n)
                    X_new_feat = self.transform_features(X_new_raw)
                    cand_model = fit_glm_map(
                        X_new_feat, y_new, self.task_spec, l2=self.config.regime_l2
                    )
                    conflict_result = self.conflict_detector.evaluate(
                        old_X=self.transform_features(active_entry.X_raw),
                        old_y=active_entry.y_raw,
                        new_X=X_new_feat,
                        new_y=y_new,
                        old_model=active_entry.model,
                        new_model=cand_model,
                        task_spec=self.task_spec,
                    )
                    best_existing_on_new = min(
                        float(
                            np.mean(
                                per_sample_loss(
                                    e.model.predict(X_new_feat)[0], y_new, self.task_spec
                                )
                            )
                        )
                        for e in self.bank.mature_entries
                    )
                    base_scale = (
                        1.0
                        if self.task_spec.is_classification
                        else max(abs(self._ref_loss_ema), 1.0)
                    )
                    novel_beyond_bank = (
                        best_existing_on_new - conflict_result.new_oos_loss
                    ) > (self.config.conflict_tau * base_scale)

                    if conflict_result.triggered and novel_beyond_bank:
                        self.store.maybe_finalize_era()
                        self.bank.spawn_regime(
                            X_new_raw,
                            X_new_feat,
                            y_new,
                            step=self._step,
                            immediate_mature=False,
                        )
                        self._last_spawn_step = self._step
                        self._anomaly_streak = 0
                        spawned = True

                # Append clean batches to active specialist (never poison during shift/incubation!)
                if (
                    not spawned
                    and not anomalous_batch
                    and not conflict_result.triggered
                    and not self.bank.incubating_entries
                ):
                    self.bank.append_to_active(
                        X_raw, self.transform_features, y, step=self._step
                    )

                self.bank.cull_dormant(step=self._step)
        else:
            if bocpd_state.changepoint_prob >= self.config.bocpd_shift_threshold:
                self.store.maybe_finalize_era()

        # 5. Critic evaluation with strictly PRE-UPDATE weights for leak-free LOO attribution
        ens_loss, bs, reactive_packet = self.critic.evaluate_and_build_reactive_critique(
            ensemble_scores=ens_scores,
            ensemble_probs=ens_probs,
            y=y,
            candidates=candidates if (candidates and candidates[0].name != "cold_start") else [],
            weights=pre_update_weights,
            bocpd_state=bocpd_state,
            covariate_shift=cov_score,
            conflict_result=conflict_result,
            active_regime_id=self.bank.active_regime_id,
        )
        self._reactive_critique = reactive_packet

        # 6. Refit Agent 1 (Invariant Anchor) — firewalled unless use_firewall=False ablation
        finalized_eras_raw, are_finalized = self.store.get_finalized_eras(
            tail_guard=self.config.recent_window_min * 2,
            include_unfinalized_tail=(not self.config.use_firewall),
        )
        finalized_eras_feat = [
            (eid, self.transform_features(Xe), ye) for eid, Xe, ye in finalized_eras_raw
        ]
        should_refit_anchor = (
            self._anchor_model is None
            or not self.config.use_firewall
            or len(finalized_eras_feat) != self._last_anchor_era_count
            or (self.store.total_seen - self._last_anchor_rows) >= max(batch.batch_size * 4, 100)
        )
        if should_refit_anchor and finalized_eras_feat:
            # ONLY cache intrinsic era baselines for truly immutable finalized eras!
            if are_finalized:
                for eid, Xe, ye in finalized_eras_feat:
                    if (
                        eid < self.store.num_finalized_eras
                        and eid not in self.critic._cached_era_baselines
                    ):
                        # 2-fold OOS baseline loss (no in-sample downward bias!)
                        n_e = Xe.shape[0]
                        if n_e >= 20:
                            ia, ib = np.arange(0, n_e, 2), np.arange(1, n_e, 2)
                            ma = fit_glm_map(Xe[ia], ye[ia], self.task_spec, l2=self.config.anchor_l2)
                            mb = fit_glm_map(Xe[ib], ye[ib], self.task_spec, l2=self.config.anchor_l2)
                            la = per_sample_loss(ma.predict(Xe[ib])[0], ye[ib], self.task_spec)
                            lb = per_sample_loss(mb.predict(Xe[ia])[0], ye[ia], self.task_spec)
                            base_l = float(0.5 * (np.mean(la) + np.mean(lb)))
                        else:
                            me = fit_glm_map(Xe, ye, self.task_spec, l2=self.config.anchor_l2)
                            base_l = float(np.mean(per_sample_loss(me.predict(Xe)[0], ye, self.task_spec)))
                        self.critic.register_era_baseline(eid, base_l)

            # When firewall is disabled, derive genuine recency decay from BOCPD run length
            leaked_decay = (
                float(np.log(2.0) / max(bocpd_state.expected_run_length * batch.batch_size, 25.0))
                if not self.config.use_firewall
                else None
            )
            self._global_critique = self.critic.build_global_critique(
                finalized_eras_feat,
                self._anchor_model,
                reactive_recency_decay=leaked_decay,
            )
            self._anchor_model = self.anchor_agent.fit(
                finalized_eras_feat, self._global_critique
            )
            self._last_anchor_era_count = len(finalized_eras_feat)
            self._last_anchor_rows = self.store.total_seen

        # 7. Refit Agent 3 (Fast Residual Scout) dynamically against CURRENT frozen bases
        if self.config.use_residual and self._anchor_model is not None:
            recent_n = min(self.store.total_rows, self.config.recent_window_max)
            if recent_n >= 10:
                X_rec_raw, y_rec = self.store.get_recent(recent_n)
                X_rec_feat = self.transform_features(X_rec_raw)

                anchor_base_rec, _ = self._anchor_model.predict(X_rec_feat)
                self._anchor_residual_model = self.scout_agent.fit_residual(
                    X_rec_feat,
                    y_rec,
                    anchor_base_rec,
                    self._reactive_critique,
                    batch_size_hint=batch.batch_size,
                )

                active_entry = self.bank.get_active_entry() if self.config.use_regime_pool else None
                if active_entry is not None:
                    regime_base_rec, _ = active_entry.model.predict(X_rec_feat)
                    self._regime_residual_model = self.scout_agent.fit_residual(
                        X_rec_feat,
                        y_rec,
                        regime_base_rec,
                        self._reactive_critique,
                        batch_size_hint=batch.batch_size,
                    )
                else:
                    self._regime_residual_model = None

                self._scout_standalone_model = self.scout_agent.fit_standalone(
                    X_rec_feat,
                    y_rec,
                    self._reactive_critique,
                    batch_size_hint=batch.batch_size,
                )

        warm_ms = (time.perf_counter() - t0) * 1000.0
        return LoopStepRecord(
            step=self._step,
            batch_size=batch.batch_size,
            selected_candidate=selected_candidate,
            candidate_weights=self.arbiter.weights,
            loss=ens_loss,
            accuracy=acc,
            brier_score=bs,
            brier_reliability=reactive_packet.brier_reliability,
            brier_resolution=reactive_packet.brier_resolution,
            brier_uncertainty=reactive_packet.brier_uncertainty,
            changepoint_prob=bocpd_state.changepoint_prob,
            expected_run_length=bocpd_state.expected_run_length,
            covariate_shift=cov_score,
            transfer_conflict=conflict_result.conflict_score,
            active_regime_id=self.bank.active_regime_id,
            num_mature_regimes=len(self.bank.mature_entries),
            num_incubating_regimes=len(self.bank.incubating_entries),
            hot_latency_ms=self._last_hot_ms,
            warm_latency_ms=warm_ms,
            loo_attributions=reactive_packet.loo_attributions,
        )

    def run_stream(self, batches: Iterable[DataBatch]) -> list[LoopStepRecord]:
        """Strict prequential evaluation: predict batch BEFORE observing labels, then update."""
        records: list[LoopStepRecord] = []
        for batch in batches:
            ens_scores, ens_probs, candidates, selected = self.predict_batch(batch.X)
            rec = self.update_batch(batch, ens_scores, ens_probs, candidates, selected)
            records.append(rec)
        return records
