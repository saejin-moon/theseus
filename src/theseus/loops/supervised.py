"""Phase 1A prequential supervised rapid-adaptation specialists, arbiter, critic, and loop."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any

import lightgbm as lgb
import numpy as np

from theseus.core.drift import (
    BidirectionalTransferConflict,
    BOCPDMonitor,
    BOCPDState,
    CovariateShiftDetector,
    TransferConflictResult,
)
from theseus.core.math import (
    LinearGLMModel,
    RandomFourierProjection,
    classification_accuracy,
    fit_glm_map,
    murphy_brier_decomposition,
    per_sample_loss,
    softmax,
)
from theseus.core.memory import HistoricalStore, RegimeBank, RegimeEntry
from theseus.core.types import (
    ActionMask,
    ConstraintFilter,
    DataBatch,
    FloatArray,
    GlobalCritiquePacket,
    HybridCandidate,
    LoopStepRecord,
    ReactiveCritiquePacket,
    SpecialistOutput,
    TaskSpec,
    TheseusConfig,
    apply_action_mask,
    validate_2d_float,
)


class InvariantAnchorAgent:
    """Agent 1: Strictly stateless cross-regime invariant learner over finalized coarse eras."""

    task_spec: TaskSpec
    config: TheseusConfig

    def __init__(self, task_spec: TaskSpec, config: TheseusConfig) -> None:
        self.task_spec = task_spec
        self.config = config

    def fit(
        self,
        eras: list[tuple[int, FloatArray, np.ndarray]],
        critique: GlobalCritiquePacket,
    ) -> LinearGLMModel:
        if not eras:
            raise ValueError("InvariantAnchorAgent.fit requires at least one era")

        X_parts: list[FloatArray] = []
        y_parts: list[np.ndarray] = []
        era_slice_weights: list[float] = []
        n_eras = len(eras)

        for idx, (_, Xe, ye) in enumerate(eras):
            X_parts.append(Xe)
            y_parts.append(ye)
            if critique.unfirewalled_recency_decay is not None:
                age = float(n_eras - 1 - idx)
                era_slice_weights.append(float(critique.unfirewalled_recency_decay) ** age)
            else:
                era_slice_weights.append(1.0)

        X_all = np.vstack(X_parts)
        y_all = np.concatenate(y_parts)
        row_weights = np.concatenate(
            [np.full(len(ye), w, dtype=np.float64) for ye, w in zip(y_parts, era_slice_weights, strict=True)]
        )

        # Subsample symmetrically from oldest if exceeding max_anchor_rows
        cap = int(self.config.max_anchor_rows)
        if X_all.shape[0] > cap:
            X_all = X_all[-cap:]
            y_all = y_all[-cap:]
            row_weights = row_weights[-cap:]

        if self.config.use_groupdro and n_eras > 1:
            g_weights = np.full(n_eras, 1.0 / float(n_eras), dtype=np.float64)
            model = fit_glm_map(
                X_all, y_all, self.task_spec, l2=self.config.anchor_l2, sample_weights=row_weights
            )
            for _ in range(max(1, int(self.config.groupdro_steps))):
                losses = np.array(
                    [
                        float(
                            np.mean(
                                per_sample_loss(
                                    model.predict(Xe, temper=True)[0], ye, self.task_spec
                                )
                            )
                        )
                        for _, Xe, ye in eras
                    ],
                    dtype=np.float64,
                )
                g_weights *= np.exp(self.config.groupdro_eta * (losses - np.max(losses)))
                g_weights /= np.sum(g_weights)
                w_dro = np.concatenate(
                    [np.full(len(ye), float(gw * len(y_all) / max(len(ye), 1)), dtype=np.float64) for (_, _, ye), gw in zip(eras, g_weights, strict=True)]
                )[-len(X_all) :]
                model = fit_glm_map(
                    X_all, y_all, self.task_spec, l2=self.config.anchor_l2, sample_weights=w_dro
                )
            return model

        return fit_glm_map(
            X_all, y_all, self.task_spec, l2=self.config.anchor_l2, sample_weights=row_weights
        )

    def predict(self, model: LinearGLMModel, X: FloatArray) -> SpecialistOutput:
        scores, ep_var = model.predict(X, temper=True)
        return SpecialistOutput(name="anchor", scores=scores, epistemic_var=ep_var)


class RegimePoolAgent:
    """Agent 2: Stateless predictor delegating to the active `RegimeBank` specialist."""

    task_spec: TaskSpec

    def __init__(self, task_spec: TaskSpec) -> None:
        self.task_spec = task_spec

    def predict(
        self,
        active_entry: RegimeEntry | None,
        X: FloatArray,
        fallback_output: SpecialistOutput,
    ) -> SpecialistOutput:
        if active_entry is None:
            return SpecialistOutput(
                name="regime",
                scores=fallback_output.scores.copy(),
                epistemic_var=fallback_output.epistemic_var.copy(),
            )
        scores, ep_var = active_entry.model.predict(X, temper=True)
        return SpecialistOutput(
            name="regime",
            scores=scores,
            epistemic_var=ep_var,
            metadata={"regime_id": active_entry.regime_id},
        )


class FastResidualScoutAgent:
    """Agent 3: Strictly stateless dynamic-base logit/score residual specialist."""

    task_spec: TaskSpec
    config: TheseusConfig

    def __init__(self, task_spec: TaskSpec, config: TheseusConfig) -> None:
        self.task_spec = task_spec
        self.config = config

    def _window_len(self, reactive: ReactiveCritiquePacket, batch_size_hint: int, total_rows: int) -> int:
        w_min = max(int(self.config.recent_window_min), batch_size_hint)
        w_max = max(w_min, int(self.config.recent_window_max))
        cp = min(max(float(reactive.changepoint_prob), 0.0), 1.0)
        w = int(round(w_max - cp * (w_max - w_min)))
        return max(1, min(total_rows, w))

    def fit_residual(
        self,
        X_recent: FloatArray,
        y_recent: np.ndarray,
        base_scores_recent: FloatArray,
        reactive: ReactiveCritiquePacket,
        batch_size_hint: int = 20,
    ) -> LinearGLMModel:
        Xr = validate_2d_float(X_recent, name="X_recent")
        w = self._window_len(reactive, batch_size_hint, Xr.shape[0])
        l2_eff = max(float(self.config.residual_base_l2) * (1.0 - 0.5 * reactive.changepoint_prob), 0.25)
        return fit_glm_map(
            Xr[-w:],
            np.asarray(y_recent)[-w:],
            self.task_spec,
            l2=l2_eff,
            offset=base_scores_recent[-w:],
        )

    def fit_standalone(
        self,
        X_recent: FloatArray,
        y_recent: np.ndarray,
        reactive: ReactiveCritiquePacket,
        batch_size_hint: int = 20,
    ) -> LinearGLMModel:
        Xr = validate_2d_float(X_recent, name="X_recent")
        w = self._window_len(reactive, batch_size_hint, Xr.shape[0])
        return fit_glm_map(
            Xr[-w:],
            np.asarray(y_recent)[-w:],
            self.task_spec,
            l2=float(self.config.residual_base_l2),
        )

    def predict_delta(
        self,
        residual_model: LinearGLMModel,
        X: FloatArray,
        name: str = "scout_delta",
    ) -> SpecialistOutput:
        scores, ep_var = residual_model.predict(X, temper=False)
        return SpecialistOutput(name=name, scores=scores, epistemic_var=ep_var, is_residual=True)

    def predict_standalone(
        self,
        standalone_model: LinearGLMModel,
        X: FloatArray,
    ) -> SpecialistOutput:
        scores, ep_var = standalone_model.predict(X, temper=True)
        return SpecialistOutput(name="scout", scores=scores, epistemic_var=ep_var)


class MetaArbiter:
    """Builds isolated + structural hybrid candidates and combines via Fixed-Share + KL inertia."""

    task_spec: TaskSpec
    config: TheseusConfig

    def __init__(self, task_spec: TaskSpec, config: TheseusConfig) -> None:
        self.task_spec = task_spec
        self.config = config
        self._weights: dict[str, float] = {}

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    def reset_gate(self) -> None:
        self._weights.clear()

    def _make_cand(
        self,
        name: str,
        scores: FloatArray,
        ep_var: FloatArray,
        components: tuple[str, ...],
        mask: ActionMask | None,
    ) -> HybridCandidate:
        probs = softmax(scores) if self.task_spec.is_classification else None
        sc_m, pr_m = apply_action_mask(scores, probs, mask)
        return HybridCandidate(
            name=name,
            scores=sc_m,
            probs=pr_m,
            epistemic_var=ep_var,
            components=components,
        )

    def build_candidates(
        self,
        X_feat: FloatArray,
        anchor_out: SpecialistOutput,
        regime_out: SpecialistOutput | None,
        anchor_delta: SpecialistOutput | None,
        regime_delta: SpecialistOutput | None,
        scout_standalone: SpecialistOutput | None,
        mask: ActionMask | None = None,
    ) -> list[HybridCandidate]:
        _ = X_feat
        cands = [
            self._make_cand("anchor", anchor_out.scores, anchor_out.epistemic_var, ("anchor",), mask)
        ]
        if regime_out is not None:
            cands.append(
                self._make_cand("regime", regime_out.scores, regime_out.epistemic_var, ("regime",), mask)
            )
        if anchor_delta is not None:
            cands.append(
                self._make_cand(
                    "anchor+delta",
                    anchor_out.scores + anchor_delta.scores,
                    anchor_out.epistemic_var + anchor_delta.epistemic_var,
                    ("anchor", "scout_delta"),
                    mask,
                )
            )
        if regime_out is not None and regime_delta is not None:
            cands.append(
                self._make_cand(
                    "regime+delta",
                    regime_out.scores + regime_delta.scores,
                    regime_out.epistemic_var + regime_delta.epistemic_var,
                    ("regime", "scout_delta"),
                    mask,
                )
            )
        if scout_standalone is not None:
            cands.append(
                self._make_cand(
                    "scout",
                    scout_standalone.scores,
                    scout_standalone.epistemic_var,
                    ("scout",),
                    mask,
                )
            )
        return cands

    def _reconcile_weights(
        self, candidates: list[HybridCandidate], persist: bool = False
    ) -> dict[str, float]:
        m = len(candidates)
        if m == 0:
            return {}
        if not self._weights:
            w_map = {c.name: 1.0 / float(m) for c in candidates}
            if persist:
                self._weights = dict(w_map)
            return w_map
        cur_w = dict(self._weights)
        missing = [c.name for c in candidates if c.name not in cur_w]
        if missing:
            active_names = [c.name for c in candidates if c.name in cur_w]
            s_old = float(sum(cur_w[n] for n in active_names))
            if s_old > 1e-12:
                boot = min(0.025, 0.20 / float(max(len(missing), 1)))
                rem = max(0.0, 1.0 - boot * float(len(missing)))
                w_map = {n: cur_w[n] * rem / s_old for n in active_names}
                for n in missing:
                    w_map[n] = boot
            else:
                w_map = {c.name: 1.0 / float(m) for c in candidates}
        else:
            raw = {c.name: cur_w[c.name] for c in candidates}
            tot = float(sum(raw.values()))
            if tot <= 1e-15:
                w_map = {c.name: 1.0 / float(m) for c in candidates}
            else:
                w_map = {k: v / tot for k, v in raw.items()}
        if persist:
            self._weights = dict(w_map)
        return w_map

    def _aligned_weights(self, candidates: list[HybridCandidate]) -> list[float]:
        w_map = self._reconcile_weights(candidates, persist=False)
        return [w_map[c.name] for c in candidates]

    def combine(
        self,
        candidates: list[HybridCandidate],
        mask: ActionMask | None = None,
    ) -> tuple[FloatArray, FloatArray | None, str]:
        if not candidates:
            raise ValueError("candidates must be non-empty")
        w_list = self._aligned_weights(candidates)
        if self.task_spec.is_classification and self.config.use_prob_mixture:
            ens_probs = sum(
                (
                    w * (c.probs if c.probs is not None else softmax(c.scores))
                    for w, c in zip(w_list, candidates, strict=True)
                ),
                np.zeros_like(candidates[0].scores),
            )
            ens_probs = np.clip(ens_probs, 1e-12, 1.0)
            ens_probs /= np.sum(ens_probs, axis=1, keepdims=True)
            ens_scores = np.log(ens_probs)
            ens_scores, probs = apply_action_mask(ens_scores, ens_probs, mask)
        else:
            ens_scores = sum(
                (w * c.scores for w, c in zip(w_list, candidates, strict=True)),
                np.zeros_like(candidates[0].scores),
            )
            probs = softmax(ens_scores) if self.task_spec.is_classification else None
            ens_scores, probs = apply_action_mask(ens_scores, probs, mask)
        best_idx = int(np.argmax(np.asarray(w_list, dtype=np.float64)))
        return ens_scores, probs, candidates[best_idx].name

    def update(
        self,
        X_feat: FloatArray,
        y: np.ndarray,
        candidates: list[HybridCandidate],
    ) -> dict[str, float]:
        _ = X_feat
        if not candidates:
            return {}
        m = len(candidates)
        w_map = self._reconcile_weights(candidates, persist=True)
        w_prev = np.asarray([w_map[c.name] for c in candidates], dtype=np.float64)
        losses = np.array(
            [
                float(np.mean(per_sample_loss(c.scores, y, self.task_spec, probs=c.probs)))
                for c in candidates
            ],
            dtype=np.float64,
        )
        min_l = float(np.min(losses))
        w_exp = w_prev * np.exp(-float(self.config.fixed_share_eta) * (losses - min_l))
        s_exp = float(np.sum(w_exp))
        if s_exp <= 1e-15 or not math.isfinite(s_exp):
            w_exp = np.full(m, 1.0 / float(m), dtype=np.float64)
        else:
            w_exp /= s_exp

        alpha = float(self.config.fixed_share_alpha)
        w_fs = (1.0 - alpha) * w_exp + alpha / float(m)
        kl = float(self.config.kl_inertia)
        w_new = (1.0 - kl) * w_fs + kl * w_prev
        w_new /= np.sum(w_new)
        self._weights = {c.name: float(w) for c, w in zip(candidates, w_new, strict=True)}
        return self.weights


class DecomposedCritic:
    """Evaluates candidates in paired fashion and routes strictly firewalled critiques."""

    task_spec: TaskSpec
    config: TheseusConfig

    def __init__(self, task_spec: TaskSpec, config: TheseusConfig) -> None:
        self.task_spec = task_spec
        self.config = config
        self._era_baselines: dict[int, float] = {}

    def compute_loo_attributions(
        self,
        y: np.ndarray,
        candidates: list[HybridCandidate],
        weights: dict[str, float],
        ensemble_loss: float,
    ) -> dict[str, float]:
        if len(candidates) <= 1:
            return {c.name: 0.0 for c in candidates}
        w_vec = np.array([weights.get(c.name, 1.0 / float(len(candidates))) for c in candidates], dtype=np.float64)
        w_sum = max(float(np.sum(w_vec)), 1e-15)
        w_vec /= w_sum
        tot_scores = sum((w * c.scores for w, c in zip(w_vec, candidates, strict=True)), np.zeros_like(candidates[0].scores))
        attrs: dict[str, float] = {}
        for idx, c in enumerate(candidates):
            rem = 1.0 - float(w_vec[idx])
            if rem <= 1e-9:
                attrs[c.name] = 0.0
                continue
            loo_scores = (tot_scores - float(w_vec[idx]) * c.scores) / rem
            loo_loss = float(np.mean(per_sample_loss(loo_scores, y, self.task_spec)))
            attrs[c.name] = loo_loss - float(ensemble_loss)
        return attrs

    def build_global_critique(
        self,
        finalized_eras: list[tuple[int, FloatArray, np.ndarray]],
        anchor_model: LinearGLMModel | None,
        reactive_recency_decay: float | None = None,
    ) -> GlobalCritiquePacket:
        era_losses: list[tuple[int, float]] = []
        if anchor_model is not None:
            for eid, Xe, ye in finalized_eras:
                sc, _ = anchor_model.predict(Xe, temper=True)
                era_losses.append((eid, float(np.mean(per_sample_loss(sc, ye, self.task_spec)))))
        return GlobalCritiquePacket(
            num_finalized_eras=len(finalized_eras),
            era_losses=tuple(era_losses),
            era_baseline_losses=tuple((eid, v) for eid, v in sorted(self._era_baselines.items())),
            full_history_calibration_bias=0.0,
            unfirewalled_recency_decay=reactive_recency_decay,
        )

    def has_era_baseline(self, era_id: int) -> bool:
        return era_id in self._era_baselines

    def register_era_baseline(self, era_id: int, baseline_loss: float) -> None:
        self._era_baselines[int(era_id)] = float(baseline_loss)

    def clear_era_baselines(self) -> None:
        self._era_baselines.clear()

    def evaluate_and_build_reactive_critique(
        self,
        ensemble_scores: FloatArray,
        ensemble_probs: FloatArray | None,
        y: np.ndarray,
        candidates: list[HybridCandidate],
        weights: dict[str, float],
        bocpd_state: BOCPDState,
        covariate_shift: float,
        conflict_result: TransferConflictResult,
        active_regime_id: int | None,
    ) -> tuple[float, float | None, ReactiveCritiquePacket]:
        ens_loss = float(
            np.mean(per_sample_loss(ensemble_scores, y, self.task_spec, probs=ensemble_probs))
        )
        if self.task_spec.is_classification and ensemble_probs is not None:
            bs, rel, res, unc = murphy_brier_decomposition(ensemble_probs, y)
            brier: float | None = bs
        else:
            brier, rel, res, unc = None, 0.0, 0.0, 0.0
        loo = self.compute_loo_attributions(y, candidates, weights, ens_loss)
        reactive = ReactiveCritiquePacket(
            changepoint_prob=float(bocpd_state.changepoint_prob),
            expected_run_length=float(bocpd_state.expected_run_length),
            covariate_shift_score=float(covariate_shift),
            transfer_conflict_score=float(conflict_result.conflict_score),
            transfer_conflict_triggered=bool(conflict_result.triggered),
            residual_shrinkage=1.0 - float(bocpd_state.changepoint_prob),
            active_regime_id=active_regime_id,
            brier_reliability=rel,
            brier_resolution=res,
            brier_uncertainty=unc,
            loo_attributions=loo,
        )
        return ens_loss, brier, reactive


class TheseusLoop:
    """Domain-agnostic prequential rapid-adaptation supervised loop (Phase 1A)."""

    task_spec: TaskSpec
    config: TheseusConfig
    constraint_filter: ConstraintFilter | None
    store: HistoricalStore
    bank: RegimeBank
    bocpd: BOCPDMonitor
    cov_shift: CovariateShiftDetector
    conflict_detector: BidirectionalTransferConflict
    anchor_agent: InvariantAnchorAgent
    regime_agent: RegimePoolAgent
    scout_agent: FastResidualScoutAgent
    arbiter: MetaArbiter
    critic: DecomposedCritic

    def __init__(
        self,
        task_spec: TaskSpec,
        config: TheseusConfig | None = None,
        constraint_filter: ConstraintFilter | None = None,
        feature_fn: Callable[[FloatArray], FloatArray] | None = None,
    ) -> None:
        self.task_spec = task_spec
        self.config = config if config is not None else TheseusConfig()
        self.constraint_filter = constraint_filter
        self._feature_fn: Callable[[FloatArray], FloatArray] = (
            feature_fn if feature_fn is not None else (lambda x: x)
        )
        self.store = HistoricalStore(min_era_size=self.config.min_era_size)
        self.bank = RegimeBank(
            task_spec=self.task_spec,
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
        )
        self.anchor_agent = InvariantAnchorAgent(self.task_spec, self.config)
        self.regime_agent = RegimePoolAgent(self.task_spec)
        self.scout_agent = FastResidualScoutAgent(self.task_spec, self.config)
        self.arbiter = MetaArbiter(self.task_spec, self.config)
        self.critic = DecomposedCritic(self.task_spec, self.config)

        self._anchor_model: LinearGLMModel | None = None
        self._scout_anchor_res: LinearGLMModel | None = None
        self._scout_regime_res: LinearGLMModel | None = None
        self._scout_standalone: LinearGLMModel | None = None
        self._last_reactive = ReactiveCritiquePacket(
            changepoint_prob=0.0,
            expected_run_length=0.0,
            covariate_shift_score=0.0,
            transfer_conflict_score=0.0,
            transfer_conflict_triggered=False,
            residual_shrinkage=1.0,
            active_regime_id=None,
            brier_reliability=0.0,
            brier_resolution=0.0,
            brier_uncertainty=0.0,
        )
        self._step = 0
        self._last_spawn_step = -1000
        self._raw_history: list[tuple[FloatArray, np.ndarray, FloatArray]] = []
        self._all_X: list[FloatArray] = []
        self._all_y: list[np.ndarray] = []
        self._global_anchor: LinearGLMModel | None = None
        self._rff_proj: RandomFourierProjection | None = None
        self._rff_global: LinearGLMModel | None = None
        self._rff_recent: LinearGLMModel | None = None
        self._lgbm_booster: Any = None
        self._batch_pool: list[tuple[LinearGLMModel, float]] = []

    def _transform_rff(self, Xf: FloatArray) -> FloatArray | None:
        if self.config.rff_dim <= 0:
            return None
        if self._rff_proj is None:
            self._rff_proj = RandomFourierProjection(
                input_dim=Xf.shape[1],
                rff_dim=self.config.rff_dim,
                gamma=self.config.rff_gamma,
                seed=self.config.seed + 313,
            )
        return np.hstack([Xf, self._rff_proj.transform(Xf)])

    def _predict_nse_candidate(
        self, Xf: FloatArray, mask: ActionMask | None
    ) -> HybridCandidate | None:
        if not (self.config.use_nse_pool and self._batch_pool):
            return None
        k_out = self.task_spec.num_outputs
        n = Xf.shape[0]
        acc = np.zeros((n, k_out), dtype=np.float64)
        tot_w = 0.0
        m = len(self._batch_pool)
        for idx, (mod, err_ema) in enumerate(self._batch_pool):
            age = float(m - 1 - idx)
            sig = 1.0 / (1.0 + math.exp(min(20.0, 0.5 * (age - 5.0))))
            w = sig * max(1e-4, math.log(max(1.0 / max(err_ema, 1e-4), 1.001)))
            if self.task_spec.is_classification:
                acc += w * mod.predict_probs(Xf)
            else:
                sc_m, _ = mod.predict(Xf, temper=True)
                acc += w * sc_m
            tot_w += w
        if tot_w <= 1e-12:
            return None
        if self.task_spec.is_classification:
            probs = np.clip(acc / tot_w, 1e-9, 1.0)
            probs /= np.sum(probs, axis=1, keepdims=True)
            sc = np.log(probs)
        else:
            sc = acc / tot_w
            probs = None
        sc, probs = apply_action_mask(sc, probs, mask)
        return HybridCandidate(
            name="nse_pool",
            scores=sc,
            probs=probs,
            epistemic_var=np.full((n, k_out), 0.05, dtype=np.float64),
            components=("nse_pool",),
        )

    def _predict_lgbm_candidate(
        self, X_raw: FloatArray, n: int, k_out: int, mask: ActionMask | None
    ) -> HybridCandidate | None:
        if not (self.config.use_lgbm_specialist and self._lgbm_booster is not None):
            return None
        raw = np.asarray(self._lgbm_booster.predict(X_raw), dtype=np.float64)
        if self.task_spec.is_classification:
            if k_out == 2:
                p1 = np.clip(raw.ravel(), 1e-5, 1.0 - 1e-5)
                pl = np.column_stack([1.0 - p1, p1])
            else:
                pl = np.clip(raw.reshape(n, k_out), 1e-5, 1.0)
                pl /= np.sum(pl, axis=1, keepdims=True)
            sc = np.log(pl)
            probs: FloatArray | None = pl
        else:
            sc = raw.reshape(n, k_out)
            probs = None
        sc, probs = apply_action_mask(sc, probs, mask)
        return HybridCandidate(
            name="lgbm_nl",
            scores=sc,
            probs=probs,
            epistemic_var=np.full((n, k_out), 0.05, dtype=np.float64),
            components=("lgbm_nl",),
        )

    def transform_features(self, X_raw: FloatArray) -> FloatArray:
        Xr = validate_2d_float(X_raw, name="X_raw", allow_1d=True)
        return validate_2d_float(self._feature_fn(Xr), name="X_feat", allow_1d=False)

    def set_feature_fn(self, feature_fn: Callable[[FloatArray], FloatArray]) -> None:
        self._feature_fn = feature_fn
        self.bank.recompile_all(feature_fn)
        self.cov_shift.reset()
        new_store = HistoricalStore(min_era_size=self.config.min_era_size)
        new_all_X: list[FloatArray] = []
        for Xr, yr, tsr in self._raw_history:
            Xf_r = self.transform_features(Xr)
            new_store.append(Xf_r, yr, tsr)
            new_store.maybe_finalize_era()
            new_all_X.append(Xf_r)
        self.store = new_store
        self._all_X = new_all_X
        self._anchor_model = None
        self._global_anchor = None
        self._rff_proj = None
        self._rff_global = None
        self._rff_recent = None
        self._lgbm_booster = None
        self._batch_pool.clear()
        self._scout_anchor_res = None
        self._scout_regime_res = None
        self._scout_standalone = None
        self.arbiter.reset_gate()
        self.critic.clear_era_baselines()

    def predict_batch(
        self, X_raw: FloatArray
    ) -> tuple[FloatArray, FloatArray | None, list[HybridCandidate], str]:
        Xf = self.transform_features(X_raw)
        n = Xf.shape[0]
        k_out = self.task_spec.num_outputs
        mask: ActionMask | None = None
        if self.constraint_filter is not None:
            mask = ActionMask(self.constraint_filter.get_mask(X_raw, k_out))

        if self._anchor_model is not None:
            anchor_out = self.anchor_agent.predict(self._anchor_model, Xf)
            anchor_untemp, _ = self._anchor_model.predict(Xf, temper=False)
        else:
            anchor_out = SpecialistOutput(
                name="anchor",
                scores=np.zeros((n, k_out), dtype=np.float64),
                epistemic_var=np.ones((n, k_out), dtype=np.float64),
            )
            anchor_untemp = np.zeros((n, k_out), dtype=np.float64)

        active_entry = self.bank.get_active_entry() if self.config.use_regime_pool else None
        regime_out = (
            self.regime_agent.predict(active_entry, Xf, anchor_out)
            if self.config.use_regime_pool
            else None
        )
        regime_untemp = (
            active_entry.model.predict(Xf, temper=False)[0]
            if active_entry is not None
            else anchor_untemp
        )

        def _tempered_combo(
            name: str,
            base_out: SpecialistOutput,
            base_untemp: FloatArray,
            rmod: LinearGLMModel | None,
            comps: tuple[str, ...],
        ) -> HybridCandidate | None:
            if rmod is None:
                return None
            dt, dv = rmod.predict(Xf, temper=True)
            tv = base_out.epistemic_var + dv
            if self.task_spec.is_classification:
                sc = (1.0 / np.sqrt(1.0 + (math.pi / 8.0) * np.maximum(tv, 0.0))) * (
                    base_untemp + dt
                )
            else:
                sc = base_untemp + dt
            return self.arbiter._make_cand(name, sc, tv, comps, mask)

        if self.config.tempered_delta:
            cands: list[HybridCandidate] = [
                self.arbiter._make_cand(
                    "anchor", anchor_out.scores, anchor_out.epistemic_var, ("anchor",), mask
                )
            ]
            if self.config.use_global_anchors:
                if self._global_anchor is not None:
                    sc, var = self._global_anchor.predict(Xf, temper=True)
                    cands.append(self.arbiter._make_cand("global_glm", sc, var, ("global_glm",), mask))
                if self._rff_global is not None or self._rff_recent is not None:
                    Xr_f = self._transform_rff(Xf)
                    if Xr_f is not None:
                        if self._rff_global is not None:
                            sc, var = self._rff_global.predict(Xr_f, temper=True)
                            cands.append(
                                self.arbiter._make_cand("rff_global", sc, var, ("rff_global",), mask)
                            )
                        if self._rff_recent is not None:
                            sc, var = self._rff_recent.predict(Xr_f, temper=True)
                            cands.append(
                                self.arbiter._make_cand("rff_recent", sc, var, ("rff_recent",), mask)
                            )
            if self.config.use_regime_pool and self.config.use_mature_bank_pool and self.bank.mature_entries:
                for ent in self.bank.mature_entries[-6:]:
                    rsc, rvar = ent.model.predict(Xf, temper=True)
                    cands.append(
                        self.arbiter._make_cand(
                            f"reg_{ent.regime_id}", rsc, rvar, (f"reg_{ent.regime_id}",), mask
                        )
                    )
            elif regime_out is not None:
                cands.append(
                    self.arbiter._make_cand(
                        "regime", regime_out.scores, regime_out.epistemic_var, ("regime",), mask
                    )
                )
            if self.config.use_residual:
                ad = _tempered_combo(
                    "anchor+delta",
                    anchor_out,
                    anchor_untemp,
                    self._scout_anchor_res,
                    ("anchor", "scout_delta"),
                )
                if ad is not None:
                    cands.append(ad)
                if regime_out is not None:
                    rd = _tempered_combo(
                        "regime+delta",
                        regime_out,
                        regime_untemp,
                        self._scout_regime_res,
                        ("regime", "scout_delta"),
                    )
                    if rd is not None:
                        cands.append(rd)
                if self._scout_standalone is not None:
                    sc_st = self.scout_agent.predict_standalone(self._scout_standalone, Xf)
                    cands.append(
                        self.arbiter._make_cand(
                            "scout", sc_st.scores, sc_st.epistemic_var, ("scout",), mask
                        )
                    )
        else:
            anchor_delta = (
                self.scout_agent.predict_delta(self._scout_anchor_res, Xf, name="anchor_delta")
                if (self.config.use_residual and self._scout_anchor_res is not None)
                else None
            )
            regime_delta = (
                self.scout_agent.predict_delta(self._scout_regime_res, Xf, name="regime_delta")
                if (self.config.use_residual and self._scout_regime_res is not None)
                else None
            )
            scout_stand = (
                self.scout_agent.predict_standalone(self._scout_standalone, Xf)
                if (self.config.use_residual and self._scout_standalone is not None)
                else None
            )
            cands = self.arbiter.build_candidates(
                Xf, anchor_out, regime_out, anchor_delta, regime_delta, scout_stand, mask=mask
            )

        nse_cand = self._predict_nse_candidate(Xf, mask)
        if nse_cand is not None:
            cands.append(nse_cand)

        lgbm_cand = self._predict_lgbm_candidate(validate_2d_float(X_raw, name="X_raw", allow_1d=True), n, k_out, mask)
        if lgbm_cand is not None:
            cands.append(lgbm_cand)

        scores, probs, selected = self.arbiter.combine(cands, mask=mask)
        return scores, probs, cands, selected

    def update_batch(
        self,
        batch: DataBatch,
        ens_scores: FloatArray,
        ens_probs: FloatArray | None,
        candidates: list[HybridCandidate],
        selected_candidate: str,
    ) -> LoopStepRecord:
        t0 = time.perf_counter()
        if batch.y is None:
            raise ValueError("update_batch requires batch.y")
        Xf = self.transform_features(batch.X)
        y = batch.y
        step = self._step
        self._step += 1

        cov_score = self.cov_shift.score_and_update(Xf)
        batch_loss = float(np.mean(per_sample_loss(ens_scores, y, self.task_spec, probs=ens_probs)))
        cp_state = self.bocpd.update(batch_loss)
        w_new = self.arbiter.update(Xf, y, candidates)

        # Transfer conflict check against active regime
        conflict_res = TransferConflictResult(False, 0.0, 0.0, 0.0)
        active_ent = self.bank.get_active_entry()
        if active_ent is not None and Xf.shape[0] >= 4 and active_ent.X_raw.shape[0] >= 4:
            X_old_f = self.transform_features(active_ent.X_raw)
            m_new = fit_glm_map(Xf, y, self.task_spec, l2=self.config.regime_l2)
            conflict_res = self.conflict_detector.evaluate(
                X_old_f, active_ent.y_raw, Xf, y, active_ent.model, m_new, self.task_spec
            )

        self._raw_history.append((batch.X.copy(), y.copy(), batch.timestamps.copy()))
        self.store.append(Xf, y, batch.timestamps)
        era_finalized = self.store.maybe_finalize_era()

        # RegimeBank management
        if self.config.use_regime_pool:
            if not self.bank.mature_entries:
                self.bank.spawn_regime(batch.X, Xf, y, step=step, immediate_mature=True)
                self._last_spawn_step = step
            else:
                self.bank.step_incubation(batch.X, Xf, y, step=step, X_feat_fn=self.transform_features)
                self.bank.select_active_regime(Xf, y, step=step)
                shift_trig = (
                    cp_state.changepoint_prob >= self.config.bocpd_shift_threshold
                    or conflict_res.triggered
                )
                if shift_trig and (step - self._last_spawn_step) >= self.config.spawn_cooldown_batches:
                    self.bank.spawn_regime(batch.X, Xf, y, step=step, immediate_mature=False)
                    self._last_spawn_step = step
                elif not shift_trig:
                    self.bank.append_to_active(batch.X, self.transform_features, y, step=step)
                self.bank.cull_dormant(step=step)

        # Anchor model update (strictly firewalled when use_firewall=True)
        eras, _ = self.store.get_finalized_eras(
            include_unfinalized_tail=not self.config.use_firewall
        )
        if eras and (self._anchor_model is None or era_finalized or not self.config.use_firewall):
            decay = None if self.config.use_firewall else 0.9
            gcp = self.critic.build_global_critique(eras, self._anchor_model, reactive_recency_decay=decay)
            self._anchor_model = self.anchor_agent.fit(eras, gcp)

        loss_out, brier_out, reactive = self.critic.evaluate_and_build_reactive_critique(
            ens_scores,
            ens_probs,
            y,
            candidates,
            w_new,
            cp_state,
            cov_score,
            conflict_res,
            self.bank.active_regime_id,
        )
        self._last_reactive = reactive

        # Scout updates
        if self.config.use_residual:
            Xf_rec, yr_rec = self.store.get_recent(self.config.recent_window_max)
            if Xf_rec.shape[0] > 0:
                self._scout_standalone = self.scout_agent.fit_standalone(
                    Xf_rec, yr_rec, reactive, batch_size_hint=batch.batch_size
                )
                if self._anchor_model is not None:
                    base_a, _ = self._anchor_model.predict(Xf_rec, temper=True)
                    self._scout_anchor_res = self.scout_agent.fit_residual(
                        Xf_rec, yr_rec, base_a, reactive, batch_size_hint=batch.batch_size
                    )
                cur_act = self.bank.get_active_entry()
                if cur_act is not None:
                    base_r, _ = cur_act.model.predict(Xf_rec, temper=True)
                    self._scout_regime_res = self.scout_agent.fit_residual(
                        Xf_rec, yr_rec, base_r, reactive, batch_size_hint=batch.batch_size
                    )

        steps_seen = self._step
        self._all_X.append(Xf.copy())
        self._all_y.append(y.copy())

        if self.config.use_nse_pool:
            upd: list[tuple[LinearGLMModel, float]] = []
            for mod, err in self._batch_pool:
                if self.task_spec.is_classification:
                    p = mod.predict_probs(Xf)
                    lv = float(
                        np.mean(
                            per_sample_loss(
                                np.log(np.clip(p, 1e-9, 1.0)), y, self.task_spec, probs=p
                            )
                        )
                    )
                else:
                    sc_m, _ = mod.predict(Xf, temper=True)
                    lv = float(np.mean(per_sample_loss(sc_m, y, self.task_spec)))
                upd.append((mod, 0.7 * err + 0.3 * min(lv, 2.0)))
            if Xf.shape[0] >= 4 and (
                not self.task_spec.is_classification or len(np.unique(y)) >= 2
            ):
                upd.append((fit_glm_map(Xf, y, self.task_spec, l2=1.0), 0.25))
            self._batch_pool = upd[-max(1, int(self.config.nse_pool_max_models)) :]

        if self.config.use_global_anchors:
            freq_lin = 2 if steps_seen <= 20 else 5
            if self._global_anchor is None or steps_seen % freq_lin == 0:
                X_g = np.vstack(self._all_X)[-8000:]
                y_g = np.concatenate(self._all_y)[-8000:]
                can_fit = (not self.task_spec.is_classification and X_g.shape[0] >= 4) or (
                    self.task_spec.is_classification and len(np.unique(y_g)) >= 2
                )
                if can_fit:
                    self._global_anchor = fit_glm_map(X_g, y_g, self.task_spec, l2=1.0)
                    if (
                        self.config.rff_dim > 0
                        and X_g.shape[0] >= 40
                        and (
                            self._rff_global is None
                            or steps_seen % max(1, int(self.config.rff_refit_every)) == 0
                        )
                    ):
                        cap = 2500 if self.task_spec.num_outputs <= 3 else 1800
                        step_ss = max(1, X_g.shape[0] // cap)
                        X_ss, y_ss = X_g[::step_ss], y_g[::step_ss]
                        if (not self.task_spec.is_classification) or len(np.unique(y_ss)) >= 2:
                            Xr_ss = self._transform_rff(X_ss)
                            if Xr_ss is not None:
                                self._rff_global = fit_glm_map(Xr_ss, y_ss, self.task_spec, l2=8.0)

            rff_rec_freq = 4 if steps_seen <= 20 else 10
            if (
                self.config.rff_dim > 0
                and (self._rff_recent is None or steps_seen % rff_rec_freq == 0)
            ):
                Xf_rec, yr_rec = self.store.get_recent(max(320, self.config.recent_window_max))
                if Xf_rec.shape[0] >= 30 and (
                    not self.task_spec.is_classification or len(np.unique(yr_rec)) >= 2
                ):
                    Xr_rec = self._transform_rff(Xf_rec)
                    if Xr_rec is not None:
                        n_r = Xr_rec.shape[0]
                        w_rec = np.exp(
                            -np.log(2.0) * np.arange(n_r - 1, -1, -1, dtype=np.float64) / 220.0
                        )
                        self._rff_recent = fit_glm_map(
                            Xr_rec, yr_rec, self.task_spec, l2=6.0, sample_weights=w_rec
                        )

        if (
            self.config.use_lgbm_specialist
            and steps_seen >= 3
            and (
                self._lgbm_booster is None
                or steps_seen % max(1, int(self.config.lgbm_refit_every)) == 0
            )
        ):
            end_i = max(0, len(self._raw_history) - 1)
            if end_i > 0:
                X_tr = np.vstack([h[0] for h in self._raw_history[:end_i]])[-5000:]
                y_raw_tr = np.concatenate([h[1] for h in self._raw_history[:end_i]])[-5000:]
                can_lgb = X_tr.shape[0] >= 60 and (
                    (self.task_spec.is_classification and len(np.unique(y_raw_tr)) >= 2)
                    or (not self.task_spec.is_classification and float(np.var(y_raw_tr)) > 1e-12)
                )
                if can_lgb:
                    k = self.task_spec.num_outputs
                    if self.task_spec.is_classification:
                        y_tr: np.ndarray = y_raw_tr.astype(np.int64)
                        obj = "binary" if k == 2 else "multiclass"
                    else:
                        y_tr = y_raw_tr.astype(np.float64)
                        obj = "regression"
                    params: dict[str, Any] = {
                        "objective": obj,
                        "num_leaves": 25,
                        "max_depth": 6,
                        "learning_rate": 0.08,
                        "min_data_in_leaf": 15,
                        "seed": self.config.seed + 515,
                        "num_threads": 1,
                        "verbose": -1,
                    }
                    if self.task_spec.is_classification and k > 2:
                        params["num_class"] = k
                    n_tr = X_tr.shape[0]
                    w_tr = np.exp(
                        -np.log(2.0) * np.arange(n_tr - 1, -1, -1, dtype=np.float64) / 1000.0
                    )
                    ds = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, free_raw_data=True)
                    self._lgbm_booster = lgb.train(params, ds, num_boost_round=45)

        acc: float | None = (
            classification_accuracy(ens_probs, y)
            if (self.task_spec.is_classification and ens_probs is not None)
            else None
        )
        warm_ms = (time.perf_counter() - t0) * 1000.0
        return LoopStepRecord(
            step=step,
            batch_size=batch.batch_size,
            selected_candidate=selected_candidate,
            candidate_weights=w_new,
            loss=loss_out,
            accuracy=acc,
            brier_score=brier_out,
            brier_reliability=reactive.brier_reliability,
            brier_resolution=reactive.brier_resolution,
            brier_uncertainty=reactive.brier_uncertainty,
            changepoint_prob=reactive.changepoint_prob,
            expected_run_length=reactive.expected_run_length,
            covariate_shift=reactive.covariate_shift_score,
            transfer_conflict=reactive.transfer_conflict_score,
            active_regime_id=self.bank.active_regime_id,
            num_mature_regimes=len(self.bank.mature_entries),
            num_incubating_regimes=len(self.bank.incubating_entries),
            hot_latency_ms=0.0,
            warm_latency_ms=warm_ms,
            loo_attributions=reactive.loo_attributions,
        )

    def run_stream(
        self, batches: Iterable[DataBatch], label_delay_batches: int = 0
    ) -> list[LoopStepRecord]:
        delay = max(0, int(label_delay_batches))
        records: list[LoopStepRecord] = []
        if delay == 0:
            for batch in batches:
                t0 = time.perf_counter()
                scores, probs, cands, sel = self.predict_batch(batch.X)
                hot_ms = (time.perf_counter() - t0) * 1000.0
                rec = self.update_batch(batch, scores, probs, cands, sel)
                records.append(
                    LoopStepRecord(
                        step=rec.step,
                        batch_size=rec.batch_size,
                        selected_candidate=rec.selected_candidate,
                        candidate_weights=rec.candidate_weights,
                        loss=rec.loss,
                        accuracy=rec.accuracy,
                        brier_score=rec.brier_score,
                        brier_reliability=rec.brier_reliability,
                        brier_resolution=rec.brier_resolution,
                        brier_uncertainty=rec.brier_uncertainty,
                        changepoint_prob=rec.changepoint_prob,
                        expected_run_length=rec.expected_run_length,
                        covariate_shift=rec.covariate_shift,
                        transfer_conflict=rec.transfer_conflict,
                        active_regime_id=rec.active_regime_id,
                        num_mature_regimes=rec.num_mature_regimes,
                        num_incubating_regimes=rec.num_incubating_regimes,
                        hot_latency_ms=hot_ms,
                        warm_latency_ms=rec.warm_latency_ms,
                        loo_attributions=rec.loo_attributions,
                    )
                )
            return records

        pending: deque[
            tuple[
                int,
                DataBatch,
                FloatArray,
                FloatArray | None,
                list[HybridCandidate],
                str,
                float,
                float,
                float | None,
            ]
        ] = deque()
        for idx, batch in enumerate(batches):
            t0 = time.perf_counter()
            scores, probs, cands, sel = self.predict_batch(batch.X)
            hot_ms = (time.perf_counter() - t0) * 1000.0
            if batch.y is None:
                raise ValueError("run_stream requires batch.y")
            step_loss = float(np.mean(per_sample_loss(scores, batch.y, self.task_spec, probs=probs)))
            step_acc = (
                classification_accuracy(probs, batch.y)
                if (self.task_spec.is_classification and probs is not None)
                else None
            )
            pending.append((idx, batch, scores, probs, cands, sel, hot_ms, step_loss, step_acc))
            while pending and (idx - pending[0][0]) >= delay:
                q_step, qb, qs, qp, qc, qsel, qhot, qloss, qacc = pending.popleft()
                rec = self.update_batch(qb, qs, qp, qc, qsel)
                records.append(
                    LoopStepRecord(
                        step=q_step,
                        batch_size=rec.batch_size,
                        selected_candidate=qsel,
                        candidate_weights=rec.candidate_weights,
                        loss=qloss,
                        accuracy=qacc,
                        brier_score=rec.brier_score,
                        brier_reliability=rec.brier_reliability,
                        brier_resolution=rec.brier_resolution,
                        brier_uncertainty=rec.brier_uncertainty,
                        changepoint_prob=rec.changepoint_prob,
                        expected_run_length=rec.expected_run_length,
                        covariate_shift=rec.covariate_shift,
                        transfer_conflict=rec.transfer_conflict,
                        active_regime_id=rec.active_regime_id,
                        num_mature_regimes=rec.num_mature_regimes,
                        num_incubating_regimes=rec.num_incubating_regimes,
                        hot_latency_ms=qhot,
                        warm_latency_ms=rec.warm_latency_ms,
                        loo_attributions=rec.loo_attributions,
                    )
                )
        while pending:
            q_step, qb, qs, qp, qc, qsel, qhot, qloss, qacc = pending.popleft()
            rec = self.update_batch(qb, qs, qp, qc, qsel)
            records.append(
                LoopStepRecord(
                    step=q_step,
                    batch_size=rec.batch_size,
                    selected_candidate=qsel,
                    candidate_weights=rec.candidate_weights,
                    loss=qloss,
                    accuracy=qacc,
                    brier_score=rec.brier_score,
                    brier_reliability=rec.brier_reliability,
                    brier_resolution=rec.brier_resolution,
                    brier_uncertainty=rec.brier_uncertainty,
                    changepoint_prob=rec.changepoint_prob,
                    expected_run_length=rec.expected_run_length,
                    covariate_shift=rec.covariate_shift,
                    transfer_conflict=rec.transfer_conflict,
                    active_regime_id=rec.active_regime_id,
                    num_mature_regimes=rec.num_mature_regimes,
                    num_incubating_regimes=rec.num_incubating_regimes,
                    hot_latency_ms=qhot,
                    warm_latency_ms=rec.warm_latency_ms,
                    loo_attributions=rec.loo_attributions,
                )
            )
        return records
