"""Three stateless Phase 1A specialists enforcing zero hidden cross-loop state:
1. InvariantAnchorAgent (Convex GroupDRO / baseline-adjusted V-REx over immutable coarse eras)
2. RegimePoolAgent (Stateless wrapper around RegimeBank's active Laplace-Fisher specialist)
3. FastResidualScoutAgent (Dynamic-base logit/offset residual on BOCPD-weighted recent slice)
"""

from __future__ import annotations

import numpy as np

from theseus.core.math_utils import LinearGLMModel, fit_glm_map, per_sample_loss
from theseus.core.memory import RegimeEntry
from theseus.core.types import (
    GlobalCritiquePacket,
    ReactiveCritiquePacket,
    SpecialistOutput,
    TaskSpec,
    TheseusConfig,
)


class InvariantAnchorAgent:
    """Agent 1: Strictly stateless cross-regime invariant learner.

    All behavior is a pure function of `(eras, critique, task_spec, config)`.
    """

    def __init__(self, task_spec: TaskSpec, config: TheseusConfig) -> None:
        self.task_spec = task_spec
        self.config = config

    def fit(
        self,
        eras: list[tuple[int, np.ndarray, np.ndarray]],
        critique: GlobalCritiquePacket,
    ) -> LinearGLMModel:
        """Fit a fresh stateless Anchor model over finalized coarse eras."""
        if not eras:
            raise ValueError("InvariantAnchorAgent.fit requires at least one era")

        # Subsample evenly across eras if total rows exceed max_anchor_rows (deterministic stride)
        trimmed_eras: list[tuple[int, np.ndarray, np.ndarray]] = []
        per_era_cap = max(self.config.min_era_size, self.config.max_anchor_rows // len(eras))
        for era_id, X_e, y_e in eras:
            if X_e.shape[0] > per_era_cap:
                idx = np.linspace(0, X_e.shape[0] - 1, per_era_cap, dtype=np.int64)
                trimmed_eras.append((era_id, X_e[idx], y_e[idx]))
            else:
                trimmed_eras.append((era_id, X_e, y_e))

        X_all = np.vstack([e[1] for e in trimmed_eras])
        y_all = np.concatenate([e[2] for e in trimmed_eras], axis=0)
        n_total = X_all.shape[0]

        # Ablation: firewall disabled leaks recent tail + recency weighting directly into Agent 1
        if critique.unfirewalled_recency_decay is not None:
            decay = float(critique.unfirewalled_recency_decay)
            ages = np.arange(n_total - 1, -1, -1, dtype=np.float64)
            w_rec = np.exp(-decay * ages)
            w_rec *= n_total / max(float(np.sum(w_rec)), 1e-12)
            return fit_glm_map(
                X_all,
                y_all,
                self.task_spec,
                l2=self.config.anchor_l2,
                sample_weights=w_rec,
            )

        if len(trimmed_eras) < 2 or (not self.config.use_groupdro and not self.config.use_vrex):
            return fit_glm_map(X_all, y_all, self.task_spec, l2=self.config.anchor_l2)

        baseline_map = dict(critique.era_baseline_losses)
        era_baselines: list[float] = []
        for era_id, X_e, y_e in trimmed_eras:
            if era_id in baseline_map:
                era_baselines.append(baseline_map[era_id])
            else:
                m_e = fit_glm_map(X_e, y_e, self.task_spec, l2=self.config.anchor_l2)
                s_e, _ = m_e.predict(X_e)
                era_baselines.append(float(np.mean(per_sample_loss(s_e, y_e, self.task_spec))))

        n_eras = len(trimmed_eras)
        era_slices: list[tuple[int, int]] = []
        cursor = 0
        for _, X_e, _ in trimmed_eras:
            era_slices.append((cursor, cursor + X_e.shape[0]))
            cursor += X_e.shape[0]

        q = np.full(n_eras, 1.0 / n_eras, dtype=np.float64)
        q_accum = np.zeros(n_eras, dtype=np.float64)
        model: LinearGLMModel | None = None
        steps = max(int(self.config.groupdro_steps), 1)

        for step_i in range(steps):
            q_accum += q
            sample_w = np.empty(n_total, dtype=np.float64)
            for idx_e, (s, e) in enumerate(era_slices):
                cnt = max(e - s, 1)
                sample_w[s:e] = q[idx_e] * (n_total / cnt)

            model = fit_glm_map(
                X_all,
                y_all,
                self.task_spec,
                l2=self.config.anchor_l2,
                sample_weights=sample_w,
            )

            # Skip wasted final q-update on last iteration
            if step_i == steps - 1:
                break

            excess = np.empty(n_eras, dtype=np.float64)
            for idx_e, (_, X_e, y_e) in enumerate(trimmed_eras):
                sc_e, _ = model.predict(X_e)
                loss_e = float(np.mean(per_sample_loss(sc_e, y_e, self.task_spec)))
                excess[idx_e] = max(loss_e - era_baselines[idx_e], 0.0)

            if self.config.use_vrex and not self.config.use_groupdro:
                mean_ex = float(np.mean(excess))
                raw_q = (1.0 / n_eras) + self.config.vrex_beta * np.maximum(excess - mean_ex, 0.0)
                q = raw_q / max(float(np.sum(raw_q)), 1e-12)
            else:
                logits = np.log(np.maximum(q, 1e-12)) + self.config.groupdro_eta * excess
                logits -= np.max(logits)
                q = np.exp(logits)
                q /= float(np.sum(q))

        # Final stabilized fit using iterate-averaged era weights (eliminates GroupDRO oscillation)
        if steps >= 2:
            q_avg = q_accum / float(np.sum(q_accum))
            sample_w = np.empty(n_total, dtype=np.float64)
            for idx_e, (s, e) in enumerate(era_slices):
                cnt = max(e - s, 1)
                sample_w[s:e] = q_avg[idx_e] * (n_total / cnt)
            model = fit_glm_map(
                X_all,
                y_all,
                self.task_spec,
                l2=self.config.anchor_l2,
                sample_weights=sample_w,
            )

        assert model is not None
        return model

    def predict(self, model: LinearGLMModel, X: np.ndarray) -> SpecialistOutput:
        scores, var = model.predict(X)
        return SpecialistOutput(
            name="anchor",
            scores=scores,
            epistemic_var=var,
            is_residual=False,
        )


class RegimePoolAgent:
    """Agent 2: Stateless predictor delegating to the active RegimeBank specialist."""

    def __init__(self, task_spec: TaskSpec) -> None:
        self.task_spec = task_spec

    def predict(
        self,
        active_entry: RegimeEntry | None,
        X: np.ndarray,
        fallback_output: SpecialistOutput,
    ) -> SpecialistOutput:
        if active_entry is None:
            return SpecialistOutput(
                name="regime",
                scores=fallback_output.scores.copy(),
                epistemic_var=fallback_output.epistemic_var * 2.0,
                is_residual=False,
                metadata={"regime_id": None, "fallback": True},
            )
        scores, var = active_entry.model.predict(X)
        return SpecialistOutput(
            name="regime",
            scores=scores,
            epistemic_var=var,
            is_residual=False,
            metadata={"regime_id": active_entry.regime_id, "fallback": False},
        )


class FastResidualScoutAgent:
    """Agent 3: Strictly stateless dynamic-base logit/offset residual specialist.

    NEVER stores historical residuals — always fits fresh offsets relative to the
    current frozen base scores on the BOCPD-weighted ultra-recent slice.
    """

    def __init__(self, task_spec: TaskSpec, config: TheseusConfig) -> None:
        self.task_spec = task_spec
        self.config = config

    def _compute_recency_weights(
        self,
        n_rows: int,
        reactive: ReactiveCritiquePacket,
        batch_size_hint: int,
    ) -> tuple[np.ndarray, float]:
        """Compute BOCPD-informed exponential slice weights and adaptive shrinkage L2."""
        # Expected run length in samples
        eff_span = max(
            float(self.config.recent_window_min),
            min(
                float(self.config.recent_window_max),
                reactive.expected_run_length * max(float(batch_size_hint), 1.0),
            ),
        )
        ages = np.arange(n_rows - 1, -1, -1, dtype=np.float64)
        # Half-life proportional to BOCPD expected run length
        decay = np.log(2.0) / max(eff_span * 0.5, 5.0)
        weights = np.exp(-decay * ages)
        weights *= n_rows / max(float(np.sum(weights)), 1e-12)

        # Relax ridge shrinkage when shift signal is strong; tighten toward delta -> 0 when calm
        shift_signal = max(
            float(reactive.changepoint_prob),
            min(1.0, float(reactive.covariate_shift_score) / 2.0),
            float(reactive.residual_shrinkage),
        )
        shift_clamped = float(np.clip(shift_signal, 0.15, 1.0))
        adaptive_l2 = float(self.config.residual_base_l2) / shift_clamped
        return weights, adaptive_l2

    def fit_residual(
        self,
        X_recent: np.ndarray,
        y_recent: np.ndarray,
        base_scores_recent: np.ndarray,
        reactive: ReactiveCritiquePacket,
        batch_size_hint: int = 20,
    ) -> LinearGLMModel:
        """Fit a fresh logit/offset residual head relative to `base_scores_recent`."""
        n_rows = X_recent.shape[0]
        weights, adaptive_l2 = self._compute_recency_weights(n_rows, reactive, batch_size_hint)
        return fit_glm_map(
            X_recent,
            y_recent,
            self.task_spec,
            l2=adaptive_l2,
            sample_weights=weights,
            offset=base_scores_recent,
        )

    def fit_standalone(
        self,
        X_recent: np.ndarray,
        y_recent: np.ndarray,
        reactive: ReactiveCritiquePacket,
        batch_size_hint: int = 20,
    ) -> LinearGLMModel:
        """Fit a standalone reactive head (offset=None) on the BOCPD-weighted recent slice."""
        n_rows = X_recent.shape[0]
        weights, adaptive_l2 = self._compute_recency_weights(n_rows, reactive, batch_size_hint)
        return fit_glm_map(
            X_recent,
            y_recent,
            self.task_spec,
            l2=max(adaptive_l2 * 0.35, 0.25),
            sample_weights=weights,
            offset=None,
        )

    def predict_delta(
        self,
        residual_model: LinearGLMModel,
        X: np.ndarray,
        name: str = "scout_delta",
    ) -> SpecialistOutput:
        """Predict raw logit/score offset delta (untempered before addition to base scores)."""
        delta_scores, delta_var = residual_model.predict(X, offset=None, temper=False)
        return SpecialistOutput(
            name=name,
            scores=delta_scores,
            epistemic_var=delta_var,
            is_residual=True,
        )

    def predict_standalone(
        self,
        standalone_model: LinearGLMModel,
        X: np.ndarray,
    ) -> SpecialistOutput:
        scores, var = standalone_model.predict(X, offset=None)
        return SpecialistOutput(
            name="scout_standalone",
            scores=scores,
            epistemic_var=var,
            is_residual=False,
        )
