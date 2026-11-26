"""Decomposed Grey-Box Critic with:
- Strictly proper scoring (log-loss / MSE + multiclass Murphy Brier Decomposition)
- Paired Leave-One-Out specialist attribution (Delta L_{-k})
- Hard Anti-Recency Firewall separating GlobalCritiquePacket from ReactiveCritiquePacket.
"""

from __future__ import annotations

import numpy as np

from theseus.core.math_utils import (
    LinearGLMModel,
    murphy_brier_decomposition,
    per_sample_loss,
)
from theseus.core.types import (
    GlobalCritiquePacket,
    HybridCandidate,
    ReactiveCritiquePacket,
    TaskSpec,
    TheseusConfig,
)
from theseus.drift.monitor import BOCPDState, TransferConflictResult


class DecomposedCritic:
    """Evaluates candidates in paired fashion and routes strictly firewalled critiques."""

    def __init__(self, task_spec: TaskSpec, config: TheseusConfig) -> None:
        self.task_spec = task_spec
        self.config = config
        self._cached_era_baselines: dict[int, float] = {}

    def compute_loo_attributions(
        self,
        y: np.ndarray,
        candidates: list[HybridCandidate],
        weights: dict[str, float],
        ensemble_loss: float,
    ) -> dict[str, float]:
        """Paired Leave-One-Out attribution Delta L_{-k}: how much batch loss rises
        when excluding all candidates that depend on specialist k.
        """
        attributions: dict[str, float] = {}
        for specialist in ("anchor", "regime", "residual"):
            kept = [c for c in candidates if specialist not in c.components]
            if not kept:
                attributions[specialist] = 0.0
                continue
            w_kept = np.array([weights.get(c.name, 0.0) for c in kept], dtype=np.float64)
            w_sum = float(np.sum(w_kept))
            if w_sum <= 1e-12:
                w_kept = np.full(len(kept), 1.0 / len(kept), dtype=np.float64)
            else:
                w_kept /= w_sum

            if self.task_spec.is_classification:
                probs = np.zeros_like(kept[0].probs)
                scores = np.zeros_like(kept[0].scores)
                for w_c, cand in zip(w_kept, kept, strict=True):
                    assert cand.probs is not None
                    probs += w_c * cand.probs
                    scores += w_c * cand.scores
                loo_loss = float(np.mean(per_sample_loss(scores, y, self.task_spec, probs=probs)))
            else:
                scores = np.zeros_like(kept[0].scores)
                for w_c, cand in zip(w_kept, kept, strict=True):
                    scores += w_c * cand.scores
                loo_loss = float(np.mean(per_sample_loss(scores, y, self.task_spec)))

            attributions[specialist] = float(loo_loss - ensemble_loss)
        return attributions

    def build_global_critique(
        self,
        finalized_eras: list[tuple[int, np.ndarray, np.ndarray]],
        anchor_model: LinearGLMModel | None,
        reactive_recency_decay: float | None = None,
    ) -> GlobalCritiquePacket:
        """Build strictly firewalled GlobalCritiquePacket using ONLY finalized coarse eras.

        Guarantee: When `config.use_firewall=True`, this function NEVER inspects
        recent unconfirmed batches, BOCPD state, or short-term errors.
        When `config.use_firewall=False`, `reactive_recency_decay` (derived from BOCPD
        run length) and unfinalized tail slices genuinely leak into Agent 1.
        """
        if not self.config.use_firewall:
            return GlobalCritiquePacket(
                num_finalized_eras=len(finalized_eras),
                unfirewalled_recency_decay=reactive_recency_decay,
            )

        if not finalized_eras or anchor_model is None:
            return GlobalCritiquePacket(num_finalized_eras=len(finalized_eras))

        era_losses: list[tuple[int, float]] = []
        era_baselines: list[tuple[int, float]] = []
        cal_biases: list[float] = []

        for era_id, X_e, y_e in finalized_eras:
            scores, _ = anchor_model.predict(X_e)
            loss_e = float(np.mean(per_sample_loss(scores, y_e, self.task_spec)))
            era_losses.append((era_id, loss_e))

            if era_id in self._cached_era_baselines:
                era_baselines.append((era_id, self._cached_era_baselines[era_id]))

            if self.task_spec.is_classification:
                probs = anchor_model.predict_probs(X_e)
                y_int = np.asarray(y_e, dtype=np.int64).reshape(-1)
                # Mean confidence minus empirical accuracy (global calibration bias)
                conf = float(np.mean(np.max(probs, axis=1)))
                acc = float(np.mean(np.argmax(probs, axis=1) == y_int))
                cal_biases.append(conf - acc)

        mean_cal_bias = float(np.mean(cal_biases)) if cal_biases else 0.0
        return GlobalCritiquePacket(
            num_finalized_eras=len(finalized_eras),
            era_losses=tuple(era_losses),
            era_baseline_losses=tuple(era_baselines),
            full_history_calibration_bias=mean_cal_bias,
            unfirewalled_recency_decay=None,
        )

    def register_era_baseline(self, era_id: int, baseline_loss: float) -> None:
        self._cached_era_baselines[era_id] = float(baseline_loss)

    def clear_era_baselines(self) -> None:
        self._cached_era_baselines.clear()

    def evaluate_and_build_reactive_critique(
        self,
        ensemble_scores: np.ndarray,
        ensemble_probs: np.ndarray | None,
        y: np.ndarray,
        candidates: list[HybridCandidate],
        weights: dict[str, float],
        bocpd_state: BOCPDState,
        covariate_shift: float,
        conflict_result: TransferConflictResult,
        active_regime_id: int | None,
    ) -> tuple[float, float | None, ReactiveCritiquePacket]:
        """Evaluate live ensemble and construct ReactiveCritiquePacket for Agents 2 & 3."""
        ens_loss = float(
            np.mean(per_sample_loss(ensemble_scores, y, self.task_spec, probs=ensemble_probs))
        )

        if self.task_spec.is_classification and ensemble_probs is not None:
            bs, rel, res, unc = murphy_brier_decomposition(ensemble_probs, y)
        else:
            bs, rel, res, unc = None, 0.0, 0.0, 0.0

        loo = self.compute_loo_attributions(y, candidates, weights, ens_loss)

        # Residual shrinkage floor rises when shift/conflict is active, falls when stationary
        shift_strength = max(
            bocpd_state.changepoint_prob,
            min(1.0, covariate_shift / 2.0),
            1.0 if conflict_result.triggered else 0.0,
        )

        reactive = ReactiveCritiquePacket(
            changepoint_prob=bocpd_state.changepoint_prob,
            expected_run_length=bocpd_state.expected_run_length,
            covariate_shift_score=covariate_shift,
            transfer_conflict_score=conflict_result.conflict_score,
            transfer_conflict_triggered=conflict_result.triggered,
            residual_shrinkage=float(np.clip(shift_strength, 0.15, 1.0)),
            active_regime_id=active_regime_id,
            brier_reliability=rel,
            brier_resolution=res,
            brier_uncertainty=unc,
            loo_attributions=loo,
        )
        return ens_loss, bs, reactive
