"""Meta-Arbiter & Structural Hybridizer:
- Evaluates isolated specialists (anchor, regime, scout_standalone) AND structural hybrids
  (anchor+residual, regime+residual, precision_blend, contextual_gate)
- Updates weights via Fixed-Share + Smooth KL Switching Inertia (no zeroed propensities!)
- Enforces domain-agnostic external ActionMask guardrails.
"""

from __future__ import annotations

import numpy as np

from theseus.core.math_utils import LinearGLMModel, fit_glm_map, per_sample_loss, softmax
from theseus.core.types import (
    ActionMask,
    HybridCandidate,
    SpecialistOutput,
    TaskSpec,
    TheseusConfig,
    apply_action_mask,
)


class MetaArbiter:
    """Builds structural hybrid candidates and combines them with Fixed-Share + KL inertia."""

    def __init__(self, task_spec: TaskSpec, config: TheseusConfig) -> None:
        self.task_spec = task_spec
        self.config = config
        self._weights: dict[str, float] = {}
        # Lightweight online contextual gate deciding per-context between anchor & reactive
        self._gate_X_buf: list[np.ndarray] = []
        self._gate_y_buf: list[np.ndarray] = []
        self._gate_model: LinearGLMModel | None = None
        self._gate_task = TaskSpec(task_type="binary", num_outputs=2)

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    def reset_gate(self) -> None:
        """Reset contextual gate buffers cleanly on feature-dimension change."""
        self._gate_X_buf = []
        self._gate_y_buf = []
        self._gate_model = None

    def _to_candidate(
        self,
        name: str,
        scores: np.ndarray,
        epistemic_var: np.ndarray,
        components: tuple[str, ...],
        mask: ActionMask | None,
    ) -> HybridCandidate:
        probs = softmax(scores) if self.task_spec.is_classification else None
        m_scores, m_probs = apply_action_mask(scores, probs, mask)
        return HybridCandidate(
            name=name,
            scores=m_scores,
            probs=m_probs,
            epistemic_var=epistemic_var,
            components=components,
        )

    def build_candidates(
        self,
        X_feat: np.ndarray,
        anchor_out: SpecialistOutput,
        regime_out: SpecialistOutput | None,
        anchor_delta: SpecialistOutput | None,
        regime_delta: SpecialistOutput | None,
        scout_standalone: SpecialistOutput | None,
        mask: ActionMask | None = None,
    ) -> list[HybridCandidate]:
        """Construct the isolated + structural hybrid candidate pool."""
        candidates: list[HybridCandidate] = []

        # 1. Isolated Anchor
        candidates.append(
            self._to_candidate(
                "anchor_only",
                anchor_out.scores,
                anchor_out.epistemic_var,
                ("anchor",),
                mask,
            )
        )

        # 2. Isolated Regime Specialist
        if self.config.use_regime_pool and regime_out is not None:
            candidates.append(
                self._to_candidate(
                    "regime_only",
                    regime_out.scores,
                    regime_out.epistemic_var,
                    ("regime",),
                    mask,
                )
            )

        # 3. Isolated Standalone Fast Scout
        if self.config.use_residual and scout_standalone is not None:
            candidates.append(
                self._to_candidate(
                    "scout_standalone",
                    scout_standalone.scores,
                    scout_standalone.epistemic_var,
                    ("residual",),
                    mask,
                )
            )

        # 4. Structural Residual Hybrid: Anchor + Dynamic Logit/Score Residual
        if self.config.use_residual and anchor_delta is not None:
            candidates.append(
                self._to_candidate(
                    "anchor_plus_residual",
                    anchor_out.scores + anchor_delta.scores,
                    anchor_out.epistemic_var + anchor_delta.epistemic_var,
                    ("anchor", "residual"),
                    mask,
                )
            )

        # 5. Structural Residual Hybrid: Regime + Dynamic Logit/Score Residual
        reactive_scores = anchor_out.scores
        reactive_var = anchor_out.epistemic_var
        if self.config.use_regime_pool and regime_out is not None:
            if self.config.use_residual and regime_delta is not None:
                reactive_scores = regime_out.scores + regime_delta.scores
                reactive_var = regime_out.epistemic_var + regime_delta.epistemic_var
                candidates.append(
                    self._to_candidate(
                        "regime_plus_residual",
                        reactive_scores,
                        reactive_var,
                        ("regime", "residual"),
                        mask,
                    )
                )
            else:
                reactive_scores = regime_out.scores
                reactive_var = regime_out.epistemic_var

            # 6. Precision-Weighted (Inverse Epistemic Variance) Blend of Anchor & Regime
            prec_a = 1.0 / np.maximum(anchor_out.epistemic_var, 1e-6)
            prec_r = 1.0 / np.maximum(regime_out.epistemic_var, 1e-6)
            blend_scores = (prec_a * anchor_out.scores + prec_r * regime_out.scores) / (
                prec_a + prec_r
            )
            blend_var = 1.0 / (prec_a + prec_r)
            candidates.append(
                self._to_candidate(
                    "precision_blend",
                    blend_scores,
                    blend_var,
                    ("anchor", "regime"),
                    mask,
                )
            )
        elif self.config.use_residual and anchor_delta is not None:
            reactive_scores = anchor_out.scores + anchor_delta.scores
            reactive_var = anchor_out.epistemic_var + anchor_delta.epistemic_var

        # 7. Contextual Gate Hybrid: per-context g(x_t) choosing Anchor vs. Reactive
        if self.config.use_contextual_gate and (
            self.config.use_regime_pool or self.config.use_residual
        ):
            if self._gate_model is not None and self._gate_model.weights.shape[0] == X_feat.shape[1]:
                g_probs = self._gate_model.predict_probs(X_feat)
                g_reactive = g_probs[:, 1:2]  # shape (N, 1)
            else:
                g_reactive = np.full((X_feat.shape[0], 1), 0.5, dtype=np.float64)
            gate_scores = (1.0 - g_reactive) * anchor_out.scores + g_reactive * reactive_scores
            gate_var = (1.0 - g_reactive) * anchor_out.epistemic_var + g_reactive * reactive_var
            gate_components = tuple(
                sorted(
                    {"anchor"}
                    | ({"regime"} if self.config.use_regime_pool else set())
                    | ({"residual"} if self.config.use_residual else set())
                )
            )
            candidates.append(
                self._to_candidate(
                    "contextual_gate",
                    gate_scores,
                    gate_var,
                    gate_components,
                    mask,
                )
            )

        self._sync_weight_keys([c.name for c in candidates])
        return candidates

    def _sync_weight_keys(self, names: list[str]) -> None:
        if not self._weights or set(self._weights.keys()) != set(names):
            # Preserve existing relative weights for surviving keys, seed newcomers uniformly
            prev_total = sum(self._weights.get(k, 0.0) for k in names)
            if prev_total <= 1e-12:
                u = 1.0 / max(len(names), 1)
                self._weights = {k: u for k in names}
            else:
                new_w: dict[str, float] = {}
                floor = 1.0 / max(len(names), 1)
                for k in names:
                    new_w[k] = self._weights.get(k, floor * 0.5)
                s = sum(new_w.values())
                self._weights = {k: v / s for k, v in new_w.items()}

    def combine(
        self,
        candidates: list[HybridCandidate],
        mask: ActionMask | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, str]:
        """Produce the live ensemble prediction weighted by Fixed-Share weights."""
        names = [c.name for c in candidates]
        self._sync_weight_keys(names)
        w_vec = np.array([self._weights[n] for n in names], dtype=np.float64)
        w_vec /= float(np.sum(w_vec))

        selected_name = names[int(np.argmax(w_vec))]

        if self.task_spec.is_classification:
            # Convex probability mixture (strictly proper & never exits simplex)
            probs = np.zeros_like(candidates[0].probs)
            scores = np.zeros_like(candidates[0].scores)
            for w_c, cand in zip(w_vec, candidates, strict=True):
                assert cand.probs is not None
                probs += w_c * cand.probs
                scores += w_c * cand.scores
            m_scores, m_probs = apply_action_mask(scores, probs, mask)
            return m_scores, m_probs, selected_name

        scores = np.zeros_like(candidates[0].scores)
        for w_c, cand in zip(w_vec, candidates, strict=True):
            scores += w_c * cand.scores
        m_scores, _ = apply_action_mask(scores, None, mask)
        return m_scores, None, selected_name

    def update(
        self,
        X_feat: np.ndarray,
        y: np.ndarray,
        candidates: list[HybridCandidate],
    ) -> dict[str, float]:
        """Update Fixed-Share weights with Smooth KL Switching Inertia and refit contextual gate."""
        names = [c.name for c in candidates]
        self._sync_weight_keys(names)

        cand_losses: dict[str, float] = {}
        loss_vec = np.empty(len(candidates), dtype=np.float64)
        for i, cand in enumerate(candidates):
            losses_i = per_sample_loss(cand.scores, y, self.task_spec, probs=cand.probs)
            mean_l = float(np.mean(losses_i))
            cand_losses[cand.name] = mean_l
            loss_vec[i] = mean_l

        # 1. Multiplicative Weights / Hedge step
        w_prev = np.array([self._weights[n] for n in names], dtype=np.float64)
        w_prev = np.maximum(w_prev, 1e-12)
        w_prev /= float(np.sum(w_prev))

        shifted_loss = loss_vec - float(np.min(loss_vec))
        w_exp = w_prev * np.exp(-self.config.fixed_share_eta * shifted_loss)
        w_exp /= max(float(np.sum(w_exp)), 1e-15)

        # 2. Fixed-Share mixing (prevents permanent weight starvation after long stable eras)
        alpha = float(np.clip(self.config.fixed_share_alpha, 0.0, 0.5))
        w_fs = (1.0 - alpha) * w_exp + alpha / len(names)

        # 3. Smooth KL switching inertia in log-space (damps noisy whipsaw without zeroing weights)
        rho = float(np.clip(self.config.kl_inertia, 0.0, 0.9))
        log_w = (1.0 - rho) * np.log(np.maximum(w_fs, 1e-12)) + rho * np.log(w_prev)
        log_w -= float(np.max(log_w))
        w_new = np.exp(log_w)
        w_new /= float(np.sum(w_new))

        self._weights = {n: float(w) for n, w in zip(names, w_new, strict=True)}

        # Update online contextual gate: label 1 if reactive candidate beat anchor on sample i
        if self.config.use_contextual_gate:
            cand_map = {c.name: c for c in candidates}
            anchor_c = cand_map.get("anchor_only")
            reactive_c = (
                cand_map.get("regime_plus_residual")
                or cand_map.get("regime_only")
                or cand_map.get("anchor_plus_residual")
            )
            if anchor_c is not None and reactive_c is not None:
                l_a = per_sample_loss(anchor_c.scores, y, self.task_spec, probs=anchor_c.probs)
                l_r = per_sample_loss(reactive_c.scores, y, self.task_spec, probs=reactive_c.probs)
                y_gate = (l_r < l_a).astype(np.int64)
                self._gate_X_buf.append(np.asarray(X_feat, dtype=np.float64))
                self._gate_y_buf.append(y_gate)
                # Keep bounded recent buffer (max 400 rows) for fast contextual gating
                X_g = np.vstack(self._gate_X_buf)[-400:]
                y_g = np.concatenate(self._gate_y_buf)[-400:]
                self._gate_X_buf = [X_g]
                self._gate_y_buf = [y_g]
                if X_g.shape[0] >= 30 and len(np.unique(y_g)) == 2:
                    self._gate_model = fit_glm_map(
                        X_g,
                        y_g,
                        self._gate_task,
                        l2=self.config.contextual_gate_l2,
                    )

        return cand_losses
