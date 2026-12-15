"""Unified adaptive production & research engine (`TheseusEngine`)."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Sequence
from typing import Any, Literal, cast

import numpy as np
from scipy import stats as sp_stats

from theseus.core.drift import BOCPDMonitor
from theseus.core.math import logit, sigmoid, softmax
from theseus.core.memory import NonDeadlockingDelayQueue
from theseus.core.types import (
    ActionMask,
    BoolArray,
    ConstraintFilter,
    DecisionSnapshot,
    FloatArray,
    IntArray,
    OnlineFeatureScaler,
    apply_action_mask,
    validate_1d_float,
    validate_2d_float,
    validate_actions,
)
from theseus.engine.backbone import AutoCVController, GBDTLeafProjector, PluggableSlowBackbone
from theseus.engine.config import (
    AdaptiveConfig,
    CrossMerchantPrior,
    DecisionExplanation,
    DecisionPacket,
    SupervisedPacket,
)
from theseus.engine.explain import IncrementalityProof
from theseus.engine.residual import (
    DormantImmuneMemory,
    IMMBankConfig,
    IMMMultiTimescaleBank,
    ImmuneMemoryConfig,
    LagCalibrationGate,
    LagGateConfig,
    OnlineResidualConfig,
    OnlineResidualModel,
    PendingGramTracker,
)


def _serialize_prior(prior: CrossMerchantPrior | None) -> dict[str, Any] | None:
    if prior is None:
        return None
    return {
        "num_arms": prior.num_arms,
        "feature_dim": prior.feature_dim,
        "prior_theta": prior.prior_theta.tolist(),
        "prior_precision": prior.prior_precision.tolist(),
        "feature_mean": prior.feature_mean.tolist(),
        "feature_m2": prior.feature_m2.tolist(),
        "feature_n": prior.feature_n,
        "residual_sigma2": prior.residual_sigma2,
        "cohort_size": prior.cohort_size,
        "excluded_merchant_id": prior.excluded_merchant_id,
    }


def _deserialize_prior(data: dict[str, Any] | None) -> CrossMerchantPrior | None:
    if data is None:
        return None
    return CrossMerchantPrior(
        num_arms=int(data["num_arms"]),
        feature_dim=int(data["feature_dim"]),
        prior_theta=np.asarray(data["prior_theta"], dtype=np.float64),
        prior_precision=np.asarray(data["prior_precision"], dtype=np.float64),
        feature_mean=np.asarray(data["feature_mean"], dtype=np.float64),
        feature_m2=np.asarray(data["feature_m2"], dtype=np.float64),
        feature_n=int(data["feature_n"]),
        residual_sigma2=float(data["residual_sigma2"]),
        cohort_size=int(data["cohort_size"]),
        excluded_merchant_id=data["excluded_merchant_id"],
    )


def _serialize_config(cfg: AdaptiveConfig) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in cfg.__dict__.items():
        if k == "prior":
            out[k] = _serialize_prior(v)
        elif isinstance(v, tuple):
            out[k] = list(v)
        else:
            out[k] = v
    return out


def _deserialize_config(data: dict[str, Any]) -> AdaptiveConfig:
    kw = dict(data)
    kw["prior"] = _deserialize_prior(kw.get("prior"))
    for tk in ("feature_names", "arm_names", "candidate_feature_names"):
        if tk in kw and isinstance(kw[tk], list):
            kw[tk] = tuple(kw[tk])
    return AdaptiveConfig(**kw)


def _serialize_snapshot(snap: DecisionSnapshot) -> dict[str, Any]:
    return {
        "t_decision": int(snap.t_decision),
        "X": snap.X.tolist(),
        "actions": snap.actions.tolist(),
        "pred_base": snap.pred_base.tolist(),
        "pred_fast": snap.pred_fast.tolist(),
        "pred_full": snap.pred_full.tolist(),
        "pred_std": snap.pred_std.tolist(),
        "beta_used": float(snap.beta_used),
        "cov_shift_t": float(snap.cov_shift_t),
        "pred_seasonal": None if snap.pred_seasonal is None else snap.pred_seasonal.tolist(),
        "propensities": None if snap.propensities is None else snap.propensities.tolist(),
        "hot_ms": float(snap.hot_ms),
        "metadata": snap.metadata,
    }


def _deserialize_snapshot(data: dict[str, Any]) -> DecisionSnapshot:
    return DecisionSnapshot(
        t_decision=int(data["t_decision"]),
        X=np.asarray(data["X"], dtype=np.float64),
        actions=np.asarray(data["actions"], dtype=np.int64),
        pred_base=np.asarray(data["pred_base"], dtype=np.float64),
        pred_fast=np.asarray(data["pred_fast"], dtype=np.float64),
        pred_full=np.asarray(data["pred_full"], dtype=np.float64),
        pred_std=np.asarray(data["pred_std"], dtype=np.float64),
        beta_used=float(data["beta_used"]),
        cov_shift_t=float(data["cov_shift_t"]),
        pred_seasonal=None if data["pred_seasonal"] is None else np.asarray(data["pred_seasonal"], dtype=np.float64),
        propensities=None if data["propensities"] is None else np.asarray(data["propensities"], dtype=np.float64),
        hot_ms=float(data["hot_ms"]),
        metadata=dict(data["metadata"]),
    )


class TheseusEngine:
    """Unified adaptive non-stationary bandit, candidate-slate, and supervised engine."""

    config: AdaptiveConfig
    num_arms: int
    constraint_filter: ConstraintFilter | None
    bocpd: BOCPDMonitor
    delay_queue: NonDeadlockingDelayQueue[DecisionSnapshot]
    total_guardrail_interventions: int

    def __init__(
        self,
        config: AdaptiveConfig,
        constraint_filter: ConstraintFilter | None = None,
    ) -> None:
        self.config = config
        self.num_arms = int(config.num_arms)
        self.constraint_filter = constraint_filter
        self._is_candidate_mode = int(config.candidate_feature_dim) > 0
        self._internal_arms = 1 if self._is_candidate_mode else self.num_arms

        self.bocpd = BOCPDMonitor(
            hazard=config.bocpd_hazard,
            max_run_length=config.bocpd_max_run_length,
        )
        self.delay_queue = NonDeadlockingDelayQueue()
        self.total_guardrail_interventions = 0

        self._scaler = OnlineFeatureScaler(dim=None, std_clip=8.0)
        if config.prior is not None and not self._is_candidate_mode:
            self._scaler.init_from_prior(
                config.prior.feature_mean,
                config.prior.feature_m2,
                config.prior.feature_n,
            )

        self._feature_dim: int | None = self._scaler.dim
        self._backbone: PluggableSlowBackbone | None = None
        self._leaf_proj = GBDTLeafProjector(embed_dim=config.leaf_embed_dim, seed=config.seed)
        self._cv = AutoCVController()

        self._res_cfg = OnlineResidualConfig(
            residual_l2=config.residual_l2,
            halflife_rows=config.residual_halflife_rows,
            shift_halflife_rows=config.shift_halflife_rows,
            use_wolf=config.use_wolf,
            wolf_c=config.wolf_c,
            clamp_sigma_mult=config.clamp_sigma_mult,
            use_dof_halflife=config.use_dof_halflife,
            dof_ref=config.dof_ref,
        )
        self._residual: OnlineResidualModel | IMMMultiTimescaleBank | None = None
        self._residual_lgbm: OnlineResidualModel | None = None
        self._residual_nl: OnlineResidualModel | None = None
        self._gate = LagCalibrationGate(
            LagGateConfig(
                use_lag_gate=config.use_lag_gate,
                gate_halflife_rows=config.gate_halflife_rows,
                gate_prior_weight=config.gate_prior_weight,
                gate_init=config.gate_init,
            )
        )
        self._immune: DormantImmuneMemory | None = None
        self._pending = PendingGramTracker(internal_arms=self._internal_arms, max_queue=64)

        self._explore_rng = np.random.default_rng(config.seed + 101)
        self._step_counter = 0
        self._feedback_batches = 0
        self._confirmed_rows = 0
        self._total_decision_rows = 0
        self._last_pull_row = np.zeros(self._internal_arms, dtype=np.int64)
        self._backbone_gen = 0
        self._leaf_gen = 0
        self._last_cp_prob = 0.0
        self._last_refit_batch = -1000
        self._next_pend_id = 1

        # History buffers for backbone refits + firewall lag
        self._hist_X: list[FloatArray] = []
        self._hist_a: list[IntArray] = []
        self._hist_r: list[FloatArray] = []
        self._hist_w: list[FloatArray] = []
        self._hist_batch_sizes: list[int] = []
        self._hist_rows = 0
        self._last_refit_hist_idx = 0

        # Sparse binary reward & causal reward scale detectors
        self._seen_rewards_sum = 0.0
        self._seen_rewards_n = 0
        self._all_binary_rewards = True
        self._r_scale_ema = 1.0
        self._r_scale_n = 0

        # Ghost holdout tracking
        self._treat_rewards: list[float] = []
        self._holdout_rewards: list[float] = []

        if self._feature_dim is not None:
            self._ensure_models_initialized(self._feature_dim)

    def _ensure_models_initialized(self, feature_dim: int) -> None:
        if self._backbone is not None:
            if self._feature_dim != feature_dim:
                raise ValueError(
                    f"Feature dim mismatch: expected {self._feature_dim}, got {feature_dim}"
                )
            return
        self._feature_dim = int(feature_dim)
        if self._scaler.dim is None:
            self._scaler = OnlineFeatureScaler(dim=self._feature_dim, std_clip=8.0)
        self._backbone = PluggableSlowBackbone(
            num_arms=self._internal_arms,
            feature_dim=self._feature_dim,
            config=self.config,
        )
        prior_to_use = (
            self.config.prior
            if (self.config.prior is not None and not self._is_candidate_mode and self.config.prior.feature_dim == self._feature_dim)
            else None
        )
        if self.config.use_imm_bank:
            imm = IMMMultiTimescaleBank(
                num_arms=self._internal_arms,
                feature_dim=self._feature_dim,
                config=IMMBankConfig(
                    residual_l2=self.config.residual_l2,
                    use_wolf=self.config.use_wolf,
                    wolf_c=self.config.wolf_c,
                    clamp_sigma_mult=self.config.clamp_sigma_mult,
                    use_dof_halflife=self.config.use_dof_halflife,
                    dof_ref=self.config.dof_ref,
                ),
            )
            if prior_to_use is not None:
                imm.warm_start_prior(
                    prior_to_use.prior_theta,
                    strength=self.config.prior_strength,
                    precision_prior=prior_to_use.prior_precision,
                )
            self._residual = imm
        else:
            self._residual = OnlineResidualModel(
                num_arms=self._internal_arms,
                feature_dim=self._feature_dim,
                config=self._res_cfg,
                prior=prior_to_use,
                prior_strength=self.config.prior_strength,
            )
        self._residual_lgbm = OnlineResidualModel(
            num_arms=self._internal_arms,
            feature_dim=self._feature_dim,
            config=self._res_cfg,
            prior=prior_to_use,
            prior_strength=self.config.prior_strength,
        )
        self._residual_nl = OnlineResidualModel(
            num_arms=self._internal_arms,
            feature_dim=self._feature_dim + self.config.leaf_embed_dim,
            config=self._res_cfg,
        )
        if prior_to_use is not None:
            cast(Any, self._residual_nl)._sigma2_ema = float(prior_to_use.residual_sigma2)
            cast(Any, self._residual_nl)._sigma_initialized = True
        if self.config.use_immune_memory:
            self._immune = DormantImmuneMemory(
                num_arms=self._internal_arms,
                param_dim=self._feature_dim + 1,
                config=ImmuneMemoryConfig(bf_threshold=self.config.immune_bf_threshold),
            )
        self._pending.initialize(
            p_base=self._backbone.param_dim,
            p_res=self._feature_dim + 1,
            p_res_nl=self._feature_dim + 1 + self.config.leaf_embed_dim,
        )

    def _phi_linear(self, X_std: FloatArray) -> FloatArray:
        return np.hstack([np.ones((X_std.shape[0], 1), dtype=np.float64), X_std])

    def _phi_nl(
        self,
        X_raw: FloatArray,
        X_std: FloatArray,
        precomputed_leaves: dict[int, IntArray] | None = None,
    ) -> FloatArray | None:
        if self._backbone is None or not self._leaf_proj.is_fitted:
            return None
        emb = self._leaf_proj.transform(
            self._backbone.lgbm_boosters, X_raw, precomputed_leaves=precomputed_leaves
        )
        return np.hstack([np.ones((X_std.shape[0], 1), dtype=np.float64), X_std, emb])

    def _active_residual(self) -> OnlineResidualModel | IMMMultiTimescaleBank:
        assert self._residual is not None and self._residual_lgbm is not None
        if self._cv.active_expert == "lgbm" and self._backbone is not None and self._backbone.has_any_lgbm():
            return self._residual_lgbm
        return self._residual

    def _build_effective_mask(
        self,
        X_raw: FloatArray,
        k_out: int,
        valid_mask: BoolArray | None,
    ) -> tuple[ActionMask, BoolArray | None, BoolArray | None]:
        n = X_raw.shape[0]
        cf_mask: BoolArray | None = None
        if self.constraint_filter is not None:
            cf_mask = np.asarray(self.constraint_filter.get_mask(X_raw, k_out), dtype=np.bool_)
            if cf_mask.shape != (n, k_out):
                raise ValueError(f"constraint_filter mask shape {cf_mask.shape} != ({n}, {k_out})")
        vm_arr: BoolArray | None = None
        if valid_mask is not None:
            vm_arr = np.asarray(valid_mask, dtype=np.bool_)
            if vm_arr.shape != (n, k_out):
                raise ValueError(f"valid_mask shape {vm_arr.shape} != ({n}, {k_out})")
        if cf_mask is not None and vm_arr is not None:
            eff = cf_mask & vm_arr
        elif cf_mask is not None:
            eff = cf_mask
        elif vm_arr is not None:
            eff = vm_arr
        else:
            eff = np.ones((n, k_out), dtype=np.bool_)
        return ActionMask(eff), cf_mask, vm_arr

    def _compute_holdout_flags(
        self, n: int, t_dec: int, entity_ids: Sequence[str] | None
    ) -> BoolArray:
        if self.config.holdout_frac <= 0.0 or n == 0:
            return np.zeros(n, dtype=np.bool_)
        flags = np.zeros(n, dtype=np.bool_)
        salt = self.config.holdout_salt
        for i in range(n):
            eid = entity_ids[i] if entity_ids is not None else f"{t_dec}:{i}"
            digest = hashlib.sha256(f"{salt}:{eid}".encode()).digest()
            u = int.from_bytes(digest[:8], "big") / float(1 << 64)
            flags[i] = u < self.config.holdout_frac
        return flags

    def _choose_actions_and_props(
        self,
        ucb_masked: FloatArray,
        eff_mask: BoolArray,
        holdout_flags: BoolArray,
        baseline_actions: IntArray | None,
        canonical_keys: FloatArray | None = None,
    ) -> tuple[IntArray, FloatArray]:
        n, k_out = ucb_masked.shape
        actions = np.zeros(n, dtype=np.int64)
        props = np.ones(n, dtype=np.float64)
        mode = self.config.exploration_mode

        for i in range(n):
            valid_idx = np.flatnonzero(eff_mask[i])
            if holdout_flags[i]:
                if baseline_actions is not None and eff_mask[i, int(baseline_actions[i])]:
                    actions[i] = int(baseline_actions[i])
                else:
                    actions[i] = int(valid_idx[0])
                props[i] = 1.0
                continue

            v_scores = ucb_masked[i, valid_idx]
            max_s = float(np.max(v_scores))
            tied_pos = np.flatnonzero(np.abs(v_scores - max_s) <= 1e-12)
            if len(tied_pos) > 1 and canonical_keys is not None:
                best_pos = int(
                    min(tied_pos, key=lambda pos: tuple(canonical_keys[i, int(valid_idx[pos])].tolist()))
                )
            else:
                best_pos = int(tied_pos[0])

            if mode == "deterministic":
                actions[i] = int(valid_idx[best_pos])
                props[i] = 1.0
            elif mode == "eps_greedy":
                eps = min(max(float(self.config.exploration_eps), 0.0), 1.0)
                k_v = len(valid_idx)
                greedy_a = int(valid_idx[best_pos])
                probs = np.full(k_v, eps / float(k_v), dtype=np.float64)
                probs[best_pos] += 1.0 - eps
                choice_pos = int(self._explore_rng.choice(k_v, p=probs))
                actions[i] = int(valid_idx[choice_pos])
                props[i] = float(probs[choice_pos])
                _ = greedy_a
            elif mode == "igw":
                scale = max(float(self._r_scale_ema), 1e-2)
                t_eff = max(16.0, float(self._confirmed_rows))
                gamma_cb = max(12.0, float(self.config.igw_gamma_mult) * math.sqrt(float(len(valid_idx)) * t_eff))
                gaps = np.maximum(0.0, max_s - v_scores) / scale
                k_v = float(len(valid_idx))
                inv = 1.0 / (k_v + gamma_cb * gaps)
                inv[best_pos] = 0.0
                sum_sub = float(np.sum(inv))
                probs = inv.copy()
                probs[best_pos] = max(0.0, 1.0 - sum_sub)
                probs = np.maximum(probs, 0.002)
                probs /= float(np.sum(probs))
                if canonical_keys is not None:
                    perm_k = sorted(
                        range(len(valid_idx)),
                        key=lambda p: tuple(canonical_keys[i, int(valid_idx[p])].tolist()),
                    )
                    u_draw = float(self._explore_rng.random())
                    acc = 0.0
                    choice_pos = perm_k[-1]
                    for p in perm_k:
                        acc += float(probs[p])
                        if u_draw <= acc:
                            choice_pos = p
                            break
                else:
                    choice_pos = int(self._explore_rng.choice(len(valid_idx), p=probs))
                actions[i] = int(valid_idx[choice_pos])
                props[i] = float(probs[choice_pos])
            else:  # boltzmann
                temp = max(float(self.config.exploration_temp), 1e-4)
                v_scores = ucb_masked[i, valid_idx] / temp
                v_scores -= np.max(v_scores)
                probs = np.exp(v_scores)
                probs /= np.sum(probs)
                choice_pos = int(self._explore_rng.choice(len(valid_idx), p=probs))
                actions[i] = int(valid_idx[choice_pos])
                props[i] = float(probs[choice_pos])

        return actions, props

    def _score_matrix(
        self,
        X_raw: FloatArray,
        X_std: FloatArray,
        pend_b: FloatArray | None,
        pend_r: FloatArray | None,
        pend_nl: FloatArray | None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, str, FloatArray]:
        assert self._backbone is not None and self._residual is not None
        phi_lin = self._phi_linear(X_std)
        expert = self._cv.active_expert
        use_nl = (
            expert == "lgbm+leaf"
            and self._leaf_proj.is_fitted
            and self._residual_nl is not None
            and self._backbone.has_any_lgbm()
        )
        use_lgbm = expert in ("lgbm", "lgbm+leaf") and self._backbone.has_any_lgbm()

        if use_lgbm:
            pred_base, var_base = self._backbone.predict(X_raw, X_std, pend_gram=pend_b)
        else:
            pred_base, var_base = self._backbone.predict_ridge_with_pending(X_std, pend_b)

        if self.config.tree_residual_only and self._backbone.has_any_res_booster():
            tree_adj = self._backbone.predict_tree_residual(X_raw)
            if tree_adj is not None:
                pred_base = pred_base + tree_adj

        if self.config.use_online_residual:
            if use_nl and self._residual_nl is not None:
                phi_nl = self._phi_nl(X_raw, X_std)
                assert phi_nl is not None
                res_m: OnlineResidualModel | IMMMultiTimescaleBank = self._residual_nl
                delta_raw, std_res, lev_res = res_m.predict_with_pending(phi_nl, pend_nl)
                inn_std = res_m.innovation_std
            elif use_lgbm and self._residual_lgbm is not None:
                res_m = self._residual_lgbm
                delta_raw, std_res, lev_res = res_m.predict_with_pending(phi_lin, pend_r)
                inn_std = res_m.innovation_std
            else:
                res_m = self._residual
                delta_raw, std_res, lev_res = res_m.predict_with_pending(phi_lin, pend_r)
                inn_std = res_m.innovation_std
        else:
            delta_raw = np.zeros_like(pred_base)
            std_res = np.zeros_like(pred_base)
            lev_res = np.zeros_like(pred_base)
            inn_std = 1.0

        g_lag = self._gate.g_lag
        unclamped = g_lag * delta_raw
        clamp_lim = max(float(self.config.clamp_sigma_mult) * inn_std, 1e-6)
        max_abs = np.max(np.abs(unclamped), axis=1, keepdims=True)
        row_scale = np.where(max_abs > clamp_lim, clamp_lim / np.maximum(max_abs, 1e-12), 1.0)
        z_shift = unclamped * row_scale
        if (
            self._use_sparse_logit()
            and self.config.use_online_residual
        ):
            p_b = np.clip(pred_base, 1e-3, 1.0 - 1e-3)
            pred_fast_raw = sigmoid(logit(p_b) + delta_raw)
            pred_full = sigmoid(logit(p_b) + z_shift)
            pred_shift_delta = pred_full - pred_base
            dp = p_b * (1.0 - p_b)
            pred_std = np.sqrt(np.maximum(var_base + (dp * std_res) ** 2, 0.0))
        else:
            pred_fast_raw = pred_base + delta_raw
            pred_shift_delta = z_shift
            pred_full = pred_base + pred_shift_delta
            pred_std = np.sqrt(np.maximum(var_base + std_res**2, 0.0))
        return (
            pred_base,
            pred_fast_raw,
            pred_shift_delta,
            pred_full,
            pred_std,
            lev_res,
            expert if use_lgbm else "ridge",
            var_base,
        )

    def _build_explanation(
        self,
        t_dec: int,
        row_idx: int,
        chosen_arm: int,
        arm_name: str,
        pred_base: float,
        pred_fast_raw: float,
        pred_shift_delta: float,
        pred_full: float,
        X_std_row: FloatArray,
        X_raw_row: FloatArray,
        expert_used: str,
        feat_names: Sequence[str],
        guardrail_applied: bool,
        guardrail_reason: str | None,
        is_holdout: bool,
        internal_arm: int,
    ) -> DecisionExplanation:
        drivers: list[tuple[str, float]] = []
        if self.config.use_online_residual:
            g_lag = self._gate.g_lag
            unclamped = g_lag * (pred_fast_raw - pred_base)
            clip_ratio = (
                pred_shift_delta / unclamped if abs(unclamped) > 1e-12 else 1.0
            )
            f_mean, f_scale = self._scaler.get_stats()
            if (
                expert_used == "lgbm+leaf"
                and self._residual_nl is not None
                and self._leaf_proj.is_fitted
                and self._backbone is not None
            ):
                w_arm = self._residual_nl.delta_weights[internal_arm]
                d_s = X_std_row.shape[0]
                w_raw = w_arm[1 : 1 + d_s] / np.maximum(f_scale, 1e-6)
                x_eff = X_std_row * np.maximum(f_scale, 1e-6) + f_mean
                bias_c = clip_ratio * g_lag * (w_arm[0] - float(np.dot(w_raw, f_mean)))
                drivers.append(("bias_shift", float(bias_c)))
                for j, fn in enumerate(feat_names):
                    drivers.append((str(fn), float(clip_ratio * g_lag * w_raw[j] * x_eff[j])))
                emb = self._leaf_proj.transform(self._backbone.lgbm_boosters, X_raw_row[None, :])[0]
                tree_c = float(clip_ratio * g_lag * np.dot(w_arm[1 + d_s :], emb))
                drivers.append(("tree_interaction_shift", tree_c))
            else:
                res_m = (
                    self._residual_lgbm
                    if (expert_used == "lgbm" and self._residual_lgbm is not None)
                    else self._residual
                )
                assert res_m is not None
                w_arm = res_m.delta_weights[internal_arm]
                d_s = X_std_row.shape[0]
                w_raw = w_arm[1 : 1 + d_s] / np.maximum(f_scale, 1e-6)
                x_eff = X_std_row * np.maximum(f_scale, 1e-6) + f_mean
                bias_c = clip_ratio * g_lag * (w_arm[0] - float(np.dot(w_raw, f_mean)))
                drivers.append(("bias_shift", float(bias_c)))
                for j, fn in enumerate(feat_names):
                    drivers.append((str(fn), float(clip_ratio * g_lag * w_raw[j] * x_eff[j])))

            # Ensure exact sum == pred_shift_delta within floating-point precision
            diff = pred_shift_delta - sum(v for _, v in drivers)
            if drivers and abs(diff) > 0.0:
                k0, v0 = drivers[0]
                drivers[0] = (k0, float(v0 + diff))
        else:
            drivers.append(("bias_shift", 0.0))

        top3 = tuple(sorted(drivers, key=lambda kv: abs(kv[1]), reverse=True)[:3])
        return DecisionExplanation(
            t_decision=t_dec,
            chosen_arm=chosen_arm,
            chosen_arm_name=arm_name,
            base_score=float(pred_base),
            recent_shift_delta=float(pred_shift_delta),
            predicted_value=float(pred_base + pred_shift_delta),
            delay_confidence=self.delay_confidence,
            top_shift_drivers=top3,
            all_shift_drivers=tuple(drivers),
            guardrail_applied=guardrail_applied,
            guardrail_reason=guardrail_reason,
            is_holdout=is_holdout,
        )

    def _oos_starvation_bonus(
        self,
        var_base: FloatArray,
        eff_mask: BoolArray,
    ) -> FloatArray:
        if (
            not self.config.use_oos_lev_ucb
            or self._is_candidate_mode
            or (
                self._confirmed_rows <= 0
                and (self._residual is None or not self._residual.sigma_initialized)
            )
        ):
            return np.zeros_like(var_base)
        sqrt_blev = np.sqrt(np.maximum(var_base, 1e-8))
        min_valid = np.min(np.where(eff_mask, sqrt_blev, np.inf), axis=1, keepdims=True)
        idle_rows = np.maximum(self._total_decision_rows - self._last_pull_row, 0.0)
        starved = (
            eff_mask
            & (sqrt_blev > float(self.config.oos_ratio_min) * min_valid)
            & (idle_rows[None, :] >= float(self.config.oos_idle_min_rows))
        )
        res_act = self._active_residual()
        scale = max(float(res_act.innovation_std), 1e-6)
        oos_excess = np.maximum(sqrt_blev - float(self.config.oos_tau), 0.0)
        return np.where(starved, float(self.config.oos_beta) * scale * oos_excess, 0.0)

    def select_actions(
        self,
        X: FloatArray,
        t_decision: int | None = None,
        explain: bool = False,
        valid_mask: BoolArray | None = None,
        entity_ids: Sequence[str] | None = None,
        baseline_actions: IntArray | None = None,
    ) -> DecisionPacket:
        t0 = time.perf_counter()
        X_arr = validate_2d_float(X, name="X", allow_1d=True, expected_cols=self._feature_dim)
        n, d = X_arr.shape
        self._ensure_models_initialized(d)
        t_dec = self._step_counter if t_decision is None else int(t_decision)
        if t_decision is None:
            self._step_counter += 1
        else:
            self._step_counter = max(self._step_counter, t_dec + 1)

        eff_action_mask, cf_mask, vm_arr = self._build_effective_mask(X_arr, self.num_arms, valid_mask)
        if n == 0:
            empty_f = np.empty((0, self.num_arms), dtype=np.float64)
            empty_i = np.empty(0, dtype=np.int64)
            empty_p = np.empty(0, dtype=np.float64)
            snap = DecisionSnapshot(
                t_decision=t_dec,
                X=X_arr.copy(),
                actions=empty_i,
                pred_base=empty_f,
                pred_fast=empty_f,
                pred_full=empty_f,
                pred_std=empty_f,
                beta_used=float(self.config.ucb_beta),
                cov_shift_t=0.0,
                propensities=empty_p,
                hot_ms=0.0,
                metadata={"pend_id": None, "mode": "fixed"},
            )
            return DecisionPacket(
                t_decision=t_dec,
                actions=empty_i,
                propensities=empty_p,
                pred_base=empty_f,
                pred_fast_raw=empty_f,
                pred_shift_delta=empty_f,
                pred_full=empty_f,
                pred_std=empty_f,
                g_lag=self.g_lag,
                beta_used=float(self.config.ucb_beta),
                guardrail_interventions=0,
                hot_ms=0.0,
                snapshot=snap,
                explanations=(),
                is_holdout=np.empty(0, dtype=np.bool_),
            )

        if self._scaler.n == 0:
            X_std = self._scaler.transform_and_update(X_arr)
        else:
            X_std = self._scaler.transform(X_arr)
        pend_b, pend_r = self._pending.active_grams(self.config.use_pending_hallucination)
        pend_nl = self._pending.active_nl_gram(self.config.use_pending_hallucination)
        pred_base, pred_fast_raw, pred_shift_delta, pred_full, pred_std, _lev_res, expert_used, var_base = (
            self._score_matrix(X_arr, X_std, pend_b, pend_r, pend_nl)
        )

        beta_base = self._effective_ucb_beta()
        is_sparse = self._use_sparse_logit()
        ucb_mean = (
            pred_full
            if is_sparse
            else pred_base + self._gate.g_lag * (pred_fast_raw - pred_base)
        )
        ucb_scores = ucb_mean + beta_base * pred_std + self._oos_starvation_bonus(
            var_base, eff_action_mask.valid_mask
        )
        raw_best = np.argmax(ucb_scores, axis=1)
        ucb_masked, _ = apply_action_mask(ucb_scores, None, eff_action_mask)
        holdout_flags = self._compute_holdout_flags(n, t_dec, entity_ids)
        actions, props = self._choose_actions_and_props(
            ucb_masked,
            eff_action_mask.valid_mask,
            holdout_flags,
            baseline_actions,
        )
        self._total_decision_rows += n
        for a in np.unique(actions):
            self._last_pull_row[int(a)] = self._total_decision_rows

        batch_interventions = 0
        reasons: list[str | None] = [None] * n
        applied_flags = [False] * n
        for i in range(n):
            rb = int(raw_best[i])
            if not eff_action_mask.valid_mask[i, rb]:
                applied_flags[i] = True
                batch_interventions += 1
                if cf_mask is not None and not cf_mask[i, rb] and self.constraint_filter is not None:
                    reasons[i] = getattr(self.constraint_filter, "reason", "business_guardrail")
                elif vm_arr is not None and not vm_arr[i, rb]:
                    reasons[i] = "valid_mask_override"
                else:
                    reasons[i] = "guardrail"
        self.total_guardrail_interventions += batch_interventions

        pend_id: int | None = None
        if self.config.use_pending_hallucination:
            pend_id = self._next_pend_id
            self._next_pend_id += 1
            gb, gr, gnl = self._compute_pending_grams(X_arr, X_std, actions, expert_used == "lgbm+leaf")
            self._pending.push(pend_id, gb, gr, gnl)

        hot_ms = (time.perf_counter() - t0) * 1000.0
        explanations: tuple[DecisionExplanation, ...] = ()
        if explain:
            f_names = (
                self.config.feature_names
                if len(self.config.feature_names) == d
                else tuple(f"f{j}" for j in range(d))
            )
            a_names = (
                self.config.arm_names
                if len(self.config.arm_names) == self.num_arms
                else tuple(f"arm_{a}" for a in range(self.num_arms))
            )
            explanations = tuple(
                self._build_explanation(
                    t_dec=t_dec,
                    row_idx=i,
                    chosen_arm=int(actions[i]),
                    arm_name=a_names[int(actions[i])],
                    pred_base=float(pred_base[i, actions[i]]),
                    pred_fast_raw=float(pred_fast_raw[i, actions[i]]),
                    pred_shift_delta=float(pred_shift_delta[i, actions[i]]),
                    pred_full=float(pred_full[i, actions[i]]),
                    X_std_row=X_std[i],
                    X_raw_row=X_arr[i],
                    expert_used=expert_used,
                    feat_names=f_names,
                    guardrail_applied=applied_flags[i],
                    guardrail_reason=reasons[i],
                    is_holdout=bool(holdout_flags[i]),
                    internal_arm=int(actions[i]),
                )
                for i in range(n)
            )

        snap = DecisionSnapshot(
            t_decision=t_dec,
            X=X_arr.copy(),
            actions=actions.copy(),
            pred_base=pred_base.copy(),
            pred_fast=pred_fast_raw.copy(),
            pred_full=pred_full.copy(),
            pred_std=pred_std.copy(),
            beta_used=beta_base,
            cov_shift_t=0.0,
            propensities=props.copy(),
            hot_ms=hot_ms,
            metadata={
                "pend_id": pend_id,
                "mode": "fixed",
                "leaf_gen": self._leaf_gen,
                "backbone_gen": self._backbone_gen,
                "is_holdout": holdout_flags.tolist(),
                "expert_used": expert_used,
            },
        )
        return DecisionPacket(
            t_decision=t_dec,
            actions=actions,
            propensities=props,
            pred_base=pred_base,
            pred_fast_raw=pred_fast_raw,
            pred_shift_delta=pred_shift_delta,
            pred_full=pred_full,
            pred_std=pred_std,
            g_lag=self.g_lag,
            beta_used=beta_base,
            guardrail_interventions=batch_interventions,
            hot_ms=hot_ms,
            snapshot=snap,
            explanations=explanations,
            is_holdout=holdout_flags,
        )

    def _build_candidate_matrix(
        self, X_shared: FloatArray | None, Z_candidates: FloatArray
    ) -> tuple[FloatArray, int, int, int]:
        Z = np.asarray(Z_candidates, dtype=np.float64)
        if Z.ndim != 3 or Z.shape[1] < 1 or Z.shape[2] < 1:
            raise ValueError(f"Z_candidates must be 3D (N, K>=1, d_c>=1), got {Z.shape}")
        if Z.size > 0 and not np.all(np.isfinite(Z)):
            raise ValueError("Z_candidates contains NaN or Inf")
        n, k_cands, d_cand = Z.shape
        d_shared = int(self.config.candidate_shared_dim)
        if X_shared is not None:
            Xs = validate_2d_float(X_shared, name="X_shared", allow_1d=True, expected_cols=d_shared if d_shared > 0 else None)
            if Xs.shape[0] != n:
                raise ValueError(f"X_shared rows {Xs.shape[0]} != Z_candidates rows {n}")
            d_shared = Xs.shape[1]
        else:
            Xs = np.empty((n, d_shared), dtype=np.float64)

        mode = self.config.candidate_relative_mode
        if mode == "none":
            d_rel = 0
            Z_rel = np.empty((n, k_cands, 0), dtype=np.float64)
        elif mode == "mean":
            d_rel = d_cand
            Z_rel = Z - np.mean(Z, axis=1, keepdims=True)
        elif mode == "max":
            d_rel = d_cand
            Z_rel = Z - np.max(Z, axis=1, keepdims=True)
        else:  # mean_std
            d_rel = d_cand
            mu = np.mean(Z, axis=1, keepdims=True)
            sd = np.maximum(np.std(Z, axis=1, keepdims=True), 1e-6)
            Z_rel = (Z - mu) / sd

        d_total = d_shared + d_cand + d_rel
        if n == 0:
            return np.empty((0, k_cands, d_total), dtype=np.float64), k_cands, d_cand, d_total

        parts: list[FloatArray] = []
        if d_shared > 0:
            parts.append(np.broadcast_to(Xs[:, None, :], (n, k_cands, d_shared)))
        parts.append(Z)
        if d_rel > 0:
            parts.append(Z_rel)
        feat_3d = np.concatenate(parts, axis=2)
        return feat_3d, k_cands, d_cand, d_total

    def select_candidate_actions(
        self,
        X_shared: FloatArray | None,
        Z_candidates: FloatArray,
        t_decision: int | None = None,
        explain: bool = False,
        valid_mask: BoolArray | None = None,
        entity_ids: Sequence[str] | None = None,
        baseline_actions: IntArray | None = None,
        candidate_names: Sequence[str] | None = None,
    ) -> DecisionPacket:
        t0 = time.perf_counter()
        feat_3d, k_cands, d_cand, d_total = self._build_candidate_matrix(X_shared, Z_candidates)
        n = feat_3d.shape[0]
        self._ensure_models_initialized(d_total)
        t_dec = self._step_counter if t_decision is None else int(t_decision)
        if t_decision is None:
            self._step_counter += 1
        else:
            self._step_counter = max(self._step_counter, t_dec + 1)

        X_for_mask = (
            validate_2d_float(X_shared, name="X_shared", allow_1d=True)
            if X_shared is not None
            else np.zeros((n, 1), dtype=np.float64)
        )
        eff_action_mask, cf_mask, vm_arr = self._build_effective_mask(X_for_mask, k_cands, valid_mask)
        if n == 0:
            empty_f = np.empty((0, k_cands), dtype=np.float64)
            empty_i = np.empty(0, dtype=np.int64)
            empty_p = np.empty(0, dtype=np.float64)
            snap = DecisionSnapshot(
                t_decision=t_dec,
                X=np.empty((0, d_total), dtype=np.float64),
                actions=empty_i,
                pred_base=empty_f,
                pred_fast=empty_f,
                pred_full=empty_f,
                pred_std=empty_f,
                beta_used=float(self.config.ucb_beta),
                cov_shift_t=0.0,
                propensities=empty_p,
                hot_ms=0.0,
                metadata={"pend_id": None, "mode": "candidate"},
            )
            return DecisionPacket(
                t_decision=t_dec,
                actions=empty_i,
                propensities=empty_p,
                pred_base=empty_f,
                pred_fast_raw=empty_f,
                pred_shift_delta=empty_f,
                pred_full=empty_f,
                pred_std=empty_f,
                g_lag=self.g_lag,
                beta_used=float(self.config.ucb_beta),
                guardrail_interventions=0,
                hot_ms=0.0,
                snapshot=snap,
                explanations=(),
                is_holdout=np.empty(0, dtype=np.bool_),
            )

        flat_raw = feat_3d.reshape(n * k_cands, d_total)
        # Canonical lexsort order ensures strict S_K permutation invariance of Welford scaler updates
        order = np.lexsort(flat_raw.T[::-1])
        self._scaler.update(flat_raw[order])
        flat_std = self._scaler.transform(flat_raw)

        pend_b, pend_r = self._pending.active_grams(self.config.use_pending_hallucination)
        pend_nl = self._pending.active_nl_gram(self.config.use_pending_hallucination)
        pb_f, pfr_f, psd_f, pf_f, pstd_f, _lev_f, expert_used, _var_f = self._score_matrix(
            flat_raw, flat_std, pend_b, pend_r, pend_nl
        )
        pred_base = pb_f[:, 0].reshape(n, k_cands)
        pred_fast_raw = pfr_f[:, 0].reshape(n, k_cands)
        pred_shift_delta = psd_f[:, 0].reshape(n, k_cands)
        pred_full = pf_f[:, 0].reshape(n, k_cands)
        pred_std = pstd_f[:, 0].reshape(n, k_cands)

        beta_base = self._effective_ucb_beta()
        is_sparse = self._use_sparse_logit()
        ucb_mean = (
            pred_full
            if is_sparse
            else pred_base + self._gate.g_lag * (pred_fast_raw - pred_base)
        )
        ucb_scores = ucb_mean + beta_base * pred_std
        raw_best = np.argmax(ucb_scores, axis=1)
        ucb_masked, _ = apply_action_mask(ucb_scores, None, eff_action_mask)
        holdout_flags = self._compute_holdout_flags(n, t_dec, entity_ids)
        actions, props = self._choose_actions_and_props(
            ucb_masked,
            eff_action_mask.valid_mask,
            holdout_flags,
            baseline_actions,
            canonical_keys=feat_3d,
        )

        batch_interventions = 0
        reasons: list[str | None] = [None] * n
        applied_flags = [False] * n
        for i in range(n):
            rb = int(raw_best[i])
            if not eff_action_mask.valid_mask[i, rb]:
                applied_flags[i] = True
                batch_interventions += 1
                if cf_mask is not None and not cf_mask[i, rb] and self.constraint_filter is not None:
                    reasons[i] = getattr(self.constraint_filter, "reason", "business_guardrail")
                elif vm_arr is not None and not vm_arr[i, rb]:
                    reasons[i] = "valid_mask_override"
                else:
                    reasons[i] = "guardrail"
        self.total_guardrail_interventions += batch_interventions

        chosen_raw = feat_3d[np.arange(n), actions, :]
        chosen_std = flat_std.reshape(n, k_cands, d_total)[np.arange(n), actions, :]
        internal_acts = np.zeros(n, dtype=np.int64)

        pend_id: int | None = None
        if self.config.use_pending_hallucination:
            pend_id = self._next_pend_id
            self._next_pend_id += 1
            gb, gr, gnl = self._compute_pending_grams(
                chosen_raw, chosen_std, internal_acts, expert_used == "lgbm+leaf"
            )
            self._pending.push(pend_id, gb, gr, gnl)

        hot_ms = (time.perf_counter() - t0) * 1000.0
        explanations: tuple[DecisionExplanation, ...] = ()
        if explain:
            f_names = tuple(f"f{j}" for j in range(d_total))
            explanations = tuple(
                self._build_explanation(
                    t_dec=t_dec,
                    row_idx=i,
                    chosen_arm=int(actions[i]),
                    arm_name=candidate_names[int(actions[i])]
                    if candidate_names is not None and int(actions[i]) < len(candidate_names)
                    else f"cand_{int(actions[i])}",
                    pred_base=float(pred_base[i, actions[i]]),
                    pred_fast_raw=float(pred_fast_raw[i, actions[i]]),
                    pred_shift_delta=float(pred_shift_delta[i, actions[i]]),
                    pred_full=float(pred_full[i, actions[i]]),
                    X_std_row=chosen_std[i],
                    X_raw_row=chosen_raw[i],
                    expert_used=expert_used,
                    feat_names=f_names,
                    guardrail_applied=applied_flags[i],
                    guardrail_reason=reasons[i],
                    is_holdout=bool(holdout_flags[i]),
                    internal_arm=0,
                )
                for i in range(n)
            )

        snap = DecisionSnapshot(
            t_decision=t_dec,
            X=chosen_raw.copy(),
            actions=internal_acts,
            pred_base=pred_base.copy(),
            pred_fast=pred_fast_raw.copy(),
            pred_full=pred_full.copy(),
            pred_std=pred_std.copy(),
            beta_used=beta_base,
            cov_shift_t=0.0,
            propensities=props.copy(),
            hot_ms=hot_ms,
            metadata={
                "pend_id": pend_id,
                "mode": "candidate",
                "chosen_cand": actions.tolist(),
                "leaf_gen": self._leaf_gen,
                "backbone_gen": self._backbone_gen,
                "is_holdout": holdout_flags.tolist(),
                "expert_used": expert_used,
            },
        )
        return DecisionPacket(
            t_decision=t_dec,
            actions=actions,
            propensities=props,
            pred_base=pred_base,
            pred_fast_raw=pred_fast_raw,
            pred_shift_delta=pred_shift_delta,
            pred_full=pred_full,
            pred_std=pred_std,
            g_lag=self.g_lag,
            beta_used=beta_base,
            guardrail_interventions=batch_interventions,
            hot_ms=hot_ms,
            snapshot=snap,
            explanations=explanations,
            is_holdout=holdout_flags,
        )

    def _compute_pending_grams(
        self,
        X_raw: FloatArray,
        X_std: FloatArray,
        actions: IntArray,
        include_nl: bool,
    ) -> tuple[FloatArray, FloatArray, FloatArray | None]:
        assert self._backbone is not None
        n = X_raw.shape[0]
        phi_b = self._backbone.backbone_phi(X_std)
        phi_r = self._phi_linear(X_std)
        gb = np.zeros((self._internal_arms, self._backbone.param_dim, self._backbone.param_dim), dtype=np.float64)
        gr = np.zeros((self._internal_arms, phi_r.shape[1], phi_r.shape[1]), dtype=np.float64)
        gnl = (
            np.zeros(
                (self._internal_arms, phi_r.shape[1] + self.config.leaf_embed_dim, phi_r.shape[1] + self.config.leaf_embed_dim),
                dtype=np.float64,
            )
            if include_nl and self._leaf_proj.is_fitted
            else None
        )
        phi_nl = self._phi_nl(X_raw, X_std) if gnl is not None else None
        for a in range(self._internal_arms):
            idx = actions == a
            if not np.any(idx):
                continue
            gb[a] = phi_b[idx].T @ phi_b[idx]
            gr[a] = phi_r[idx].T @ phi_r[idx]
            if gnl is not None and phi_nl is not None:
                gnl[a] = phi_nl[idx].T @ phi_nl[idx]
        _ = n
        return gb, gr, gnl

    def predict_supervised(
        self,
        X: FloatArray,
        t_decision: int | None = None,
        task_type: Literal["regression", "classification"] = "classification",
    ) -> SupervisedPacket:
        t0 = time.perf_counter()
        X_arr = validate_2d_float(X, name="X", allow_1d=True, expected_cols=self._feature_dim)
        n, d = X_arr.shape
        self._ensure_models_initialized(d)
        t_dec = self._step_counter if t_decision is None else int(t_decision)
        if t_decision is None:
            self._step_counter += 1
        else:
            self._step_counter = max(self._step_counter, t_dec + 1)

        if n == 0:
            empty = np.empty((0, self.num_arms), dtype=np.float64)
            return SupervisedPacket(
                t_decision=t_dec,
                pred_base=empty,
                pred_fast=empty,
                pred_full=empty,
                probs=empty,
                g_lag=self.g_lag,
                hot_ms=0.0,
                X_raw=X_arr.copy(),
                backbone_gen=self._backbone_gen,
                expert_used=self._cv.active_expert,
            )

        if self._scaler.n == 0:
            X_std = self._scaler.transform_and_update(X_arr)
        else:
            X_std = self._scaler.transform(X_arr)
        pred_base, pred_fast_raw, pred_shift_delta, pred_full, _, _, expert_used, _ = self._score_matrix(
            X_arr, X_std, None, None, None
        )
        assert self._backbone is not None
        pred_ridge, _ = self._backbone.predict_ridge_only(X_std)
        has_nl = self._backbone.has_any_lgbm()
        pred_nl = pred_base if has_nl else None

        if task_type == "regression":
            probs = pred_full.copy()
        elif self.config.link_type == "logit":
            p_base = np.clip(softmax(pred_base), 1e-4, 1.0 - 1e-4)
            raw_p = sigmoid(logit(p_base) + pred_shift_delta)
            probs = raw_p / np.maximum(np.sum(raw_p, axis=1, keepdims=True), 1e-12)
        else:
            probs = softmax(pred_full)

        hot_ms = (time.perf_counter() - t0) * 1000.0
        return SupervisedPacket(
            t_decision=t_dec,
            pred_base=pred_base,
            pred_fast=pred_fast_raw,
            pred_full=pred_full,
            probs=probs,
            g_lag=self.g_lag,
            hot_ms=hot_ms,
            X_raw=X_arr.copy(),
            backbone_gen=self._backbone_gen,
            pred_expert_ridge=pred_ridge,
            pred_expert_nl=pred_nl,
            has_nl_expert=has_nl,
            expert_used=expert_used,
        )

    def observe_supervised(
        self,
        packet: SupervisedPacket,
        y: Any,
        task_type: Literal["regression", "classification"] = "classification",
    ) -> None:
        X_arr = packet.X_raw
        n = X_arr.shape[0]
        if n == 0:
            return
        assert self._backbone is not None and self._residual is not None
        self._scaler.update(X_arr)
        X_std = self._scaler.transform(X_arr)
        phi_lin = self._phi_linear(X_std)
        self._feedback_batches += 1
        self._confirmed_rows += n

        if task_type == "regression":
            y_f = validate_1d_float(y, expected_len=n, name="y")[:, None]
            y_target = np.broadcast_to(y_f, (n, self._internal_arms))
            e_targ = y_target - packet.pred_base
            w_2d = np.ones((n, self._internal_arms), dtype=np.float64)
        else:
            y_int = validate_actions(y, n, self._internal_arms, name="y")
            y_onehot = np.eye(self._internal_arms, dtype=np.float64)[y_int]
            y_target = y_onehot
            if self.config.link_type == "logit":
                p_base = np.clip(softmax(packet.pred_base), 1e-3, 1.0 - 1e-3)
                w_2d = np.maximum(p_base * (1.0 - p_base), 1e-3)
                e_targ = np.clip((y_onehot - p_base) / w_2d, -8.0, 8.0)
            else:
                e_targ = y_onehot - packet.pred_base
                w_2d = np.ones((n, self._internal_arms), dtype=np.float64)

        sig = self._residual.compute_robust_bocpd_signal(phi_lin, None, e_targ)
        cp_state = self.bocpd.update(sig)
        self._last_cp_prob = cp_state.changepoint_prob

        self._gate.update(
            packet.pred_base.ravel(),
            packet.pred_fast.ravel(),
            y_target.ravel(),
            self._residual.innovation_std,
        )
        if self.config.use_online_residual:
            self._residual.update_supervised_multioutput(
                phi_lin, e_targ, shift_prob=cp_state.changepoint_prob, extra_weights_2d=w_2d
            )
            if self._residual_lgbm is not None and self._backbone.has_any_lgbm():
                self._residual_lgbm.update_supervised_multioutput(
                    phi_lin, e_targ, shift_prob=cp_state.changepoint_prob, extra_weights_2d=w_2d
                )
            if self._residual_nl is not None and self._leaf_proj.is_fitted:
                phi_nl = self._phi_nl(X_arr, X_std)
                if phi_nl is not None:
                    self._residual_nl.update_supervised_multioutput(
                        phi_nl, e_targ, shift_prob=cp_state.changepoint_prob, extra_weights_2d=w_2d
                    )

        # Update backbone ridge immediately if firewall disabled, or buffer
        self._hist_X.append(X_arr.copy())
        self._hist_a.append(np.full(n, -1, dtype=np.int64))
        self._hist_r.append(y_target[:, 0].copy() if task_type == "regression" else y_onehot.copy())  # type: ignore[arg-type]
        self._hist_w.append(np.ones(n, dtype=np.float64))
        self._hist_batch_sizes.append(n)
        self._hist_rows += n
        self._trim_history()
        if not self.config.use_firewall:
            self._backbone.update_ridge(X_std, None, y_target)

    def _trim_history(self) -> None:
        max_rows = int(self.config.backbone_max_rows)
        while self._hist_rows > max_rows and len(self._hist_X) > 1:
            dropped = self._hist_batch_sizes.pop(0)
            self._hist_X.pop(0)
            self._hist_a.pop(0)
            self._hist_r.pop(0)
            self._hist_w.pop(0)
            self._hist_rows -= dropped
            self._last_refit_hist_idx = max(0, self._last_refit_hist_idx - 1)

    def _effective_ucb_beta(self) -> float:
        base = float(self.config.ucb_beta)
        if not self.config.anneal_ucb:
            return base
        n_eff = max(0.0, float(self._confirmed_rows) - 100.0)
        return max(0.25 * base, base / math.sqrt(1.0 + n_eff / 1200.0))

    def _effective_ridge_gamma(self) -> float:
        gam = float(self.config.backbone_gamma)
        if self.config.backbone_cp_forget and self._last_cp_prob > 0.25:
            cp_drop = min(0.35, 0.5 * (self._last_cp_prob - 0.25))
            gam = min(gam, max(0.75, 1.0 - cp_drop))
        return gam

    def _is_sparse_binary_rewards(self) -> bool:
        if not self._all_binary_rewards or self._seen_rewards_n < 10:
            return False
        p_pos = self._seen_rewards_sum / float(self._seen_rewards_n)
        return 0.0 < p_pos < 0.10

    def _use_sparse_logit(self) -> bool:
        if not self.config.bandit_sparse_binary_logit or not self._is_sparse_binary_rewards():
            return False
        # Skip 1/(p*(1-p)) Fisher division below 1% positivity where Poisson leverage blows up (>100x)
        p_pos = self._seen_rewards_sum / max(float(self._seen_rewards_n), 1.0)
        return p_pos >= 0.01

    def _ingest_snapshot_feedback(
        self,
        snap: DecisionSnapshot,
        rewards: FloatArray,
        override_actions: IntArray | None = None,
    ) -> None:
        n = snap.X.shape[0]
        if n == 0:
            return
        assert self._backbone is not None and self._residual is not None
        r_arr = validate_1d_float(rewards, expected_len=n, name="rewards")
        acts = snap.actions if override_actions is None else override_actions
        pend_id = snap.metadata.get("pend_id")
        self._pending.pop(pend_id)

        # Holdout accounting
        ho_flags = snap.metadata.get("is_holdout", [False] * n)
        for i in range(n):
            if ho_flags[i]:
                self._holdout_rewards.append(float(r_arr[i]))
            else:
                self._treat_rewards.append(float(r_arr[i]))

        # Track sparse binary rewards and causal reward dispersion
        self._seen_rewards_sum += float(np.sum(r_arr))
        self._seen_rewards_n += n
        if self._all_binary_rewards and not np.all((r_arr == 0.0) | (r_arr == 1.0)):
            self._all_binary_rewards = False
        b_std = float(np.std(r_arr)) if n >= 4 else float(np.max(np.abs(r_arr)))
        if self._r_scale_n == 0:
            self._r_scale_ema = max(b_std, 1e-2)
        else:
            self._r_scale_ema = 0.92 * self._r_scale_ema + 0.08 * max(b_std, 1e-3)
        self._r_scale_n += n
        is_sparse = self._is_sparse_binary_rewards()
        use_sparse_logit = self._use_sparse_logit()

        X_raw = snap.X
        self._scaler.update(X_raw)
        X_std = self._scaler.transform(X_raw)
        phi_lin = self._phi_linear(X_std)

        self._feedback_batches += 1
        self._confirmed_rows += n

        if snap.metadata.get("mode") == "candidate":
            chosen_cand = np.asarray(snap.metadata.get("chosen_cand", acts), dtype=np.int64)
            pred_base_c = snap.pred_base[np.arange(n), chosen_cand]
            pred_fast_c = snap.pred_fast[np.arange(n), chosen_cand]
        else:
            pred_base_c = snap.pred_base[np.arange(n), acts]
            pred_fast_c = snap.pred_fast[np.arange(n), acts]

        ridge_c = self._backbone.predict_ridge_chosen(X_std, acts)
        lgbm_c = self._backbone.predict_chosen_lgbm(X_raw, acts, ridge_c)
        if use_sparse_logit:
            p_r = np.clip(ridge_c, 1e-3, 1.0 - 1e-3)
            w_r: FloatArray | None = np.maximum(p_r * (1.0 - p_r), 1e-3)
            e_ridge = np.clip((r_arr - p_r) / w_r, -8.0, 8.0)
            p_l = np.clip(lgbm_c, 1e-3, 1.0 - 1e-3)
            w_l: FloatArray | None = np.maximum(p_l * (1.0 - p_l), 1e-3)
            e_lgbm = np.clip((r_arr - p_l) / w_l, -8.0, 8.0)
            p_pos = self._seen_rewards_sum / max(float(self._seen_rewards_n), 1.0)
            if self.config.guard_sparse_binary_wolf:
                cap = max(float(self.config.sparse_binary_hl_cap), 1.0)
                target_hl = 80.0 * min(0.10 / max(p_pos, 1e-3), cap)
                hl_mult = float(
                    np.clip(target_hl / max(float(self.config.residual_halflife_rows), 1.0), 1.0, cap)
                )
            else:
                hl_mult = 1.0
            disable_wolf = self.config.guard_sparse_binary_wolf
        else:
            e_ridge = r_arr - ridge_c
            e_lgbm = r_arr - lgbm_c
            w_r = None
            w_l = None
            hl_mult = 1.0
            disable_wolf = False

        # Auto-CV update on chosen-arm OOS errors
        if is_sparse and self.config.auto_binary_cv_deviance:
            pr_r = np.clip(ridge_c, 1e-6, 1.0 - 1e-6)
            pr_l = np.clip(lgbm_c, 1e-6, 1.0 - 1e-6)
            err_r = -(r_arr * np.log(pr_r) + (1.0 - r_arr) * np.log(1.0 - pr_r))
            err_l = -(r_arr * np.log(pr_l) + (1.0 - r_arr) * np.log(1.0 - pr_l))
        else:
            err_r = (ridge_c - r_arr) ** 2
            err_l = (lgbm_c - r_arr) ** 2
        self._cv.update(
            err_ridge=err_r,
            err_lgbm=err_l,
            err_leaf=err_l if self._leaf_proj.is_fitted else None,
            scale=self._residual.innovation_std,
            n_obs=n,
            has_any_lgbm=self._backbone.has_any_lgbm(),
            leaf_fitted=self._leaf_proj.is_fitted,
            cv_halflife_rows=self.config.cv_halflife_rows,
            cv_min_rows=self.config.cv_min_rows,
            cv_hysteresis=self.config.cv_hysteresis,
            use_fast_auto=self.config.use_fast_auto,
            auto_min_dwell_batches=self.config.auto_min_dwell_batches,
            auto_binary_cv_deviance=self.config.auto_binary_cv_deviance,
            is_sparse_binary_rewards=is_sparse,
            rewards=r_arr,
        )

        # BOCPD + Lag gate + Online residual updates
        expert_now = self._cv.active_expert
        has_lgbm = self._backbone.has_any_lgbm()
        if (
            expert_now == "lgbm+leaf"
            and has_lgbm
            and self._leaf_proj.is_fitted
            and self._residual_nl is not None
        ):
            phi_nl_b = self._phi_nl(X_raw, X_std)
            sig = (
                self._residual_nl.compute_robust_bocpd_signal(
                    phi_nl_b, acts, e_lgbm, disable_wolf=disable_wolf
                )
                if phi_nl_b is not None
                else self._residual.compute_robust_bocpd_signal(
                    phi_lin, acts, e_ridge, disable_wolf=disable_wolf
                )
            )
            e_active = e_lgbm
            res_active: OnlineResidualModel | IMMMultiTimescaleBank = self._residual_nl
            phi_active = phi_nl_b if phi_nl_b is not None else phi_lin
        elif expert_now == "lgbm" and has_lgbm and self._residual_lgbm is not None:
            sig = self._residual_lgbm.compute_robust_bocpd_signal(
                phi_lin, acts, e_lgbm, disable_wolf=disable_wolf
            )
            e_active = e_lgbm
            res_active = self._residual_lgbm
            phi_active = phi_lin
        else:
            sig = self._residual.compute_robust_bocpd_signal(
                phi_lin, acts, e_ridge, disable_wolf=disable_wolf
            )
            e_active = e_ridge
            res_active = self._residual
            phi_active = phi_lin

        cp_state = self.bocpd.update(sig)
        self._last_cp_prob = cp_state.changepoint_prob
        self._gate.update(pred_base_c, pred_fast_c, r_arr, self._residual.innovation_std)

        if self.config.use_online_residual:
            self._residual.update(
                phi_lin,
                acts,
                e_ridge,
                shift_prob=cp_state.changepoint_prob,
                extra_weights=w_r,
                disable_wolf=disable_wolf,
                halflife_mult=hl_mult,
            )
            if self._residual_lgbm is not None and has_lgbm:
                self._residual_lgbm.update(
                    phi_lin,
                    acts,
                    e_lgbm,
                    shift_prob=cp_state.changepoint_prob,
                    extra_weights=w_l,
                    disable_wolf=disable_wolf,
                    halflife_mult=hl_mult,
                )
            if self._residual_nl is not None and self._leaf_proj.is_fitted and has_lgbm:
                phi_nl = self._phi_nl(X_raw, X_std)
                if phi_nl is not None:
                    self._residual_nl.update(
                        phi_nl,
                        acts,
                        e_lgbm,
                        shift_prob=cp_state.changepoint_prob,
                        extra_weights=w_l,
                        disable_wolf=disable_wolf,
                        halflife_mult=hl_mult,
                    )

        if self._immune is not None:
            self._immune.maybe_snapshot(
                self._residual.delta_weights,
                np.mean(phi_lin, axis=0),
                self._feedback_batches,
                self._step_counter,
            )
            germ = self._immune.evaluate_and_germinate(
                phi_active,
                acts,
                e_active,
                res_active.predict_chosen_mean(phi_active, acts),
                res_active.innovation_var,
                self._step_counter,
                shift_hint=cp_state.changepoint_prob,
            )
            if germ is not None:
                self._residual.warm_start_prior(germ, strength=1.0)

        # Store history & maintain slow backbone
        self._hist_X.append(X_raw.copy())
        self._hist_a.append(acts.copy())
        self._hist_r.append(r_arr.copy())
        self._hist_w.append(np.ones(n, dtype=np.float64))
        self._hist_batch_sizes.append(n)
        self._hist_rows += n
        self._trim_history()

        self._maybe_update_backbone(X_std, acts, r_arr, is_sparse)

    def _reanchor_ridge_residual(self, prev_theta: FloatArray) -> None:
        if (
            not self.config.use_online_residual
            or self._residual is None
            or self._backbone is None
            or self.config.backbone_type == "rff"
        ):
            return
        delta_th = self._backbone.theta - prev_theta
        models = (
            list(cast(Any, self._residual)._modes)
            if hasattr(self._residual, "_modes")
            else [self._residual]
        )
        for rm in models:
            rm_any = cast(Any, rm)
            for a in range(self._internal_arms):
                d_a = delta_th[a]
                if float(np.max(np.abs(d_a))) <= 0.0:
                    continue
                g_a = rm_any._precision[a] - rm_any._prior_precision[a]
                rm_any._b[a] = rm_any._b[a] - g_a @ d_a
                rm_any._solve_arm(a)

    def _maybe_update_backbone(
        self, X_std_cur: FloatArray, acts_cur: IntArray, r_cur: FloatArray, is_sparse: bool
    ) -> None:
        if not self.config.use_offline_backbone or self._backbone is None or self._residual is None:
            return
        prev_theta = self._backbone.theta
        # Update L2-regularized Ridge immediately on confirmed feedback; reserve firewall lag for nonlinear trees.
        self._backbone.update_ridge(
            X_std_cur, acts_cur, r_cur, gamma=self._effective_ridge_gamma()
        )
        self._last_refit_hist_idx = len(self._hist_X)

        interval = self._cv.recommended_refit_interval(
            base_every=self.config.backbone_refit_every,
            max_shift_prob=self._last_cp_prob,
            conf_rows=self._confirmed_rows,
            has_any_lgbm=self._backbone.has_any_lgbm(),
            use_fast_auto=self.config.use_fast_auto,
            adaptive_backoff=self.config.adaptive_refit_backoff,
            high_dim=(self._feature_dim or 1) > 32,
        )
        if (self._feedback_batches - self._last_refit_batch) < interval:
            self._reanchor_ridge_residual(prev_theta)
            return

        lag = self.config.firewall_lag_batches if self.config.use_firewall else 0
        end_idx = max(0, len(self._hist_X) - lag)
        if end_idx == 0:
            self._reanchor_ridge_residual(prev_theta)
            return
        X_all = np.vstack(self._hist_X[:end_idx])
        if X_all.shape[0] < int(self.config.backbone_min_rows):
            self._reanchor_ridge_residual(prev_theta)
            return
        a_all = np.concatenate(self._hist_a[:end_idx])
        r_all = np.concatenate(self._hist_r[:end_idx])
        X_std_all = self._scaler.transform(X_all)

        if self.config.tree_residual_only:
            self._backbone.refit_tree_residuals(X_all, X_std_all, a_all, r_all)
            self._last_refit_batch = self._feedback_batches
            self._backbone_gen += 1
            self._reanchor_ridge_residual(prev_theta)
            return

        changed_arms = self._backbone.refit_nonlinear(
            X_all,
            X_std_all,
            a_all,
            r_all,
            update_live_ridge=False,
            is_sparse_binary=is_sparse,
            force_cv=True,
        )
        self._last_refit_batch = self._feedback_batches
        self._backbone_gen += 1
        self._cv.record_refit(bool(changed_arms), self._last_cp_prob)
        self._reanchor_ridge_residual(prev_theta)

        if self.config.use_leaf_embeddings or self.config.auto_allow_leaf_embeddings:
            changed_leaf = self._leaf_proj.fit_from_boosters(
                self._backbone.lgbm_boosters,
                X_all,
                num_leaves_bound=self.config.backbone_num_leaves,
            )
            if changed_leaf:
                self._leaf_gen += 1
                self._pending.reset_nl()
                if not self._leaf_proj.is_fitted:
                    self._cv.reset_leaf()
                elif self._residual_nl is not None:
                    self._residual_nl.reset_arms(list(range(self._internal_arms)))

        # Re-anchor ONLY changed_arms in residual models (preserving unchanged arms bit-identically)
        if changed_arms:
            if self._residual_lgbm is not None:
                self._residual_lgbm.reset_arms(changed_arms)
            if self._residual_nl is not None:
                self._residual_nl.reset_arms(changed_arms)
            if end_idx < len(self._hist_X):
                X_tail = np.vstack(self._hist_X[end_idx:])
                a_tail = np.concatenate(self._hist_a[end_idx:])
                r_tail = np.concatenate(self._hist_r[end_idx:])
                Xs_tail = self._scaler.transform(X_tail)
                base_tail, _ = self._backbone.predict(X_tail, Xs_tail)
                e_tail = r_tail - base_tail[np.arange(X_tail.shape[0]), a_tail]
                if self._residual_lgbm is not None:
                    self._residual_lgbm.update(
                        self._phi_linear(Xs_tail),
                        a_tail,
                        e_tail,
                        only_arms=changed_arms,
                        update_sigma=False,
                    )

    def queue_feedback(self, packet: DecisionPacket, rewards: FloatArray) -> None:
        self.delay_queue.push(packet.t_decision, packet.snapshot, np.asarray(rewards, dtype=np.float64))

    def queue_logged_feedback(
        self,
        packet: DecisionPacket,
        logged_actions: IntArray,
        logged_rewards: FloatArray,
    ) -> None:
        n = packet.snapshot.X.shape[0]
        la = validate_actions(logged_actions, n, self.num_arms, name="logged_actions")
        lr = validate_1d_float(logged_rewards, expected_len=n, name="logged_rewards")
        meta = dict(packet.snapshot.metadata)
        meta["logged_actions"] = la.tolist()
        if self.config.use_pending_hallucination and meta.get("pend_id") is not None:
            self._pending.realign_logged(
                meta["pend_id"],
                packet.snapshot.X,
                la if meta.get("mode") != "candidate" else np.zeros(n, dtype=np.int64),
                meta,
                self._leaf_gen,
                lambda Xr, acts, inc_nl: self._compute_pending_grams(
                    Xr, self._scaler.transform(Xr), acts, inc_nl
                ),
            )
        snap_logged = DecisionSnapshot(
            t_decision=packet.snapshot.t_decision,
            X=packet.snapshot.X,
            actions=la if meta.get("mode") != "candidate" else packet.snapshot.actions,
            pred_base=packet.snapshot.pred_base,
            pred_fast=packet.snapshot.pred_fast,
            pred_full=packet.snapshot.pred_full,
            pred_std=packet.snapshot.pred_std,
            beta_used=packet.snapshot.beta_used,
            cov_shift_t=packet.snapshot.cov_shift_t,
            pred_seasonal=packet.snapshot.pred_seasonal,
            propensities=packet.snapshot.propensities,
            hot_ms=packet.snapshot.hot_ms,
            metadata=meta,
        )
        self.delay_queue.push(packet.t_decision, snap_logged, lr)

    def ingest_ready(self, max_t: int | None = None) -> int:
        ready = self.delay_queue.pop_ready(max_t=max_t)
        for _, snap, fb in ready:
            self._ingest_snapshot_feedback(snap, fb)
        return len(ready)

    def observe_feedback(self, packet: DecisionPacket, rewards: FloatArray) -> int:
        self.queue_feedback(packet, rewards)
        return self.ingest_ready(max_t=packet.t_decision)

    def observe_feedback_batch(
        self, items: Sequence[tuple[DecisionPacket, FloatArray]]
    ) -> int:
        for pkt, rw in items:
            self.queue_feedback(pkt, rw)
        return self.ingest_ready(max_t=None)

    def observe_logged_feedback(
        self,
        packet: DecisionPacket,
        logged_actions: IntArray,
        logged_rewards: FloatArray,
    ) -> int:
        self.queue_logged_feedback(packet, logged_actions, logged_rewards)
        return self.ingest_ready(max_t=packet.t_decision)

    def flush_pending(self) -> int:
        return self.ingest_ready(max_t=None)

    @property
    def active_expert(self) -> str:
        return self._cv.active_expert

    @property
    def leaf_active(self) -> bool:
        return self._cv.leaf_active

    @property
    def delay_confidence(self) -> float:
        return float(1.0 / (1.0 + 0.05 * len(self.delay_queue)))

    @property
    def g_lag(self) -> float:
        return self._gate.g_lag

    @property
    def backbone_refits(self) -> int:
        return 0 if self._backbone is None else self._backbone.refit_count

    @property
    def backbone_generation(self) -> int:
        return self._backbone_gen

    @property
    def immune_germinations(self) -> int:
        return 0 if self._immune is None else self._immune.total_germinations

    @property
    def last_changepoint_prob(self) -> float:
        return self._last_cp_prob

    def incrementality_proof(self) -> IncrementalityProof:
        n_t = len(self._treat_rewards)
        n_h = len(self._holdout_rewards)
        m_t = float(np.mean(self._treat_rewards)) if n_t > 0 else 0.0
        m_h = float(np.mean(self._holdout_rewards)) if n_h > 0 else 0.0
        lift = m_t - m_h
        lift_pct = 100.0 * lift / max(abs(m_h), 1e-9) if n_h > 0 else 0.0
        if n_t < 2 or n_h < 2:
            return IncrementalityProof(
                holdout_frac=float(self.config.holdout_frac),
                treat_n=n_t,
                holdout_n=n_h,
                treat_mean=m_t,
                holdout_mean=m_h,
                lift_abs=lift,
                lift_pct=lift_pct,
                ci95_lo=lift,
                ci95_hi=lift,
                p_value=1.0,
            )
        t_arr = np.asarray(self._treat_rewards, dtype=np.float64)
        h_arr = np.asarray(self._holdout_rewards, dtype=np.float64)
        v_t = float(np.var(t_arr, ddof=1))
        v_h = float(np.var(h_arr, ddof=1))
        se = math.sqrt(max(v_t / n_t + v_h / n_h, 1e-16))
        num = (v_t / n_t + v_h / n_h) ** 2
        den = max(((v_t / n_t) ** 2) / (n_t - 1) + ((v_h / n_h) ** 2) / (n_h - 1), 1e-16)
        df = num / den
        t_crit = float(sp_stats.t.ppf(0.975, df=df))
        res_tt: Any = sp_stats.ttest_ind(t_arr, h_arr, equal_var=False)
        pval = float(res_tt.pvalue) if math.isfinite(float(res_tt.pvalue)) else 1.0
        return IncrementalityProof(
            holdout_frac=float(self.config.holdout_frac),
            treat_n=n_t,
            holdout_n=n_h,
            treat_mean=m_t,
            holdout_mean=m_h,
            lift_abs=lift,
            lift_pct=lift_pct,
            ci95_lo=lift - t_crit * se,
            ci95_hi=lift + t_crit * se,
            p_value=pval,
        )

    def to_state_dict(self) -> dict[str, Any]:
        dq_any = cast(Any, self.delay_queue)
        bocpd_any = cast(Any, self.bocpd)
        dq_items = [
            [int(t_d), int(seq), _serialize_snapshot(item), fb.tolist()]
            for t_d, seq, item, fb in dq_any._heap
        ]
        return {
            "schema_version": 1,
            "config": _serialize_config(self.config),
            "feature_dim": self._feature_dim,
            "scaler": {
                "dim": self._scaler.dim,
                "n": self._scaler.n,
                "mean": self._scaler.mean.tolist(),
                "m2": self._scaler.m2.tolist(),
                "std_clip": self._scaler.std_clip,
            },
            "backbone": None if self._backbone is None else cast(Any, self._backbone).to_state_dict(),
            "leaf_proj": cast(Any, self._leaf_proj).to_state_dict(),
            "cv": cast(Any, self._cv).to_state_dict(),
            "residual": (
                None
                if self._residual is None or isinstance(self._residual, IMMMultiTimescaleBank)
                else cast(Any, self._residual).to_state_dict()
            ),
            "residual_lgbm": None if self._residual_lgbm is None else cast(Any, self._residual_lgbm).to_state_dict(),
            "residual_nl": None if self._residual_nl is None else cast(Any, self._residual_nl).to_state_dict(),
            "gate": cast(Any, self._gate).to_state_dict(),
            "immune": None if self._immune is None else cast(Any, self._immune).to_state_dict(),
            "bocpd": {
                "probs": bocpd_any._probs.tolist(),
                "mu": bocpd_any._mu.tolist(),
                "kappa": bocpd_any._kappa.tolist(),
                "alpha": bocpd_any._alpha.tolist(),
                "beta": bocpd_any._beta.tolist(),
                "ema_mean": bocpd_any._ema_mean,
                "ema_var": bocpd_any._ema_var,
                "n_obs": bocpd_any._n_obs,
            },
            "pending": cast(Any, self._pending).to_state_dict(),
            "delay_queue": {
                "items": dq_items,
                "seq": dq_any._seq,
                "max_pushed_t": dq_any._max_pushed_t,
                "total_pushed": self.delay_queue.total_pushed,
                "total_popped": self.delay_queue.total_popped,
                "last_popped_t": self.delay_queue.last_popped_t,
                "out_of_order_arrivals": self.delay_queue.out_of_order_arrivals,
            },
            "explore_rng": self._explore_rng.bit_generator.state,
            "counters": {
                "total_guardrail_interventions": self.total_guardrail_interventions,
                "step_counter": self._step_counter,
                "feedback_batches": self._feedback_batches,
                "confirmed_rows": self._confirmed_rows,
                "total_decision_rows": self._total_decision_rows,
                "last_pull_row": self._last_pull_row.tolist(),
                "backbone_gen": self._backbone_gen,
                "leaf_gen": self._leaf_gen,
                "last_cp_prob": self._last_cp_prob,
                "last_refit_batch": self._last_refit_batch,
                "next_pend_id": self._next_pend_id,
                "hist_rows": self._hist_rows,
                "last_refit_hist_idx": self._last_refit_hist_idx,
                "seen_rewards_sum": self._seen_rewards_sum,
                "seen_rewards_n": self._seen_rewards_n,
                "all_binary_rewards": self._all_binary_rewards,
                "r_scale_ema": self._r_scale_ema,
                "r_scale_n": self._r_scale_n,
            },
            "history": {
                "X": [x.tolist() for x in self._hist_X],
                "a": [a.tolist() for a in self._hist_a],
                "r": [r.tolist() for r in self._hist_r],
                "w": [w.tolist() for w in self._hist_w],
                "batch_sizes": list(self._hist_batch_sizes),
            },
            "holdout": {
                "treat_rewards": list(self._treat_rewards),
                "holdout_rewards": list(self._holdout_rewards),
            },
        }

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        constraint_filter: ConstraintFilter | None = None,
    ) -> TheseusEngine:
        if int(state.get("schema_version", 0)) != 1:
            raise ValueError(f"Unsupported schema_version: {state.get('schema_version')}")
        cfg = _deserialize_config(state["config"])
        eng = cls(cfg, constraint_filter=constraint_filter)

        sc_d = state["scaler"]
        eng._scaler = OnlineFeatureScaler(dim=sc_d["dim"], std_clip=float(sc_d["std_clip"]))
        eng._scaler.n = int(sc_d["n"])
        eng._scaler.mean = np.asarray(sc_d["mean"], dtype=np.float64)
        eng._scaler.m2 = np.asarray(sc_d["m2"], dtype=np.float64)
        eng._feature_dim = state["feature_dim"]

        if state["backbone"] is not None:
            eng._backbone = cast(Any, PluggableSlowBackbone).from_state_dict(state["backbone"], cfg)
        eng._leaf_proj = cast(Any, GBDTLeafProjector).from_state_dict(state["leaf_proj"])
        eng._cv = cast(Any, AutoCVController).from_state_dict(state["cv"])

        if state["residual"] is not None:
            eng._residual = cast(Any, OnlineResidualModel).from_state_dict(state["residual"], eng._res_cfg)
        if state["residual_lgbm"] is not None:
            eng._residual_lgbm = cast(Any, OnlineResidualModel).from_state_dict(
                state["residual_lgbm"], eng._res_cfg
            )
        if state["residual_nl"] is not None:
            eng._residual_nl = cast(Any, OnlineResidualModel).from_state_dict(
                state["residual_nl"], eng._res_cfg
            )
        eng._gate = cast(Any, LagCalibrationGate).from_state_dict(
            state["gate"],
            LagGateConfig(
                use_lag_gate=cfg.use_lag_gate,
                gate_halflife_rows=cfg.gate_halflife_rows,
                gate_prior_weight=cfg.gate_prior_weight,
                gate_init=cfg.gate_init,
            ),
        )
        if state["immune"] is not None:
            eng._immune = cast(Any, DormantImmuneMemory).from_state_dict(
                state["immune"],
                ImmuneMemoryConfig(bf_threshold=cfg.immune_bf_threshold),
            )

        bd = state["bocpd"]
        bocpd_any = cast(Any, eng.bocpd)
        bocpd_any._probs = np.asarray(bd["probs"], dtype=np.float64)
        bocpd_any._mu = np.asarray(bd["mu"], dtype=np.float64)
        bocpd_any._kappa = np.asarray(bd["kappa"], dtype=np.float64)
        bocpd_any._alpha = np.asarray(bd["alpha"], dtype=np.float64)
        bocpd_any._beta = np.asarray(bd["beta"], dtype=np.float64)
        bocpd_any._ema_mean = float(bd["ema_mean"])
        bocpd_any._ema_var = float(bd["ema_var"])
        bocpd_any._n_obs = int(bd["n_obs"])

        eng._pending = cast(Any, PendingGramTracker).from_state_dict(state["pending"])

        dq = state["delay_queue"]
        dq_any = cast(Any, eng.delay_queue)
        dq_any._heap = [
            (
                int(t_d),
                int(seq),
                _deserialize_snapshot(snap_d),
                np.asarray(fb_l, dtype=np.float64),
            )
            for t_d, seq, snap_d, fb_l in dq["items"]
        ]
        dq_any._seq = int(dq["seq"])
        dq_any._max_pushed_t = dq["max_pushed_t"]
        eng.delay_queue.total_pushed = int(dq["total_pushed"])
        eng.delay_queue.total_popped = int(dq["total_popped"])
        eng.delay_queue.last_popped_t = dq["last_popped_t"]
        eng.delay_queue.out_of_order_arrivals = int(dq["out_of_order_arrivals"])

        eng._explore_rng.bit_generator.state = state["explore_rng"]
        cnt = state["counters"]
        eng.total_guardrail_interventions = int(cnt["total_guardrail_interventions"])
        eng._step_counter = int(cnt["step_counter"])
        eng._feedback_batches = int(cnt["feedback_batches"])
        eng._confirmed_rows = int(cnt["confirmed_rows"])
        eng._total_decision_rows = int(cnt.get("total_decision_rows", 0))
        eng._last_pull_row = (
            np.asarray(cnt["last_pull_row"], dtype=np.int64)
            if "last_pull_row" in cnt
            else np.zeros(eng._internal_arms, dtype=np.int64)
        )
        eng._backbone_gen = int(cnt["backbone_gen"])
        eng._leaf_gen = int(cnt["leaf_gen"])
        eng._last_cp_prob = float(cnt["last_cp_prob"])
        eng._last_refit_batch = int(cnt["last_refit_batch"])
        eng._next_pend_id = int(cnt["next_pend_id"])
        eng._hist_rows = int(cnt["hist_rows"])
        eng._last_refit_hist_idx = int(cnt["last_refit_hist_idx"])
        eng._seen_rewards_sum = float(cnt["seen_rewards_sum"])
        eng._seen_rewards_n = int(cnt["seen_rewards_n"])
        eng._all_binary_rewards = bool(cnt["all_binary_rewards"])
        eng._r_scale_ema = float(cnt.get("r_scale_ema", 1.0))
        eng._r_scale_n = int(cnt.get("r_scale_n", 0))

        hist = state["history"]
        eng._hist_X = [np.asarray(x, dtype=np.float64) for x in hist["X"]]
        eng._hist_a = [np.asarray(a, dtype=np.int64) for a in hist["a"]]
        eng._hist_r = [np.asarray(r, dtype=np.float64) for r in hist["r"]]
        eng._hist_w = [np.asarray(w, dtype=np.float64) for w in hist["w"]]
        eng._hist_batch_sizes = [int(b) for b in hist["batch_sizes"]]

        ho = state["holdout"]
        eng._treat_rewards = [float(x) for x in ho["treat_rewards"]]
        eng._holdout_rewards = [float(x) for x in ho["holdout_rewards"]]
        return eng
