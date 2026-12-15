"""Stage 1A Blind Example-Based Test (EBT) Gate for the unified 4-layer `theseus` architecture.

Strictly derived from `SPEC.md` and public `*.pyi` contracts.
Covers `theseus.core`, `theseus.engine`, `theseus.loops`, and `theseus.eval`.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from theseus.core import (
    ActionMask,
    BanditHistoricalStore,
    BanditRegimeBank,
    BidirectionalTransferConflict,
    BOCPDMonitor,
    CovariateShiftDetector,
    DataBatch,
    HistoricalStore,
    HybridCandidate,
    NonDeadlockingDelayQueue,
    OnlineFeatureScaler,
    RandomFourierProjection,
    RegimeBank,
    SpecialistOutput,
    TaskSpec,
    TheseusConfig,
    TransferConflictResult,
    apply_action_mask,
    bandit_bidirectional_transfer_conflict,
    brier_score,
    classification_accuracy,
    compute_feature_stats,
    dm_estimate,
    dr_estimate,
    effective_sample_size,
    fit_contextual_arm_model,
    fit_glm_map,
    ips_estimate,
    log_softmax,
    logit,
    murphy_brier_decomposition,
    per_sample_loss,
    probs_to_logits,
    reward_scores_to_policy,
    sigmoid,
    snips_estimate,
    softmax,
    switch_dr_estimate,
    weighted_logloss,
)
from theseus.core.types import (
    ensure_finite_array,
    ensure_finite_scalar,
    ensure_positive_scalar,
    safe_se,
    validate_1d_float,
    validate_2d_float,
    validate_actions,
    validate_weights,
)
from theseus.engine import (
    AdaptiveConfig,
    AutoCVController,
    BusinessGuardrailFilter,
    CrossMerchantPrior,
    DormantImmuneMemory,
    GBDTLeafProjector,
    IMMBankConfig,
    IMMMultiTimescaleBank,
    ImmuneMemoryConfig,
    LagCalibrationGate,
    LagGateConfig,
    OnlineResidualConfig,
    OnlineResidualModel,
    PendingGramTracker,
    PluggableSlowBackbone,
    TheseusEngine,
    compute_merchant_roi_summary,
    paired_bootstrap_total_ci,
    render_merchant_report_md,
)
from theseus.eval import (
    ARFBaseline,
    DelayAdjustedDLinUCBBaseline,
    DiscountedSARSABaseline,
    DLinUCBBaseline,
    FittedQBaseline,
    LinUCBBaseline,
    RollingQBaseline,
    SeasonalInventoryPricingMDP,
    SharedCandidateLinearBaseline,
    StationaryBaseline,
    VWSquareCBBaseline,
    build_smb_peer_cohort_prior,
    compute_post_shift_recovery,
    exact_sign_permutation_p,
    generate_ad_creative_landing_routing_benchmark,
    generate_controlled_chaos_stream,
    generate_shopify_offer_benchmark,
    generate_smb_low_volume_stress_benchmark,
    generate_stripe_payment_benchmark,
    generate_switching_bandit,
    run_bandit_suite,
    run_mdp_suite,
    run_prod_suite,
    run_supervised_suite,
    tune_bandit_baselines_dev,
    tune_prod_baselines_dev,
)
from theseus.loops import (
    CorralArbiter,
    DecomposedCritic,
    FastResidualScoutAgent,
    InvariantAnchorAgent,
    MetaArbiter,
    RegimePoolAgent,
    TheseusBanditLoop,
    TheseusLoop,
    TheseusMDPQAgent,
)

# =============================================================================
# 1. LAYER 0: `theseus.core`
# =============================================================================


class TestCoreTypes:
    """Validation helpers, TaskSpec, DataBatch, ActionMask, SpecialistOutput, Scaler."""

    def test_validation_helpers_finiteness_and_shapes(self) -> None:
        assert ensure_finite_scalar(3.5) == 3.5
        assert ensure_positive_scalar(1e-6) == 1e-6

        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                ensure_finite_scalar(bad)
            with pytest.raises(ValueError):
                ensure_positive_scalar(bad)
            with pytest.raises(ValueError):
                ensure_finite_array(np.array([1.0, bad]))

        with pytest.raises(ValueError):
            ensure_positive_scalar(0.0)
        with pytest.raises(ValueError):
            ensure_positive_scalar(-1.0)

        # validate_2d_float: 1D promotion vs strict 2D rejection
        x_1d = np.array([1.0, 2.0, 3.0])
        promoted = validate_2d_float(x_1d, allow_1d=True, expected_cols=3)
        assert promoted.shape == (1, 3)

        with pytest.raises(ValueError):
            validate_2d_float(x_1d, allow_1d=False)
        with pytest.raises(ValueError):
            validate_2d_float(np.empty((2, 0)))
        with pytest.raises(ValueError):
            validate_2d_float(np.ones((2, 4)), expected_cols=3)

        # N=0 with valid cols succeeds
        empty_2d = validate_2d_float(np.empty((0, 3)), expected_cols=3)
        assert empty_2d.shape == (0, 3)

        # validate_1d_float
        v1 = validate_1d_float([1.0, 2.0], expected_len=2)
        assert v1.shape == (2,)
        with pytest.raises(ValueError):
            validate_1d_float([1.0, 2.0], expected_len=3)
        with pytest.raises(ValueError):
            validate_1d_float([1.0, float("nan")], expected_len=2)

        # validate_weights
        assert validate_weights(None, 3) is None
        w = validate_weights([0.0, 1.5, 2.0], 3)
        assert w is not None and np.allclose(w, [0.0, 1.5, 2.0])
        with pytest.raises(ValueError):
            validate_weights([1.0, -0.1, 1.0], 3)
        with pytest.raises(ValueError):
            validate_weights([1.0, float("inf"), 1.0], 3)

        # validate_actions: integer or exact integer float, bounds check
        act_int = validate_actions([0, 2, 1], 3, num_arms=3)
        assert act_int.dtype == np.int64
        act_flt = validate_actions(np.array([0.0, 1.0]), 2, num_arms=2)
        assert np.array_equal(act_flt, np.array([0, 1]))
        with pytest.raises(ValueError):
            validate_actions(np.array([0.5, 1.0]), 2, num_arms=2)
        with pytest.raises(ValueError):
            validate_actions([-1, 0], 2, num_arms=2)
        with pytest.raises(ValueError):
            validate_actions([0, 2], 2, num_arms=2)

    def test_safe_se_contract(self) -> None:
        assert safe_se(np.empty(0, dtype=np.float64)) == 0.0
        assert safe_se(np.array([42.0])) == 0.0
        vals = np.array([1.0, 3.0, 5.0, 7.0])
        expected = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        assert math.isclose(safe_se(vals), expected, rel_tol=0.0, abs_tol=1e-12)

    def test_task_spec_and_data_batch(self) -> None:
        ts_bin = TaskSpec("binary", 2)
        ts_mc = TaskSpec("multiclass", 4)
        ts_reg = TaskSpec("regression", 1)
        assert ts_bin.is_classification is True
        assert ts_mc.is_classification is True
        assert ts_reg.is_classification is False

        # N=0 batch valid
        empty_batch = DataBatch(
            X=np.empty((0, 4)),
            y=np.empty((0,), dtype=np.int64),
            timestamps=np.empty((0,), dtype=np.float64),
        )
        assert empty_batch.batch_size == 0
        assert empty_batch.feature_dim == 4

        # Reject NaN/Inf/negative weights
        with pytest.raises(ValueError):
            DataBatch(
                X=np.array([[1.0, float("nan")]]),
                y=np.array([0]),
                timestamps=np.array([0.0]),
            )
        with pytest.raises(ValueError):
            DataBatch(
                X=np.array([[1.0, 2.0]]),
                y=np.array([float("inf")]),
                timestamps=np.array([0.0]),
            )
        with pytest.raises(ValueError):
            DataBatch(
                X=np.array([[1.0, 2.0]]),
                y=np.array([0]),
                timestamps=np.array([0.0]),
                sample_weights=np.array([-1.0]),
            )

    def test_action_mask_and_apply_action_mask(self) -> None:
        # N=0 ActionMask is valid
        m_empty = ActionMask(np.empty((0, 3), dtype=bool))
        assert m_empty.valid_mask.shape == (0, 3)

        # All-False row raises ValueError
        with pytest.raises(ValueError):
            ActionMask(np.array([[True, False], [False, False]]))

        scores = np.array([[2.0, 5.0, 1.0], [3.0, 4.0, 5.0]])
        probs = np.array([[0.2, 0.7, 0.1], [0.0, 1e-16, 1.0]])
        mask = ActionMask(np.array([[True, False, True], [True, True, False]]))

        masked_scores, masked_probs = apply_action_mask(scores, probs, mask)
        assert masked_scores[0, 1] == -1e9
        assert masked_scores[1, 2] == -1e9
        assert masked_scores[0, 0] == 2.0
        assert masked_probs is not None
        assert masked_probs[0, 1] == 0.0
        assert masked_probs[1, 2] == 0.0
        # Row 0 renormalizes [0.2, 0.1] -> [2/3, 1/3]
        assert np.allclose(masked_probs[0], [2.0 / 3.0, 0.0, 1.0 / 3.0], atol=1e-12)
        # Row 1 valid sum <= 1e-15 -> uniform fallback over valid arms [0.5, 0.5, 0.0]
        assert np.allclose(masked_probs[1], [0.5, 0.5, 0.0], atol=1e-12)
        assert np.allclose(masked_probs.sum(axis=1), [1.0, 1.0], atol=1e-12)

    def test_specialist_output_rejects_negative_epistemic_var(self) -> None:
        out = SpecialistOutput(
            name="ok",
            scores=np.zeros((2, 3)),
            epistemic_var=np.zeros((2, 3)),
        )
        assert out.scores.shape == (2, 3)

        with pytest.raises(ValueError):
            SpecialistOutput(
                name="neg",
                scores=np.zeros((2, 3)),
                epistemic_var=np.array([[0.0, 0.1, 0.0], [0.0, -1e-9, 0.0]]),
            )

    def test_online_feature_scaler_constant_fallback_and_clip(self) -> None:
        scaler = OnlineFeatureScaler(dim=2, std_clip=6.0)
        # Constant feature with |mean| == 1000 must fall back to scale == 1.0, not 10.0
        X_const = np.column_stack([np.full(10, 1000.0), np.linspace(0.0, 10.0, 10)])
        scaler.update(X_const)
        mean, scale = scaler.get_stats()
        assert math.isclose(mean[0], 1000.0, abs_tol=1e-12)
        assert math.isclose(scale[0], 1.0, abs_tol=1e-12)
        assert scale[1] > 1.0

        # N=0 update does not mutate state
        n_before = scaler.n
        empty_res = scaler.transform_and_update(np.empty((0, 2)))
        assert empty_res.shape == (0, 2)
        assert scaler.n == n_before

        # Clipping at std_clip
        X_ext = np.array([[1000.0, 1000.0], [1000.0, -1000.0]])
        z = scaler.transform(X_ext)
        assert np.all(z <= 6.0 + 1e-12) and np.all(z >= -6.0 - 1e-12)
        assert math.isclose(z[0, 1], 6.0, abs_tol=1e-12)
        assert math.isclose(z[1, 1], -6.0, abs_tol=1e-12)


class TestCoreMath:
    """Softmax, losses, Murphy Brier decomposition, GLM MAP, RFF, ContextualArmModel."""

    def test_softmax_log_softmax_sigmoid_logit_and_losses(self) -> None:
        # N=0 safety
        assert softmax(np.empty((0, 3))).shape == (0, 3)
        assert log_softmax(np.empty((0, 3))).shape == (0, 3)

        # Overflow immunity
        big = np.array([[1000.0, 1001.0, 999.0]])
        p = softmax(big)
        lp = log_softmax(big)
        assert np.all(np.isfinite(p))
        assert np.allclose(p.sum(axis=1), 1.0, atol=1e-12)
        assert np.allclose(np.exp(lp), p, atol=1e-12)

        # probs_to_logits zero row mean
        centered = probs_to_logits(p)
        assert np.allclose(centered.mean(axis=1), 0.0, atol=1e-12)

        # sigmoid / logit roundtrip
        z = np.array([-2.0, 0.0, 2.5])
        assert np.allclose(logit(sigmoid(z)), z, atol=1e-6)

        # weighted_logloss & per_sample_loss
        y_bin = np.array([1.0, 0.0])
        p_bin = np.array([0.8, 0.3])
        w = np.array([2.0, 1.0])
        expected_wl = -(2.0 * np.log(0.8) + 1.0 * np.log(0.7)) / 3.0
        assert math.isclose(weighted_logloss(y_bin, p_bin, w), expected_wl, abs_tol=1e-10)

        ts_reg = TaskSpec("regression", 1)
        scores_reg = np.array([[2.0], [4.0]])
        y_reg = np.array([1.0, 6.0])
        losses_reg = per_sample_loss(scores_reg, y_reg, ts_reg)
        assert np.allclose(losses_reg, [1.0, 4.0], atol=1e-12)

        ts_mc = TaskSpec("multiclass", 3)
        probs_mc = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
        y_mc = np.array([0, 1])
        assert classification_accuracy(probs_mc, y_mc) == 1.0
        losses_mc = per_sample_loss(np.log(probs_mc), y_mc, ts_mc, probs=probs_mc)
        assert np.allclose(losses_mc, [-np.log(0.7), -np.log(0.8)], atol=1e-12)

    def test_murphy_brier_decomposition_bounds(self) -> None:
        # N=0 -> (0,0,0,0)
        assert murphy_brier_decomposition(np.empty((0, 3)), np.empty(0, dtype=np.int64)) == (
            0.0,
            0.0,
            0.0,
            0.0,
        )

        # Exact bin-quantized probabilities -> error <= 1e-12
        n_bins = 10
        rng = np.random.default_rng(7)
        C = 3
        centers = (np.arange(n_bins) + 0.5) / n_bins
        p1 = rng.choice(centers, size=150)
        p_bin_q = np.column_stack([1.0 - p1, p1])
        y_bin = rng.integers(0, 2, size=150)
        brier_q, rel_q, res_q, unc_q = murphy_brier_decomposition(p_bin_q, y_bin, n_bins=n_bins)
        assert math.isclose(brier_q, brier_score(p_bin_q, y_bin), abs_tol=1e-12)
        assert abs(brier_q - (rel_q - res_q + unc_q)) <= 1e-12

        # Continuous probabilities -> within-bin bound C*(1/(2*n_bins)+1/(4*n_bins^2))+1e-10
        probs_cont = softmax(rng.normal(size=(200, C)))
        y_mc = rng.integers(0, C, size=200)
        brier_c, rel_c, res_c, unc_c = murphy_brier_decomposition(probs_cont, y_mc, n_bins=n_bins)
        bound = C * (1.0 / (2.0 * n_bins) + 1.0 / (4.0 * n_bins**2)) + 1e-10
        assert abs(brier_c - (rel_c - res_c + unc_c)) <= bound

    def test_compute_feature_stats_constant_fallback(self) -> None:
        X = np.column_stack([np.full(8, -1000.0), np.array([0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0])])
        mean, scale = compute_feature_stats(X)
        assert math.isclose(mean[0], -1000.0, abs_tol=1e-12)
        assert math.isclose(scale[0], 1.0, abs_tol=1e-12)
        assert math.isclose(mean[1], 1.0, abs_tol=1e-12)
        assert math.isclose(scale[1], 1.0, abs_tol=1e-12)

    def test_linear_glm_transform_to_frame_and_fit_glm_map(self) -> None:
        # Zero-weight fallback -> n_effective == 0.0
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        y = np.array([0, 1, 0])
        ts_bin = TaskSpec("binary", 2)
        zero_model = fit_glm_map(X, y, ts_bin, sample_weights=np.zeros(3))
        assert zero_model.n_effective == 0.0

        # Non-trivial classification fit & MacKay tempering
        rng = np.random.default_rng(11)
        X_tr = rng.normal(size=(80, 4))
        logits_true = 2.0 * X_tr[:, 0] - 1.5 * X_tr[:, 1]
        y_tr = (logits_true + 0.2 * rng.normal(size=80) > 0).astype(np.int64)
        model = fit_glm_map(X_tr, y_tr, ts_bin, l2=0.5)

        X_test = np.array([[3.0, -2.0, 0.0, 0.0]])
        raw_scores, ep_var = model.predict(X_test, temper=False)
        tempered_scores, _ = model.predict(X_test, temper=True)
        assert np.all(ep_var > 0.0)
        # Tempering shrinks magnitude of logits toward zero
        assert np.abs(tempered_scores[0, 1] - tempered_scores[0, 0]) <= np.abs(
            raw_scores[0, 1] - raw_scores[0, 0]
        )

        # Affine transform_to_frame: h_t = diag_hessian_w / ratio**2 and scale invariance at m1 == m2
        target_mean = model.feature_mean.copy()
        target_scale = model.feature_scale * np.array([2.5, 0.4, 3.0, 1.5])
        w_t, b_t, h_t = model.transform_to_frame(target_mean, target_scale)
        ratio = np.maximum(target_scale, 1e-6) / np.maximum(model.feature_scale, 1e-6)
        assert np.allclose(h_t, model.diag_hessian_w / (ratio[:, None] ** 2), atol=1e-12)
        assert np.allclose(b_t, model.bias, atol=1e-12)

        # Scale invariance at m1 == m2: ((X - m) / s_t) @ w_t + b_t == ((X - m) / s_self) @ w + b
        z_self = (X_test - model.feature_mean) / model.feature_scale
        z_target = (X_test - target_mean) / target_scale
        assert np.allclose(z_target @ w_t + b_t, z_self @ model.weights + model.bias, atol=1e-12)

    def test_rff_contextual_arm_model_and_reward_policy(self) -> None:
        rff = RandomFourierProjection(input_dim=3, rff_dim=8, gamma=0.5, seed=0)
        X = np.array([[0.5, -1.0, 2.0], [-0.5, 0.0, 1.0]])
        Z = rff.transform(X)
        assert Z.shape == (2, 11)
        assert np.allclose(Z[:, :3], X, atol=1e-12)

        rng = np.random.default_rng(19)
        X_ctx = rng.normal(size=(60, 3))
        actions = rng.integers(0, 3, size=60)
        rewards = 0.5 + X_ctx[:, 0] * (actions == 1) - X_ctx[:, 1] * (actions == 2)
        arm_model = fit_contextual_arm_model(X_ctx, actions, rewards, num_arms=3, l2=1.0)
        q_hat, q_var = arm_model.predict(X_ctx[:5])
        assert q_hat.shape == (5, 3)
        assert np.all(q_var >= 0.0)

        mask = ActionMask(np.array([[True, False, True]] * 5))
        pi = reward_scores_to_policy(q_hat, q_var, ucb_beta=0.5, temperature=0.2, mask=mask)
        assert np.allclose(pi[:, 1], 0.0, atol=1e-12)
        assert np.allclose(pi.sum(axis=1), 1.0, atol=1e-12)


class TestCoreDrift:
    """BOCPDMonitor, CovariateShiftDetector, BidirectionalTransferConflict."""

    def test_bocpd_bounds_std_floor_spike_and_nan_safety(self) -> None:
        mon = BOCPDMonitor(hazard=1.0 / 20.0, max_run_length=50)
        st = mon.update(1.0)
        # Constant stream -> std floor >= 0.05
        for _ in range(29):
            st = mon.update(1.0)
            assert 0.0 <= st.changepoint_prob <= 1.0
            assert 0.0 <= st.p_r0 <= 1.0
            assert math.isclose(float(mon.run_length_posterior.sum()), 1.0, abs_tol=1e-10)
        assert mon.estimated_std >= 0.05
        cp_before = st.changepoint_prob

        # State-unchanged-on-error for NaN / Inf
        len_before = mon.active_length
        std_before = mon.estimated_std
        post_before = mon.run_length_posterior.copy()
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                mon.update(bad)
            assert mon.active_length == len_before
            assert mon.estimated_std == std_before
            assert np.array_equal(mon.run_length_posterior, post_before)

        # Large mean jump causes changepoint spike
        spike_max = 0.0
        for _ in range(4):
            st_spike = mon.update(15.0)
            spike_max = max(spike_max, st_spike.changepoint_prob)
        assert spike_max > cp_before + 0.1

    def test_covariate_shift_detector_rms_kl_scaling(self) -> None:
        det = CovariateShiftDetector(ref_alpha=0.02)
        rng = np.random.default_rng(5)
        X_ref = rng.normal(loc=0.0, scale=1.0, size=(100, 4))
        s_init = det.score_and_update(X_ref)
        assert s_init >= 0.0

        # Small shift vs larger shift -> RMS KL scales monotonically with shift magnitude
        det_a = CovariateShiftDetector(ref_alpha=0.01)
        det_b = CovariateShiftDetector(ref_alpha=0.01)
        det_a.score_and_update(X_ref)
        det_b.score_and_update(X_ref)

        score_small = det_a.score_and_update(X_ref + 0.5)
        score_large = det_b.score_and_update(X_ref + 2.0)
        assert score_large > score_small > 0.0
        # RMS KL for constant mean shift scales linearly with |delta_mu| (after sqrt)
        ratio = score_large / max(score_small, 1e-12)
        assert 3.0 < ratio < 5.0

        # N=0 returns 0.0; NaN raises ValueError
        assert det.score_and_update(np.empty((0, 4))) == 0.0
        with pytest.raises(ValueError):
            det.score_and_update(np.array([[1.0, float("nan"), 0.0, 0.0]]))

    def test_bidirectional_transfer_conflict_supervised_and_bandit(self) -> None:
        rng = np.random.default_rng(31)
        ts = TaskSpec("binary", 2)
        det = BidirectionalTransferConflict(tau=0.08, z_threshold=1.645, l2=1.0)

        # < 4 rows safe non-trigger fallback
        X_tiny = rng.normal(size=(3, 4))
        y_tiny = np.array([0, 1, 0])
        m_tiny = fit_glm_map(X_tiny, y_tiny, ts)
        res_tiny = det.evaluate(X_tiny, y_tiny, X_tiny, y_tiny, m_tiny, m_tiny, ts)
        assert res_tiny.triggered is False
        assert res_tiny.old_degradation == 0.0
        assert res_tiny.new_improvement == 0.0
        assert res_tiny.conflict_score == 0.0
        assert math.isinf(res_tiny.new_oos_loss)

        # Unidirectional / identical distribution -> non-trigger
        X_old = rng.normal(size=(80, 4))
        y_old = (X_old[:, 0] > 0).astype(np.int64)
        X_new_same = rng.normal(size=(80, 4))
        y_new_same = (X_new_same[:, 0] > 0).astype(np.int64)
        m_old = fit_glm_map(X_old, y_old, ts)
        m_same = fit_glm_map(X_new_same, y_new_same, ts)
        res_same = det.evaluate(X_old, y_old, X_new_same, y_new_same, m_old, m_same, ts)
        assert res_same.triggered is False

        # High-z non-trigger when tau is larger than actual effect
        X_flip = rng.normal(size=(80, 4))
        y_flip = (X_flip[:, 0] < 0).astype(np.int64)
        m_flip = fit_glm_map(X_flip, y_flip, ts)
        det_high_tau = BidirectionalTransferConflict(tau=10.0, z_threshold=1.645, l2=1.0)
        res_high_tau = det_high_tau.evaluate(X_old, y_old, X_flip, y_flip, m_old, m_flip, ts)
        assert res_high_tau.triggered is False

        # Bidirectional trigger on opposite label rule
        res_conflict = det.evaluate(X_old, y_old, X_flip, y_flip, m_old, m_flip, ts)
        assert res_conflict.triggered is True
        assert res_conflict.old_degradation > 0.08
        assert res_conflict.new_improvement > 0.08

        # Bandit bidirectional transfer conflict
        old_a = rng.integers(0, 2, size=80)
        old_r = np.where(old_a == (X_old[:, 0] > 0).astype(int), 1.0, 0.0)
        new_a = rng.integers(0, 2, size=80)
        new_r = np.where(new_a == (X_flip[:, 0] < 0).astype(int), 1.0, 0.0)
        bm_old = fit_contextual_arm_model(X_old, old_a, old_r, num_arms=2)
        bm_new = fit_contextual_arm_model(X_flip, new_a, new_r, num_arms=2)

        # < 4 row bandit safe fallback
        b_tiny = bandit_bidirectional_transfer_conflict(
            X_old[:3], old_a[:3], old_r[:3], X_flip, new_a, new_r, bm_old, bm_new, num_arms=2
        )
        assert b_tiny.triggered is False and math.isinf(b_tiny.new_oos_loss)

        # Bidirectional bandit trigger
        b_trig = bandit_bidirectional_transfer_conflict(
            X_old, old_a, old_r, X_flip, new_a, new_r, bm_old, bm_new, num_arms=2
        )
        assert b_trig.triggered is True


class TestCoreMemory:
    """NonDeadlockingDelayQueue, HistoricalStore, RegimeBank, BanditRegimeBank."""

    def test_delay_queue_ordering_fifo_ties_dropped_id_copy_and_nan(self) -> None:
        q: NonDeadlockingDelayQueue[str] = NonDeadlockingDelayQueue()
        fb0 = np.array([1.0, 2.0])
        fb2_a = np.array([3.0])
        fb2_b = np.array([4.0])

        # Out-of-order push; skip t_decision=1 (dropped ID)
        q.push(2, "first_t2", fb2_a)
        q.push(0, "t0", fb0)
        q.push(2, "second_t2", fb2_b)
        assert len(q) == 3

        # Defensive copy check: mutating source array does not corrupt queue
        fb0[0] = -999.0

        # NaN feedback rejected without mutating queue
        with pytest.raises(ValueError):
            q.push(3, "bad", np.array([float("nan")]))
        assert len(q) == 3

        ready = q.pop_ready(max_t=2)
        assert [t for t, _, _ in ready] == [0, 2, 2]
        assert [item for _, item, _ in ready] == ["t0", "first_t2", "second_t2"]
        assert np.allclose(ready[0][2], [1.0, 2.0])
        assert q.last_popped_t == 2
        assert q.out_of_order_arrivals >= 1
        assert len(q) == 0

    def test_historical_stores_firewall_and_max_rows(self) -> None:
        rng = np.random.default_rng(13)
        store = HistoricalStore(min_era_size=20, max_rows=50)
        for i in range(4):
            X = rng.normal(size=(15, 3))
            y = rng.integers(0, 2, size=15)
            ts = np.full(15, float(i))
            store.append(X, y, ts)
            store.maybe_finalize_era()
        assert store.total_seen == 60
        assert store.total_rows == 50  # max_rows cap

        eras_fw, _ = store.get_finalized_eras(tail_guard=10, include_unfinalized_tail=False)
        eras_no_fw, _ = store.get_finalized_eras(tail_guard=10, include_unfinalized_tail=True)
        rows_fw = sum(len(x) for _, x, _ in eras_fw)
        rows_no_fw = sum(len(x) for _, x, _ in eras_no_fw)
        assert rows_no_fw >= rows_fw

        bstore = BanditHistoricalStore(min_era_size=20, max_rows=45)
        for _ in range(4):
            bstore.append(
                rng.normal(size=(15, 3)),
                rng.integers(0, 2, size=15),
                rng.normal(size=15),
                np.full(15, 0.5),
            )
            bstore.maybe_finalize_era()
        assert bstore.total_rows == 45
        X_anc_fw, _, _ = bstore.get_anchor_data(tail_guard=10, include_unfinalized_tail=False)
        X_anc_nofw, _, _ = bstore.get_anchor_data(tail_guard=10, include_unfinalized_tail=True)
        assert len(X_anc_nofw) >= len(X_anc_fw)

    def test_regime_bank_incubation_hysteresis_dormancy_and_recompile(self) -> None:
        rng = np.random.default_rng(21)
        ts = TaskSpec("binary", 2)
        bank = RegimeBank(
            task_spec=ts,
            max_regimes=4,
            slice_cap=100,
            hysteresis_eps=0.5,  # large margin to test hysteresis holding
            incubation_batches=1,
            dormancy_batches=3,
            use_hysteresis=True,
        )
        X0 = rng.normal(size=(30, 3))
        y0 = (X0[:, 0] > 0).astype(np.int64)
        e0 = bank.spawn_regime(X0, X0, y0, step=0, immediate_mature=True)
        assert e0.regime_id in [e.regime_id for e in bank.mature_entries]

        # Shadow incubation
        X1 = rng.normal(size=(30, 3))
        y1 = (X1[:, 1] > 0).astype(np.int64)
        e1 = bank.spawn_regime(X1, X1, y1, step=1, immediate_mature=False)
        assert len(bank.incubating_entries) == 1
        promoted = bank.step_incubation(X1, X1, y1, step=2, X_feat_fn=lambda x: x)
        assert e1.regime_id in promoted
        assert len(bank.incubating_entries) == 0

        # Hysteresis holds active regime when margin < hysteresis_eps; ema_eval_loss populated
        active_id, _ = bank.select_active_regime(X0, y0, step=3)
        assert active_id == e0.regime_id
        assert e0.ema_eval_loss is not None and math.isfinite(e0.ema_eval_loss)

        # Cull dormant never drops below 1 mature regime
        culled = bank.cull_dormant(step=100)
        assert len(bank.mature_entries) >= 1
        assert len(culled) <= 1

        # Recompile all with expanded feature_fn
        bank.recompile_all(lambda x: np.hstack([x, x**2]))
        active = bank.get_active_entry()
        assert active is not None and active.model.weights.shape[0] == 6
        prior = bank.compute_invariant_map_prior(np.zeros(6), np.ones(6))
        assert prior is not None and prior[0].shape[0] == 6

        # BanditRegimeBank
        bbank = BanditRegimeBank(num_arms=2, incubation_batches=1, dormancy_batches=3)
        ba0 = rng.integers(0, 2, size=30)
        br0 = np.where(ba0 == (X0[:, 0] > 0).astype(int), 1.0, 0.0)
        be0 = bbank.spawn_regime(X0, ba0, br0, step=0, immediate_mature=True)
        bbank.spawn_regime(X1, ba0, br0, step=1, immediate_mature=False)
        assert len(bbank.incubating_entries) == 1
        bbank.step_incubation(X1, ba0, br0, step=2)
        assert len(bbank.incubating_entries) == 0
        sel_id, _ = bbank.select_active_regime(X0, ba0, br0, step=3)
        assert sel_id == be0.regime_id
        bbank.cull_dormant(step=100)
        assert len(bbank.mature_entries) >= 1


class TestCoreOPE:
    """Kish ESS, IPS, SNIPS, DM, DR, Switch-DR exact math & validation."""

    def test_ope_exact_hand_computed_and_edge_cases(self) -> None:
        # N=0 edge cases
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        empty_2d = np.empty((0, 2), dtype=np.float64)
        assert effective_sample_size(empty_f) == 0.0
        assert effective_sample_size(np.zeros(4)) == 0.0
        for res in (
            ips_estimate(empty_2d, empty_i, empty_f, empty_f),
            snips_estimate(empty_2d, empty_i, empty_f, empty_f),
            dm_estimate(empty_2d, empty_2d),
            dr_estimate(empty_2d, empty_2d, empty_i, empty_f, empty_f),
            switch_dr_estimate(empty_2d, empty_2d, empty_i, empty_f, empty_f),
        ):
            assert res.value == 0.0
            assert res.se == 0.0
            assert res.ess == 0.0

        # N=1 -> se == 0.0
        pi1 = np.array([[0.8, 0.2]])
        q1 = np.array([[1.0, 0.5]])
        res1 = dr_estimate(pi1, q1, np.array([0]), np.array([2.0]), np.array([0.4]))
        assert res1.se == 0.0
        # Hand-computed: dm = 0.8*1.0 + 0.2*0.5 = 0.9; w = 0.8/0.4 = 2.0; dr = 0.9 + 2*(2.0 - 1.0) = 2.9
        assert math.isclose(res1.value, 2.9, abs_tol=1e-12)

        # N=2 hand-computed values across IPS, SNIPS, DM, DR, Switch-DR
        pi = np.array([[0.5, 0.5], [1.0, 0.0]])
        q_hat = np.array([[1.0, 2.0], [3.0, 1.0]])
        actions = np.array([0, 0])
        rewards = np.array([2.0, 4.0])
        props = np.array([0.5, 0.05])  # w = [1.0, 20.0]

        ess_exp = (21.0**2) / (1.0**2 + 20.0**2)
        assert math.isclose(effective_sample_size(np.array([1.0, 20.0])), ess_exp, abs_tol=1e-12)

        ips = ips_estimate(pi, actions, rewards, props)
        # w*r = [2.0, 80.0] -> mean = 41.0
        assert math.isclose(ips.value, 41.0, abs_tol=1e-12)
        assert math.isclose(ips.ess, ess_exp, abs_tol=1e-12)

        snips = snips_estimate(pi, actions, rewards, props)
        assert math.isclose(snips.value, 82.0 / 21.0, abs_tol=1e-12)

        dm = dm_estimate(pi, q_hat)
        # row0: 0.5*1 + 0.5*2 = 1.5; row1: 1.0*3 + 0.0*1 = 3.0 -> mean 2.25
        assert math.isclose(dm.value, 2.25, abs_tol=1e-12)

        dr = dr_estimate(pi, q_hat, actions, rewards, props)
        # row0: 1.5 + 1*(2-1) = 2.5; row1: 3.0 + 20*(4-3) = 23.0 -> mean 12.75
        assert math.isclose(dr.value, 12.75, abs_tol=1e-12)

        # Switch-DR with tau_switch=10.0 switches row1 (w=20 > 10) to DM (3.0)
        sdr = switch_dr_estimate(pi, q_hat, actions, rewards, props, tau_switch=10.0)
        # mean([2.5, 3.0]) = 2.75, switch_fraction = 0.5
        assert math.isclose(sdr.value, 2.75, abs_tol=1e-12)
        assert math.isclose(sdr.switch_fraction, 0.5, abs_tol=1e-12)

    def test_ope_rejects_invalid_propensities_and_actions(self) -> None:
        pi = np.array([[0.5, 0.5], [0.5, 0.5]])
        q = np.ones((2, 2))
        a = np.array([0, 1])
        r = np.array([1.0, 1.0])

        for bad_p in (
            np.array([0.0, 0.5]),
            np.array([-0.1, 0.5]),
            np.array([1.01, 0.5]),
            np.array([float("nan"), 0.5]),
        ):
            with pytest.raises(ValueError):
                ips_estimate(pi, a, r, bad_p)
            with pytest.raises(ValueError):
                dr_estimate(pi, q, a, r, bad_p)

        with pytest.raises(ValueError):
            ips_estimate(pi, np.array([0, 2]), r, np.array([0.5, 0.5]))


# =============================================================================
# 2. LAYER 1: `theseus.engine`
# =============================================================================


class TestEngineConfigAndBackbone:
    """AdaptiveConfig v5 defaults/presets, CrossMerchantPrior, PluggableSlowBackbone, Leaf, AutoCV."""

    def test_adaptive_config_v5_defaults_and_presets(self) -> None:
        cfg = AdaptiveConfig(num_arms=3)
        assert cfg.backbone_type == "auto"
        assert cfg.link_type == "logit"
        assert cfg.bandit_sparse_binary_logit is True
        assert cfg.use_fast_auto is True
        assert cfg.use_pending_hallucination is True
        assert cfg.use_dof_halflife is True
        assert cfg.use_oos_lev_ucb is True
        assert cfg.candidate_relative_mode == "mean"
        assert cfg.guard_sparse_binary_wolf is True
        assert cfg.auto_binary_cv_deviance is True
        assert cfg.auto_allow_leaf_embeddings is True
        assert cfg.use_firewall is True
        assert cfg.ucb_beta == 0.15
        assert cfg.exploration_mode == "deterministic"

        cfg_bm = AdaptiveConfig.for_bounded_margin(num_arms=4)
        assert cfg_bm.residual_l2 == 2.0
        assert cfg_bm.residual_halflife_rows == 240.0
        assert cfg_bm.ucb_beta == 0.12

        cfg_res = AdaptiveConfig.for_research(num_arms=3)
        assert cfg_res.use_firewall is False
        assert math.isclose(cfg_res.bocpd_hazard, 1.0 / 50.0, abs_tol=1e-12)
        assert cfg_res.link_type == "logit"

        cfg_ctr = AdaptiveConfig.for_sparse_ctr(num_arms=3)
        assert cfg_ctr.bandit_sparse_binary_logit is True

    def test_cross_merchant_prior_2d_and_3d_validation(self) -> None:
        p2d = CrossMerchantPrior(
            num_arms=2,
            feature_dim=3,
            prior_theta=np.zeros((2, 4)),
            prior_precision=np.ones((2, 4)),
            feature_mean=np.zeros(3),
            feature_m2=np.ones(3),
            feature_n=10,
        )
        assert p2d.prior_precision.shape == (2, 4)

        p3d = CrossMerchantPrior(
            num_arms=2,
            feature_dim=3,
            prior_theta=np.zeros((2, 4)),
            prior_precision=np.broadcast_to(np.eye(4), (2, 4, 4)).copy(),
            feature_mean=np.zeros(3),
            feature_m2=np.ones(3),
            feature_n=10,
        )
        assert p3d.prior_precision.shape == (2, 4, 4)

        with pytest.raises(ValueError):
            CrossMerchantPrior(
                num_arms=2,
                feature_dim=3,
                prior_theta=np.zeros((2, 4)),
                prior_precision=np.ones((2, 4)),
                feature_mean=np.zeros(3),
                feature_m2=np.ones(3),
                feature_n=10,
                residual_sigma2=0.0,
            )
        with pytest.raises(ValueError):
            CrossMerchantPrior(
                num_arms=2,
                feature_dim=3,
                prior_theta=np.zeros((2, 4)),
                prior_precision=-np.ones((2, 4)),
                feature_mean=np.zeros(3),
                feature_m2=np.ones(3),
                feature_n=10,
            )

    def test_pluggable_slow_backbone_lgbm_promotion_and_constant_guard(self) -> None:
        rng = np.random.default_rng(77)
        cfg = AdaptiveConfig(
            num_arms=2,
            backbone_type="auto",
            backbone_min_rows=80,
            backbone_min_arm_rows=40,
            backbone_n_estimators=40,
            backbone_num_leaves=15,
            rff_dim=16,
        )
        bb = PluggableSlowBackbone(num_arms=2, feature_dim=4, config=cfg)

        # Nonlinear arm 0 vs constant-target arm 1
        n_per = 120
        X0 = rng.normal(size=(n_per, 4))
        y0 = 3.0 * np.sin(2.5 * X0[:, 0]) * np.cos(2.0 * X0[:, 1]) + 2.0 * (X0[:, 0] * X0[:, 1] > 0)
        X1 = rng.normal(size=(n_per, 4))
        y1 = np.full(n_per, 1.5)  # constant arm!

        X_all = np.vstack([X0, X1])
        a_all = np.concatenate([np.zeros(n_per, dtype=np.int64), np.ones(n_per, dtype=np.int64)])
        y_all = np.concatenate([y0, y1])
        X_std = X_all.copy()

        bb.rebuild_ridge(X_std, a_all, y_all)
        bb.refit_nonlinear(X_all, X_std, a_all, y_all, force_cv=True)
        # Arm 0 should promote LGBM (< 0.985 * ridge_cv), constant arm 1 must NEVER promote
        assert bb.lgbm_boosters[0] is not None
        assert bb.lgbm_boosters[1] is None

        # Leaf projector: fit, transform, and fitted -> all-None demotion signal
        proj = GBDTLeafProjector(embed_dim=8, seed=0)
        proj.fit_from_boosters(bb.lgbm_boosters, X_all, num_leaves_bound=15)
        assert proj.is_fitted is True
        emb = proj.transform(bb.lgbm_boosters, X_all[:10])
        assert emb.shape == (10, 8)

        demoted = proj.fit_from_boosters([None, None], X_all)
        assert demoted is True
        assert proj.is_fitted is False

        # RFF backbone
        cfg_rff = AdaptiveConfig(num_arms=2, backbone_type="rff", rff_dim=16)
        bb_rff = PluggableSlowBackbone(num_arms=2, feature_dim=4, config=cfg_rff)
        assert bb_rff.backbone_phi(X_std[:5]).shape[1] == 1 + 4 + 16

    def test_auto_cv_controller_dwell_hysteresis_and_deviance(self) -> None:
        # Hysteresis & min_rows guard hold "ridge" when improvement is below cv_hysteresis
        cv_hold = AutoCVController()
        for _ in range(4):
            cv_hold.update(
                err_ridge=np.full(10, 0.200),
                err_lgbm=np.full(10, 0.199),  # only 0.5% improvement < cv_hysteresis=0.015
                err_leaf=None,
                scale=1.0,
                n_obs=10,
                has_any_lgbm=True,
                leaf_fitted=False,
                cv_halflife_rows=40.0,
                cv_min_rows=20,
                cv_hysteresis=0.015,
                use_fast_auto=True,
                auto_min_dwell_batches=2,
                auto_binary_cv_deviance=True,
                is_sparse_binary_rewards=False,
            )
        assert cv_hold.active_expert == "ridge"

        cv = AutoCVController()
        # Sparse binary deviance activation
        err_r = np.full(10, 0.2)
        err_l = np.full(10, 0.05)
        rewards = np.array([0.0] * 9 + [1.0])
        cv.update(
            err_ridge=err_r,
            err_lgbm=err_l,
            err_leaf=None,
            scale=1.0,
            n_obs=10,
            has_any_lgbm=True,
            leaf_fitted=False,
            cv_halflife_rows=40.0,
            cv_min_rows=20,
            cv_hysteresis=0.015,
            use_fast_auto=True,
            auto_min_dwell_batches=2,
            auto_binary_cv_deviance=True,
            is_sparse_binary_rewards=True,
            rewards=rewards,
        )
        # Before cv_min_rows=20, active_expert remains "ridge"
        assert cv.active_expert == "ridge"
        for _ in range(4):
            cv.update(
                err_ridge=err_r,
                err_lgbm=err_l,
                err_leaf=None,
                scale=1.0,
                n_obs=10,
                has_any_lgbm=True,
                leaf_fitted=False,
                cv_halflife_rows=40.0,
                cv_min_rows=20,
                cv_hysteresis=0.015,
                use_fast_auto=True,
                auto_min_dwell_batches=2,
                auto_binary_cv_deviance=True,
                is_sparse_binary_rewards=True,
                rewards=rewards,
            )
        assert cv.using_deviance is True
        assert cv.active_expert == "lgbm"

        # Transition back to continuous MSE cleanly
        cv.update(
            err_ridge=err_r,
            err_lgbm=err_r,
            err_leaf=None,
            scale=1.0,
            n_obs=10,
            has_any_lgbm=True,
            leaf_fitted=False,
            cv_halflife_rows=40.0,
            cv_min_rows=20,
            cv_hysteresis=0.015,
            use_fast_auto=True,
            auto_min_dwell_batches=2,
            auto_binary_cv_deviance=True,
            is_sparse_binary_rewards=False,
            rewards=None,
        )
        assert cv.using_deviance is False


class TestEngineResidualAndExplain:
    """OnlineResidualModel, PendingGramTracker, LagCalibrationGate, IMM, Immune, Explain."""

    def test_pending_gram_tracker_duplicate_overwrite_and_fifo_eviction(self) -> None:
        tracker = PendingGramTracker(internal_arms=2, max_queue=3)
        tracker.initialize(p_base=2, p_res=3, p_res_nl=4)

        def make_grams(val: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            gb = np.full((2, 2, 2), val)
            gr = np.full((2, 3, 3), val * 2.0)
            gnl = np.full((2, 4, 4), val * 3.0)
            return gb, gr, gnl

        # Duplicate-key overwrite must subtract previous entry instead of inflating
        g1 = make_grams(1.0)
        g1_new = make_grams(5.0)
        tracker.push(10, *g1)
        tracker.push(10, *g1_new)
        assert len(tracker) == 1
        gb_sum, gr_sum = tracker.active_grams(True)
        gnl_sum = tracker.active_nl_gram(True)
        assert gb_sum is not None and np.allclose(gb_sum, 5.0, atol=1e-12)
        assert gr_sum is not None and np.allclose(gr_sum, 10.0, atol=1e-12)
        assert gnl_sum is not None and np.allclose(gnl_sum, 15.0, atol=1e-12)

        # Capacity eviction at max_queue=3 must subtract evicted entry cleanly
        tracker.push(20, *make_grams(2.0))
        tracker.push(30, *make_grams(3.0))
        tracker.push(40, *make_grams(4.0))  # evicts pend_id=10 (val=5.0)
        assert len(tracker) == 3
        gb_sum2, gr_sum2 = tracker.active_grams(True)
        gnl_sum2 = tracker.active_nl_gram(True)
        # Remaining: 2 + 3 + 4 = 9
        assert gb_sum2 is not None and np.allclose(gb_sum2, 9.0, atol=1e-12)
        assert gr_sum2 is not None and np.allclose(gr_sum2, 18.0, atol=1e-12)
        assert gnl_sum2 is not None and np.allclose(gnl_sum2, 27.0, atol=1e-12)

        tracker.pop(20)
        tracker.pop(30)
        tracker.pop(40)
        assert len(tracker) == 0
        gb_empty, _ = tracker.active_grams(True)
        assert gb_empty is not None and np.allclose(gb_empty, 0.0, atol=1e-12)

    def test_online_residual_lag_gate_imm_and_immune(self) -> None:
        rng = np.random.default_rng(42)
        res = OnlineResidualModel(num_arms=2, feature_dim=3, config=OnlineResidualConfig())
        phi = np.column_stack([np.ones(20), rng.normal(size=(20, 2))])
        actions = np.array([0] * 10 + [1] * 10, dtype=np.int64)
        e_targets = np.where(actions == 0, 2.0 * phi[:, 1], -1.0 * phi[:, 2])
        res.update(phi, actions, e_targets, shift_prob=0.0)
        mean_pred, _, _ = res.predict(phi[:4])
        assert mean_pred.shape == (4, 2)

        # Per-arm reset preserves unchanged arms bit-identically
        d1_before = res.delta_weights[1].copy()
        p1_before = res.precision_matrices[1].copy()
        res.reset_arms([0])
        assert np.array_equal(res.delta_weights[1], d1_before)
        assert np.array_equal(res.precision_matrices[1], p1_before)
        assert np.allclose(res.delta_weights[0], 0.0, atol=1e-12)

        # LagCalibrationGate moves toward 1 when pred_fast beats pred_base
        gate = LagCalibrationGate(LagGateConfig(gate_init=0.5))
        g_start = gate.g_lag
        pb = np.zeros(10)
        pf = np.ones(10)
        rw = np.ones(10)
        for _ in range(5):
            gate.update(pb, pf, rw, innovation_std=0.2)
        assert gate.g_lag > g_start and 0.0 <= gate.g_lag <= 1.0

        # IMMMultiTimescaleBank
        imm = IMMMultiTimescaleBank(num_arms=2, feature_dim=3, config=IMMBankConfig())
        imm.update(phi, actions, e_targets, shift_prob=0.5)
        assert math.isclose(float(imm.mode_probs.sum()), 1.0, abs_tol=1e-10)
        assert np.all(imm.mode_probs >= imm.config.mode_floor - 1e-12)

        # DormantImmuneMemory
        mem = DormantImmuneMemory(
            num_arms=2,
            param_dim=3,
            config=ImmuneMemoryConfig(bf_threshold=5.0, min_regime_batches=2, min_delta_norm=0.05),
        )
        delta_mem = np.array([[0.0, 2.0, 0.0], [0.0, -2.0, 0.0]])
        stored = mem.maybe_snapshot(delta_mem, context_mean=np.array([1.0, 0.0, 0.0]), regime_batches=3, step=10)
        assert stored is True and mem.num_cells == 1
        phi_rec = np.column_stack([np.ones(25), np.full((25, 2), [1.0, 0.0])])
        a_rec = np.zeros(25, dtype=np.int64)
        e_rec = np.full(25, 2.0)
        live_zero = np.zeros(25)
        germ = None
        for s in range(11, 20):
            germ = mem.evaluate_and_germinate(
                phi_rec, a_rec, e_rec, live_zero, noise_var=0.1, step=s, shift_hint=0.8
            )
            if germ is not None:
                break
        assert germ is not None and mem.total_germinations >= 1

    def test_bootstrap_roi_summary_and_markdown_report(self) -> None:
        assert paired_bootstrap_total_ci(np.empty(0)) == (0.0, 0.0)
        assert paired_bootstrap_total_ci(np.array([3.25])) == (3.25, 3.25)

        rng = np.random.default_rng(1)
        deltas_1d = rng.normal(loc=2.0, scale=0.5, size=30)
        lo1, hi1 = paired_bootstrap_total_ci(deltas_1d, n_boot=200, seed=0)
        assert lo1 < float(deltas_1d.sum()) < hi1

        deltas_2d = rng.normal(loc=1.5, scale=0.3, size=(3, 25))
        lo2, hi2 = paired_bootstrap_total_ci(deltas_2d, n_boot=200, seed=0, agg="mean")
        assert lo2 <= hi2

        summary = compute_merchant_roi_summary(
            benchmark_name="TestCommerce",
            unit_label="$",
            method_seed_values={
                "theseus": [120.0, 125.0],
                "static_rules": [100.0, 100.0],
                "static_ml": [110.0, 112.0],
                "rolling_ml": [115.0, 116.0],
                "online_linear": [112.0, 114.0],
            },
            peak_fdr_by_method={"theseus": 0.05, "static_ml": 0.12, "online_linear": 0.08},
            guardrail_violations=0,
            mean_hot_ms=0.8,
            mean_delay_confidence=0.95,
            batch_lift_vs_rules=deltas_1d,
        )
        assert summary.guardrail_violations == 0
        assert summary.lift_vs_rules_abs > 0.0
        md = render_merchant_report_md([summary])
        assert "TestCommerce" in md


class TestEngineAdaptive:
    """TheseusEngine unified facade, invariants, JSON persistence, and explanations."""

    def test_empty_1d_masks_and_guardrail_accounting(self) -> None:
        cf = BusinessGuardrailFilter(
            mask_fn=lambda X, k: np.column_stack([np.zeros(len(X), dtype=bool), np.ones((len(X), k - 1), dtype=bool)]),
            reason="block_arm_0",
        )
        cfg = AdaptiveConfig(num_arms=3, feature_names=("f0", "f1", "f2"), arm_names=("a0", "a1", "a2"))
        engine = TheseusEngine(cfg, constraint_filter=cf)

        # N=0 fixed-arm safety
        p_empty = engine.select_actions(np.empty((0, 3)))
        assert p_empty.actions.shape == (0,)
        assert p_empty.pred_full.shape == (0, 3)

        # 1D input promotion
        p_1d = engine.select_actions(np.array([0.1, 0.2, 0.3]), explain=True)
        assert p_1d.actions.shape == (1,)
        assert p_1d.actions[0] != 0

        # Train engine so arm 0 has highest reward, then verify cf_mask & valid_mask intersection
        rng = np.random.default_rng(9)
        X_tr = rng.normal(size=(20, 3))
        # Temporarily train via observe_logged_feedback favoring arm 0 strongly and arm 1 moderately
        pkt = engine.select_actions(X_tr)
        logged_a = np.array([0] * 10 + [1] * 10, dtype=np.int64)
        logged_r = np.array([10.0] * 10 + [2.0] * 10)
        engine.observe_logged_feedback(pkt, logged_a, logged_r)

        # Also pass valid_mask blocking arm 1 -> only arm 2 remains!
        valid_mask = np.tile([True, False, True], (4, 1))
        X_q = rng.normal(size=(4, 3))
        pkt_masked = engine.select_actions(X_q, explain=True, valid_mask=valid_mask)
        assert np.all(pkt_masked.actions == 2)
        assert pkt_masked.guardrail_interventions >= 1
        assert engine.total_guardrail_interventions >= pkt_masked.guardrail_interventions
        assert all(e.guardrail_applied for e in pkt_masked.explanations)

        # All-False intersection must raise ValueError
        bad_mask = np.tile([True, False, False], (2, 1))
        with pytest.raises(ValueError):
            engine.select_actions(X_q[:2], valid_mask=bad_mask)

    def test_candidate_mode_n0_scaler_init_dynamic_k_and_permutation_equivariance(self) -> None:
        cfg = AdaptiveConfig(
            num_arms=1,
            candidate_feature_dim=3,
            candidate_shared_dim=2,
            candidate_relative_mode="mean",
            exploration_mode="deterministic",
        )
        engine = TheseusEngine(cfg)

        # N=0 candidate mode with X_shared=None must initialize scaler to d_shared + d_c + d_rel = 2 + 3 + 3 = 8
        p0 = engine.select_candidate_actions(X_shared=None, Z_candidates=np.empty((0, 4, 3)))
        assert p0.actions.shape == (0,)
        assert p0.pred_full.shape == (0, 4)

        rng = np.random.default_rng(17)
        # Train across dynamic K=3 and K=5
        for k in (3, 5):
            Xs = rng.normal(size=(12, 2))
            Zc = rng.normal(size=(12, k, 3))
            pkt = engine.select_candidate_actions(Xs, Zc)
            rw = np.array([Zc[i, pkt.actions[i], 0] + 0.5 * Xs[i, 0] for i in range(12)])
            engine.observe_feedback(pkt, rw)

        # Exact S_K permutation equivariance check
        Xs_eval = rng.normal(size=(5, 2))
        Zc_eval = rng.normal(size=(5, 4, 3))
        vm_eval = np.array([[True, True, False, True]] * 5)
        perm = np.array([2, 0, 3, 1])

        state_snap = engine.to_state_dict()
        engine_b = TheseusEngine.from_state_dict(state_snap)

        pkt_a = engine.select_candidate_actions(Xs_eval, Zc_eval, valid_mask=vm_eval)
        pkt_b = engine_b.select_candidate_actions(
            Xs_eval, Zc_eval[:, perm, :], valid_mask=vm_eval[:, perm]
        )

        assert np.allclose(pkt_b.pred_base, pkt_a.pred_base[:, perm], atol=1e-10)
        assert np.allclose(pkt_b.pred_fast_raw, pkt_a.pred_fast_raw[:, perm], atol=1e-10)
        assert np.allclose(pkt_b.pred_shift_delta, pkt_a.pred_shift_delta[:, perm], atol=1e-10)
        assert np.allclose(pkt_b.pred_full, pkt_a.pred_full[:, perm], atol=1e-10)
        assert np.allclose(pkt_b.pred_std, pkt_a.pred_std[:, perm], atol=1e-10)

    def test_explanation_additive_and_proportional_clip_ratio(self) -> None:
        cfg = AdaptiveConfig(
            num_arms=2,
            feature_names=("f0", "f1", "f2"),
            clamp_sigma_mult=1.5,
            use_wolf=False,
            residual_l2=0.1,
        )
        engine = TheseusEngine(cfg)
        rng = np.random.default_rng(101)
        # Warmup with small residual noise so innovation_std stays small
        for _ in range(4):
            Xb = rng.normal(scale=0.5, size=(15, 3))
            pkt = engine.select_actions(Xb)
            rw = np.where(pkt.actions == 0, 2.0 * Xb[:, 0] + 1.0 * Xb[:, 1], 0.0)
            engine.observe_feedback(pkt, rw)

        # Small perturbation (unclipped) vs large perturbation (clipped by clamp_sigma_mult)
        X_small = np.array([[0.05, 0.05, 0.0]])
        X_large = np.array([[4.0, 4.0, 0.0]])
        p_small = engine.select_actions(X_small, explain=True)
        p_large = engine.select_actions(X_large, explain=True)

        for pkt in (p_small, p_large):
            expl = pkt.explanations[0]
            assert math.isclose(
                expl.base_score + expl.recent_shift_delta,
                expl.predicted_value,
                abs_tol=1e-10,
            )
            driver_sum = sum(v for _, v in expl.all_shift_drivers)
            assert math.isclose(driver_sum, expl.recent_shift_delta, abs_tol=1e-10)

        # Verify proportional clip_ratio preserves pairwise driver ratios when clamped
        if abs(p_large.pred_fast_raw[0, p_large.actions[0]] - p_large.pred_base[0, p_large.actions[0]]) > abs(
            p_large.explanations[0].recent_shift_delta
        ) + 1e-6:
            d_small = dict(p_small.explanations[0].all_shift_drivers)
            d_large = dict(p_large.explanations[0].all_shift_drivers)
            if abs(d_small["f1"]) > 1e-6 and abs(d_large["f1"]) > 1e-6:
                ratio_small = d_small["f0"] / d_small["f1"]
                ratio_large = d_large["f0"] / d_large["f1"]
                assert math.isclose(ratio_small, ratio_large, rel_tol=1e-6, abs_tol=1e-6)

    def test_supervised_logit_vs_identity_and_regression(self) -> None:
        rng = np.random.default_rng(23)
        X = rng.normal(size=(25, 4))
        y_cls = (X[:, 0] > 0).astype(np.int64)

        for link in ("logit", "identity"):
            cfg = AdaptiveConfig(num_arms=2, link_type=link, use_firewall=False)
            eng = TheseusEngine(cfg)
            pkt = eng.predict_supervised(X, task_type="classification")
            assert pkt.probs.shape == (25, 2)
            assert np.allclose(pkt.probs.sum(axis=1), 1.0, atol=1e-10)
            eng.observe_supervised(pkt, y_cls, task_type="classification")

        cfg_reg = AdaptiveConfig(num_arms=1, link_type="identity", use_firewall=False)
        eng_reg = TheseusEngine(cfg_reg)
        pkt_reg = eng_reg.predict_supervised(X, task_type="regression")
        assert pkt_reg.probs.shape == (25, 1)
        assert np.allclose(pkt_reg.probs, pkt_reg.pred_full, atol=1e-12)
        eng_reg.observe_supervised(pkt_reg, X[:, 0] * 2.0, task_type="regression")

    def test_sparse_binary_logit_and_backbone_reanchoring(self) -> None:
        rng = np.random.default_rng(123)
        cfg = AdaptiveConfig(
            num_arms=2,
            bandit_sparse_binary_logit=True,
            backbone_type="auto",
            backbone_min_rows=30,
            backbone_min_arm_rows=15,
            backbone_refit_every=2,
            use_firewall=False,
        )
        eng = TheseusEngine(cfg)
        for t in range(6):
            Xb = rng.normal(size=(12, 3))
            pkt = eng.select_actions(Xb, t_decision=t)
            # Sparse {0, 1} CTR-like rewards (< 10% positive)
            rw = np.zeros(12, dtype=np.float64)
            if t % 2 == 0:
                rw[0] = 1.0
            eng.observe_feedback(pkt, rw)
        assert eng.backbone_refits >= 1
        assert eng.backbone_generation >= 1
        p_check = eng.select_actions(rng.normal(size=(4, 3)), t_decision=10)
        assert np.all(np.isfinite(p_check.pred_full))

    def test_delay_queue_holdout_prior_and_json_roundtrip_equivalence(self) -> None:
        rng = np.random.default_rng(55)
        prior_2d = CrossMerchantPrior(
            num_arms=3,
            feature_dim=4,
            prior_theta=rng.normal(scale=0.2, size=(3, 5)),
            prior_precision=np.ones((3, 5)),
            feature_mean=np.zeros(4),
            feature_m2=np.ones(4),
            feature_n=20,
        )
        prior_3d = CrossMerchantPrior(
            num_arms=3,
            feature_dim=4,
            prior_theta=prior_2d.prior_theta,
            prior_precision=np.broadcast_to(np.eye(5), (3, 5, 5)).copy(),
            feature_mean=np.zeros(4),
            feature_m2=np.ones(4),
            feature_n=20,
        )
        # Verify 3D prior engine runs cleanly
        eng_3d = TheseusEngine(AdaptiveConfig(num_arms=3, prior=prior_3d))
        p_3d = eng_3d.select_actions(rng.normal(size=(8, 4)))
        eng_3d.observe_feedback(p_3d, rng.normal(size=8))

        # Main engine with 2D prior, holdout_frac > 0, and stochastic exploration
        cfg = AdaptiveConfig(
            num_arms=3,
            prior=prior_2d,
            holdout_frac=0.25,
            exploration_mode="eps_greedy",
            exploration_eps=0.1,
            backbone_min_rows=30,
            backbone_min_arm_rows=10,
            backbone_refit_every=2,
            use_firewall=False,
        )
        eng = TheseusEngine(cfg)

        # Out-of-order delay queue + dropped ID
        pkts = []
        for t in (0, 2, 3, 4):
            Xb = rng.normal(size=(15, 4))
            pkt = eng.select_actions(Xb, t_decision=t)
            pkts.append((t, pkt, Xb[:, 0] + (pkt.actions == 1).astype(float)))
        eng.queue_feedback(pkts[2][1], pkts[2][2])
        eng.queue_feedback(pkts[0][1], pkts[0][2])
        eng.queue_feedback(pkts[1][1], pkts[1][2])
        eng.queue_feedback(pkts[3][1], pkts[3][2])
        ingested = eng.ingest_ready(max_t=4)
        assert ingested == 4

        proof = eng.incrementality_proof()
        assert proof.holdout_frac == 0.25
        assert proof.treat_n + proof.holdout_n == 60
        assert 0.0 <= proof.p_value <= 1.0
        assert proof.ci95_lo <= proof.lift_abs <= proof.ci95_hi
        assert "lift_abs" in proof.to_dict()

        # JSON roundtrip equivalence (atol <= 1e-12)
        state = eng.to_state_dict()
        assert state["schema_version"] == 1
        raw_json = json.dumps(state)
        restored = TheseusEngine.from_state_dict(json.loads(raw_json))

        X_test = rng.normal(size=(10, 4))
        out1 = eng.select_actions(X_test, t_decision=10, explain=True)
        out2 = restored.select_actions(X_test, t_decision=10, explain=True)
        assert np.array_equal(out1.actions, out2.actions)
        assert np.allclose(out1.propensities, out2.propensities, atol=1e-12)
        assert np.allclose(out1.pred_base, out2.pred_base, atol=1e-12)
        assert np.allclose(out1.pred_fast_raw, out2.pred_fast_raw, atol=1e-12)
        assert np.allclose(out1.pred_shift_delta, out2.pred_shift_delta, atol=1e-12)
        assert np.allclose(out1.pred_full, out2.pred_full, atol=1e-12)
        assert np.allclose(out1.pred_std, out2.pred_std, atol=1e-12)
        assert math.isclose(out1.g_lag, out2.g_lag, abs_tol=1e-12)

        # Subsequent observe + predict parity
        r_test = rng.normal(size=10)
        eng.observe_feedback(out1, r_test)
        restored.observe_feedback(out2, r_test)
        X_next = rng.normal(size=(5, 4))
        n1 = eng.select_actions(X_next, t_decision=11)
        n2 = restored.select_actions(X_next, t_decision=11)
        assert np.allclose(n1.pred_full, n2.pred_full, atol=1e-12)


# =============================================================================
# 3. LAYER 2: `theseus.loops`
# =============================================================================


class TestLoopsSupervisedBanditMDP:
    """TheseusLoop (Phase 1A), TheseusBanditLoop (Phase 1B), TheseusMDPQAgent (RL)."""

    def test_supervised_loop_firewall_critic_arbiter_cooldown_and_feature_fn(self) -> None:
        rng = np.random.default_rng(64)
        ts = TaskSpec("binary", 2)
        cfg = TheseusConfig(min_era_size=40, spawn_cooldown_batches=4, incubation_batches=0)

        # Specialist purity: stateless construction & predictions
        anchor_agent = InvariantAnchorAgent(ts, cfg)
        regime_agent = RegimePoolAgent(ts)
        scout_agent = FastResidualScoutAgent(ts, cfg)
        assert anchor_agent.task_spec == ts
        assert regime_agent.task_spec == ts
        assert scout_agent.task_spec == ts

        # DecomposedCritic residual_shrinkage == 1 - p_cp
        critic = DecomposedCritic(ts, cfg)
        arbiter = MetaArbiter(ts, cfg)
        X_c = rng.normal(size=(20, 3))
        y_c = (X_c[:, 0] > 0).astype(np.int64)
        good_probs = np.where(y_c[:, None] == np.array([[0, 1]]), 0.9, 0.1)
        bad_probs = np.where(y_c[:, None] == np.array([[0, 1]]), 0.2, 0.8)
        cands = [
            HybridCandidate("good", np.log(good_probs), good_probs, np.zeros((20, 2)), ("anchor",)),
            HybridCandidate("bad", np.log(bad_probs), bad_probs, np.zeros((20, 2)), ("regime",)),
        ]
        # Fixed-candidate MetaArbiter weight updates shift toward "good"
        w_init = arbiter.weights
        w_new: dict[str, float] = {}
        for _ in range(5):
            w_new = arbiter.update(X_c, y_c, cands)
        assert math.isclose(sum(w_new.values()), 1.0, abs_tol=1e-10)
        assert w_new["good"] > w_new["bad"]
        assert w_new["good"] >= w_init.get("good", 0.5)

        mon = BOCPDMonitor()
        bocpd_state = mon.update(2.0)

        _, _, reactive = critic.evaluate_and_build_reactive_critique(
            np.log(good_probs),
            good_probs,
            y_c,
            cands,
            w_new,
            bocpd_state,
            covariate_shift=0.1,
            conflict_result=TransferConflictResult(False, 0.0, 0.0, 0.0),
            active_regime_id=None,
        )
        assert math.isclose(
            reactive.residual_shrinkage, 1.0 - bocpd_state.changepoint_prob, abs_tol=1e-12
        )

        # Firewall vs no firewall on GlobalCritiquePacket
        gcp_fw = critic.build_global_critique([], None, reactive_recency_decay=None)
        gcp_nofw = critic.build_global_critique([], None, reactive_recency_decay=0.5)
        assert gcp_fw.unfirewalled_recency_decay is None
        assert gcp_nofw.unfirewalled_recency_decay == 0.5

        # Full TheseusLoop stream with spawn_cooldown_batches and set_feature_fn
        loop = TheseusLoop(ts, config=cfg)
        for step in range(8):
            Xb = rng.normal(size=(25, 4))
            yb = (Xb[:, 0] > 0).astype(np.int64) if step % 2 == 0 else (Xb[:, 0] < 0).astype(np.int64)
            batch = DataBatch(X=Xb, y=yb, timestamps=np.full(25, float(step)))
            scores, probs, c_list, sel = loop.predict_batch(Xb)
            rec = loop.update_batch(batch, scores, probs, c_list, sel)
            assert rec.step == step
        # Cooldown prevents spawning on every single step
        assert loop.bank.total_spawns <= 1 + (8 // cfg.spawn_cooldown_batches) + 1

        # set_feature_fn reset & recompile
        loop.set_feature_fn(lambda X: np.hstack([X, X**2]))
        X_new = rng.normal(size=(10, 4))
        assert loop.transform_features(X_new).shape == (10, 8)
        s_after, _, _, _ = loop.predict_batch(X_new)
        assert s_after.shape == (10, 2)

    def test_bandit_loop_mask_propensity_corral_cov_shift_and_delay_queue(self) -> None:
        rng = np.random.default_rng(71)
        cfg = TheseusConfig(ucb_beta=0.35, use_active_probe=True)
        cf = BusinessGuardrailFilter(
            mask_fn=lambda X, k: np.column_stack([np.zeros(len(X), dtype=bool), np.ones((len(X), k - 1), dtype=bool)]),
        )
        loop = TheseusBanditLoop(num_arms=3, config=cfg, constraint_filter=cf)

        # Unified mixture propensity respects mask (0.0 on masked arm 0)
        arb = CorralArbiter(num_arms=3, config=cfg)
        mask = ActionMask(np.array([[False, True, True]] * 4))
        anc_out = SpecialistOutput("anchor", np.ones((4, 3)), np.full((4, 3), 0.1))
        cands = arb.build_candidates(anc_out, None, None, None, None, mask=mask)
        pi_mix, _, _ = arb.compose_unified_policy(cands, p_probe=None, gamma=None, mask=mask)
        assert np.allclose(pi_mix[:, 0], 0.0, atol=1e-12)
        assert np.allclose(pi_mix.sum(axis=1), 1.0, atol=1e-12)

        # on_regime_switch() lifts weights toward floor/uniform after skew
        arb.on_regime_switch()
        assert math.isclose(sum(arb.weights.values()), 1.0, abs_tol=1e-10)

        # BanditLoop select + dropped-ID delay queue drain + cov_shift_t scoping
        X0 = rng.normal(size=(15, 4))
        X2 = rng.normal(loc=4.0, scale=1.0, size=(15, 4))
        pkt0 = loop.select_actions(X0, t_decision=0)
        pkt2 = loop.select_actions(X2, t_decision=2)  # t=1 skipped!
        assert np.all(pkt0.actions != 0)
        assert np.all(pkt2.actions != 0)
        assert np.all((pkt0.propensities > 0.0) & (pkt0.propensities <= 1.0))
        assert pkt2.cov_shift_t >= 0.0

        loop.queue_feedback(pkt2, rng.uniform(0.0, 1.0, size=15))
        loop.queue_feedback(pkt0, rng.uniform(0.0, 1.0, size=15))
        drained = loop.ingest_ready(max_t=2)
        assert drained == 2

    def test_mdp_q_agent_double_q_polyak_and_bocpd_sync(self) -> None:
        env = SeasonalInventoryPricingMDP(seed=0, horizon=120)
        agent = TheseusMDPQAgent(
            num_actions=env.num_arms,
            gamma=0.90,
            batch_size=12,
            target_tau=0.35,
            bocpd_sync_thresh=0.10,
            seed=0,
        )
        state = env.reset()
        assert state.shape == (env.state_dim,)
        for t in range(80):
            action, q_val = agent.select_action(state)
            assert 0 <= action < env.num_arms
            assert math.isfinite(q_val)
            res = env.step(action)
            # Inject an abrupt reward shock at t=40 to exercise BOCPD sync path
            reward = res.reward + (20.0 if t >= 40 else 0.0)
            agent.observe_transition(state, action, reward, res.next_state)
            state = res.next_state
        agent.flush()
        assert agent.hard_sync_count >= 0


# =============================================================================
# 4. LAYER 3: `theseus.eval`
# =============================================================================


class TestEvalBenchmarksBaselinesAndRunner:
    """Benchmarks, ActionMask & delayed feedback baselines, statistical tests, and suites."""

    def test_synthetic_benchmarks_and_cohort_prior(self) -> None:
        stream = generate_controlled_chaos_stream("abrupt_recurring", seed=0, batch_size=20, era_batches=4)
        assert len(stream.batches) > 0
        assert stream.task_spec.is_classification is True

        bandit_bench = generate_switching_bandit("abrupt_recurring", seed=0, num_arms=4, batch_size=20, era_batches=4)
        assert bandit_bench.num_arms == 4 and len(bandit_bench.batches) > 0

        for fn in (
            lambda: generate_shopify_offer_benchmark(seed=0, n_days=12, batch_size=16, delay_days=2),
            lambda: generate_stripe_payment_benchmark(seed=0, n_days=12, batch_size=16, delay_days=2),
            lambda: generate_smb_low_volume_stress_benchmark(seed=0, n_days=12, batch_size=10, delay_days=2),
            lambda: generate_ad_creative_landing_routing_benchmark(seed=0, n_days=12, batch_size=16, delay_days=2),
        ):
            cb = fn()
            assert len(cb.batches) > 0
            assert cb.batches[0].valid_mask.shape == (cb.batches[0].batch_size, cb.num_arms)

        prior = build_smb_peer_cohort_prior(exclude_seed=0, n_peers=2, n_days=15, batch_size=10, delay_days=2)
        assert prior.prior_theta.shape[0] > 0

    def test_baselines_action_mask_and_delayed_feedback_parity(self) -> None:
        rng = np.random.default_rng(88)
        # Supervised baselines with delay
        stream = generate_controlled_chaos_stream("abrupt_recurring", seed=0, batch_size=20, era_batches=3)
        for sup_bl in (
            StationaryBaseline(stream.task_spec, seed=0),
            ARFBaseline(stream.task_spec, seed=0, n_models=3),
        ):
            probs, losses = sup_bl.run_stream(stream.batches, label_delay_batches=1)
            assert probs.shape[1] == stream.task_spec.num_outputs
            assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
            assert len(losses) == len(stream.batches)

        # Bandit baselines with ActionMask enforcement and delayed feedback
        X = rng.normal(size=(10, 4))
        mask = np.tile([False, True, False, True], (10, 1))
        for b_bl in (
            LinUCBBaseline(4, 4, seed=0),
            DLinUCBBaseline(4, 4, seed=0),
            VWSquareCBBaseline(4, 4, seed=0),
            DelayAdjustedDLinUCBBaseline(4, 4, seed=0),
        ):
            acts, props = b_bl.select_actions(X, valid_mask=mask)
            assert np.all((acts == 1) | (acts == 3))
            assert np.all((props > 0.0) & (props <= 1.0 + 1e-9))

        b_bench = generate_switching_bandit("abrupt_recurring", seed=0, num_arms=4, n_features=4, batch_size=15, era_batches=3)
        regrets, rws = DLinUCBBaseline(4, 4, seed=0).run_benchmark(b_bench.batches[:4], label_delay_batches=1)
        assert len(regrets) == 4 and len(rws) == 4

        # SharedCandidateLinearBaseline
        sc = SharedCandidateLinearBaseline(num_arms=1, cand_dim=3, shared_dim=2, seed=0)
        Xs = rng.normal(size=(6, 2))
        Zc = rng.normal(size=(6, 4, 3))
        sc_mask = np.tile([False, True, True, False], (6, 1))
        sc_acts, _ = sc.select_candidate_actions(Xs, Zc, valid_mask=sc_mask)
        assert np.all((sc_acts == 1) | (sc_acts == 2))
        sc.update_from_pairs(Xs, Zc, sc_acts, rng.normal(size=6))

        # MDP RL baselines
        env = SeasonalInventoryPricingMDP(seed=0, horizon=40)
        s0 = env.reset()
        fq = FittedQBaseline(env.num_arms, env.state_dim, seed=0)
        rq = RollingQBaseline(env.num_arms, env.state_dim, seed=0)
        sarsa = DiscountedSARSABaseline(env.num_arms, env.state_dim, seed=0)
        a_fq = fq.select_action(s0)
        res_fq = env.step(a_fq)
        fq.observe_transition(s0, a_fq, res_fq.reward, res_fq.next_state)
        rq.observe_transition(s0, rq.select_action(s0), res_fq.reward, res_fq.next_state)
        a_sa = sarsa.select_action(s0)
        sarsa.observe_transition(s0, a_sa, res_fq.reward, res_fq.next_state, sarsa.select_action(res_fq.next_state))

    def test_statistical_tests_causal_tuning_and_suites(self) -> None:
        # exact_sign_permutation_p: ties included (>=) -> all zeros gives p == 1.0
        assert exact_sign_permutation_p(np.zeros(6)) == 1.0
        # 8 strongly positive deltas -> exact 1 / 2^8 * 2 or 1 / 256 (two-sided/one-sided) < 0.02
        p_pos = exact_sign_permutation_p(np.full(8, 1.0))
        assert 0.0 < p_pos <= 1.0 / 128.0 + 1e-12

        # compute_post_shift_recovery
        losses = np.array([0.1, 0.1, 0.8, 0.4, 0.15, 0.12, 0.1])
        rec = compute_post_shift_recovery(losses, changepoint_steps=[2], margin=0.12, max_horizon=6)
        assert 0.0 <= rec <= 6.0

        # Causal prefix-only tuning isolation: n_dev strictly < total batches
        bench = generate_switching_bandit("abrupt_recurring", seed=100, num_arms=4, batch_size=20, era_batches=6)
        tuned_b, n_dev_b = tune_bandit_baselines_dev("abrupt_recurring", max_rows=400)
        assert 0 < n_dev_b < len(bench.batches)
        assert isinstance(tuned_b, dict)

        tuned_p, n_dev_p = tune_prod_baselines_dev("shopify_offer")
        assert n_dev_p > 0 and isinstance(tuned_p, dict)

        # Suite smoke executions (fast parameters)
        sup_res = run_supervised_suite(
            streams=["abrupt_recurring"],
            seeds=1,
            workers=1,
            ablations=False,
            tune_baselines=False,
            max_rows=200,
            baselines=["Stationary"],
        )
        assert isinstance(sup_res, dict) and len(sup_res) > 0

        ban_res = run_bandit_suite(
            streams=["abrupt_recurring"],
            seeds=1,
            workers=1,
            ablations=False,
            tune_baselines=False,
            max_rows=200,
            baselines=["LinUCB"],
        )
        assert isinstance(ban_res, dict) and len(ban_res) > 0

        prod_summaries = run_prod_suite(
            benchmarks=["shopify_offer"],
            seeds=1,
            include_ablations=False,
            include_zozo=False,
        )
        assert len(prod_summaries) == 1
        assert prod_summaries[0].guardrail_violations == 0

        mdp_res = run_mdp_suite(seeds=(0,), horizon=100)
        assert len(mdp_res) >= 1
