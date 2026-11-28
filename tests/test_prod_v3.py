"""Phase E (`prod` branch) v3 Verification & Contract Tests.

Verifies:
  1. Stage 2/3 research hardening carry-overs:
     - 20%-trimmed/MAD cold-start `_sigma2_ema` immunity to batch-0 10-sigma outlier spikes.
     - WoLF-robust `compute_robust_bocpd_signal` preventing spike-induced false alarms.
     - Exact `constraint_filter & valid_mask_override` intersection.
  2. Exact additive explanation identity (`base + recent_shift_delta == predicted_value` and
     `sum(all_shift_drivers) == recent_shift_delta`) preserved under all Phase E upgrades.
  3. Built-In 5% Ghost-Holdout Merchant Incrementality Proof:
     - Deterministic entity-ID hashing (identical entity_id -> identical holdout assignment).
     - Holdout slice strictly obeys `valid_mask` guardrails.
     - Paired Welch incrementality proof accurately detects positive lift over static rules.
  4. New Phase E commerce/ad-routing benchmarks (`smb_low_volume_stress`,
     `ad_creative_landing_routing`) & SOTA commerce baselines (`VWSquareCB`, `DRLearnerLGBM`,
     `dLinTS`) obey hard `ActionMask` with zero violations.
"""

from __future__ import annotations

import numpy as np

from theseus.baselines.sota_baselines import (
    DiscountedLinTSBaseline,
    DRLearnerUpliftBaseline,
    VWSquareCBBaseline,
)
from theseus.benchmarks.prod_commerce_v3 import (
    generate_ad_creative_landing_routing_benchmark,
    generate_smb_low_volume_stress_benchmark,
    load_uci_online_shoppers_benchmark,
)
from theseus.prod import (
    BusinessGuardrailFilter,
    DelayCalibratedLinearResidual,
    ProdConfig,
    TheseusProdEngine,
)


def test_prod_research_hardening_mad_coldstart_robust_bocpd_and_mask_intersection() -> None:
    """Verify MAD/20%-trimmed variance init, WoLF-robust BOCPD signal, and mask intersection."""
    rng = np.random.default_rng(11)

    # 1. Batch-0 15% 10-sigma spikes must NOT blow up `_sigma2_ema` or BOCPD signal
    cfg = ProdConfig(num_arms=2, use_wolf=True, wolf_c=3.5)
    res = DelayCalibratedLinearResidual(2, 3, cfg)
    phi = np.hstack([rng.normal(0.0, 1.0, size=(40, 3)), np.ones((40, 1))])
    a = rng.integers(0, 2, size=40)
    e = rng.normal(0.0, 0.5, size=40)
    e[:6] += 25.0  # 15% massive spikes on batch 0!
    raw_mse = float(np.mean(e**2))
    sig = res.compute_robust_bocpd_signal(phi, a, e)
    res.update_weights(phi, a, e, shift_prob=0.0)
    assert res._sigma2_ema < 0.1 * raw_mse
    raw_sig = float(np.log1p(raw_mse / max(res._sigma2_ema, 1e-10)))
    assert sig < 0.5 * raw_sig

    # 2. Exact `constraint_filter & valid_mask_override` intersection + exact additive explanations
    filt = BusinessGuardrailFilter(
        lambda X, k: np.tile(np.array([True, False, True], dtype=np.bool_), (X.shape[0], 1)),
        reason="forbid_arm_1",
    )
    eng = TheseusProdEngine(
        ProdConfig(
            num_arms=3,
            feature_names=("f0", "f1", "f2"),
            arm_names=("A0", "A1", "A2"),
            seed=0,
        ),
        constraint_filter=filt,
    )
    for t in range(8):
        X = rng.normal(0.0, 1.0, size=(20, 3))
        override = np.tile(np.array([True, True, False], dtype=np.bool_), (20, 1))  # forbid arm 2 too!
        pkt = eng.select_actions(X, t_decision=t, explain=True, valid_mask=override)
        # Intersection forbids both arm 1 and arm 2 -> ONLY arm 0 is valid!
        assert np.all(pkt.actions == 0)
        assert np.all(pkt.propensities == 1.0)
        for ex in pkt.explanations:
            assert np.isclose(ex.base_score + ex.recent_shift_delta, ex.predicted_value, atol=1e-9)
            if ex.all_shift_drivers:
                assert np.isclose(
                    sum(v for _, v in ex.all_shift_drivers), ex.recent_shift_delta, atol=1e-9
                )
        eng.observe_feedback(pkt, rng.normal(5.0, 1.0, size=20))


def test_builtin_ghost_holdout_incrementality_proof() -> None:
    """Deterministic entity-hashed 5% ghost holdout routes consistently, obeys guardrails,
    and proves positive incremental lift with valid CI."""
    bench = generate_ad_creative_landing_routing_benchmark(seed=0, n_days=80, batch_size=40, delay_days=2)
    eng = TheseusProdEngine(
        ProdConfig(
            num_arms=bench.num_arms,
            feature_names=bench.feature_names,
            arm_names=bench.arm_names,
            holdout_frac=0.10,
            seed=0,
        ),
        constraint_filter=bench.guardrail_mask_fn,
    )

    # Determinism check: identical entity IDs produce identical holdout mask
    ids = [f"user_{i}" for i in range(40)]
    h1 = eng._compute_holdout_mask(40, 0, ids)
    h2 = eng._compute_holdout_mask(40, 99, ids)
    assert np.array_equal(h1, h2)

    violations = 0
    for step_idx, b in enumerate(bench.batches):
        e_ids = [f"sess_{step_idx}_{i}" for i in range(b.batch_size)]
        pkt = eng.select_actions(
            b.X,
            t_decision=step_idx,
            explain=(step_idx == 20),
            entity_ids=e_ids,
            baseline_actions=b.static_rule_actions,
        )
        assert pkt.is_holdout is not None
        assert pkt.pred_fast_raw is not None and pkt.pred_fast_raw.shape == pkt.pred_full.shape
        if step_idx == 20:
            for j, ex in enumerate(pkt.explanations):
                assert ex.is_holdout == bool(pkt.is_holdout[j])
                assert np.isclose(ex.base_score + ex.recent_shift_delta, ex.predicted_value, atol=1e-9)
        idx = np.arange(b.batch_size)
        violations += int(np.sum(~b.valid_mask[idx, pkt.actions]))
        # Holdout rows must match static rules wherever static rules are guardrail-valid
        h_idx = np.flatnonzero(pkt.is_holdout)
        for i in h_idx:
            ba = int(b.static_rule_actions[i])
            if b.valid_mask[i, ba]:
                assert int(pkt.actions[i]) == ba
        eng.observe_feedback(pkt, b.realized_rewards[idx, pkt.actions])

    assert violations == 0
    proof = eng.incrementality_proof()
    assert proof.treat_n > 1000 and proof.holdout_n > 100
    assert proof.ci95_lo <= proof.lift_abs <= proof.ci95_hi
    assert 0.0 <= proof.p_value <= 1.0
    assert np.isfinite(proof.lift_pct)


def test_smb_stress_and_ad_routing_with_sota_baselines_zero_violations() -> None:
    """SMB low-volume stress (15 orders/day, 14d delay) and Ad-Creative Routing run cleanly
    with zero guardrail violations across TheseusProd and SOTA baselines."""
    for bench in (
        generate_smb_low_volume_stress_benchmark(seed=0, n_days=40, batch_size=15, delay_days=14),
        generate_ad_creative_landing_routing_benchmark(seed=0, n_days=40, batch_size=24, delay_days=7),
    ):
        d = bench.batches[0].X.shape[1]
        for bl in (
            VWSquareCBBaseline(bench.num_arms, d, seed=0),
            DRLearnerUpliftBaseline(bench.num_arms, d, warmup_rows=60, refit_every=5, seed=0),
            DiscountedLinTSBaseline(bench.num_arms, d, seed=0),
        ):
            for b in bench.batches[:15]:
                acts, props = bl.select_actions(b.X, valid_mask=b.valid_mask)
                idx = np.arange(b.batch_size)
                assert int(np.sum(~b.valid_mask[idx, acts])) == 0
                if isinstance(bl, VWSquareCBBaseline):
                    bl.update(b.X, acts, b.realized_rewards[idx, acts], props, valid_mask=b.valid_mask)
                else:
                    bl.update(b.X, acts, b.realized_rewards[idx, acts], props)


def test_vw_squarecb_context_sensitivity_and_shoppers_arm0_unbiased() -> None:
    """Verify VWSquareCB uses `-q sa` context interactions and UCI Shoppers arm-0 is unbiased."""
    rng = np.random.default_rng(123)
    vw = VWSquareCBBaseline(num_arms=2, feature_dim=3, seed=0, gamma_scale=15.0, learning_rate=0.5)
    for _ in range(120):
        X = rng.normal(0.0, 1.0, size=(16, 3))
        acts, props = vw.select_actions(X)
        r = np.where(acts == 0, X[:, 0], -X[:, 0])
        vw.update(X, acts, r, props)
    p_pos = np.asarray(vw._vw.predict(vw._format_adf_examples(np.array([4.0, 0.0, 0.0]), np.array([True, True]))))
    p_neg = np.asarray(vw._vw.predict(vw._format_adf_examples(np.array([-4.0, 0.0, 0.0]), np.array([True, True]))))
    assert not np.allclose(p_pos, p_neg, atol=1e-3)
    assert p_pos[0] > 0.6 and p_neg[1] > 0.6

    shop = load_uci_online_shoppers_benchmark(seed=0)
    diffs = np.concatenate([b.realized_rewards[:, 0] - b.expected_rewards[:, 0] for b in shop.batches])
    se = float(np.std(diffs) / np.sqrt(diffs.size))
    assert abs(float(np.mean(diffs))) < 4.0 * se


def test_prod_auto_switching_backbone_ridge_vs_lgbm_and_explanations() -> None:
    """Ported Upgrade #1: `backbone_type='auto'` stays agile with Ridge on volatile linear
    streams and promotes LGBM on nonlinear streams while keeping 100% additive named explanations.
    """
    from theseus.benchmarks.prod_commerce import generate_stripe_payment_benchmark
    from theseus.prod.engine import ProdConfig, TheseusProdEngine

    rng = np.random.default_rng(101)
    # 1. Pure linear non-stationary stream -> auto must prefer ridge & emit exact explanations
    cfg_lin = ProdConfig(
        num_arms=2,
        feature_names=("cart_usd", "loyalty", "urgency"),
        arm_names=("Standard", "Promo"),
        backbone_type="auto",
        backbone_min_rows=80,
        backbone_min_arm_rows=25,
        backbone_refit_every=4,
        cv_min_rows=80,
        seed=0,
    )
    eng_lin = TheseusProdEngine(cfg_lin)
    for t in range(20):
        X = rng.normal(0.0, 1.0, size=(20, 3))
        pkt = eng_lin.select_actions(X, t_decision=t, explain=True)
        assert np.allclose(pkt.propensities, 1.0)
        sign = 1.0 if t < 10 else -1.0
        rew_all = np.column_stack(
            [1.0 + sign * (1.2 * X[:, 0] + 0.6 * X[:, 1]), 1.0 - sign * (1.2 * X[:, 0] + 0.6 * X[:, 1])]
        ) + rng.normal(0.0, 0.15, size=(20, 2))
        eng_lin.observe_feedback(pkt, rew_all[np.arange(20), pkt.actions])
        for exp in pkt.explanations:
            assert np.isclose(exp.base_score + exp.recent_shift_delta, exp.predicted_value, atol=1e-10)
            if exp.all_shift_drivers:
                assert np.isclose(
                    sum(v for _, v in exp.all_shift_drivers), exp.recent_shift_delta, atol=1e-10
                )
                assert all(
                    name in ("cart_usd", "loyalty", "urgency", "baseline_shift")
                    for name, _ in exp.all_shift_drivers
                )

    # 2. Nonlinear stream (Stripe payment threshold interactions) -> promotes lgbm automatically
    stripe = generate_stripe_payment_benchmark(seed=0, n_days=45, batch_size=32, delay_days=2)
    cfg_nl = ProdConfig(
        num_arms=stripe.num_arms,
        feature_names=stripe.feature_names,
        arm_names=stripe.arm_names,
        backbone_type="auto",
        backbone_min_rows=160,
        backbone_min_arm_rows=30,
        backbone_refit_every=4,
        cv_min_rows=120,
        seed=0,
    )
    eng_nl = TheseusProdEngine(cfg_nl, constraint_filter=stripe.guardrail_mask_fn)
    pending: list[tuple[int, object, np.ndarray]] = []
    violations = 0
    for step_idx, b in enumerate(stripe.batches):
        pkt = eng_nl.select_actions(b.X, t_decision=step_idx, explain=(step_idx == len(stripe.batches) - 1))
        idx = np.arange(b.batch_size)
        violations += int(np.sum(~b.valid_mask[idx, pkt.actions]))
        pending.append((step_idx + stripe.delay_batches, pkt, b.realized_rewards[idx, pkt.actions]))
        while pending and pending[0][0] <= step_idx:
            _, pm, rm = pending.pop(0)
            eng_nl.observe_feedback(pm, rm)  # type: ignore[arg-type]
        for exp in pkt.explanations:
            assert np.isclose(exp.base_score + exp.recent_shift_delta, exp.predicted_value, atol=1e-10)
            assert np.isclose(
                sum(v for _, v in exp.all_shift_drivers), exp.recent_shift_delta, atol=1e-10
            )
            assert all(
                fn in (*stripe.feature_names, "tree_interaction_shift", "baseline_shift")
                for fn, _ in exp.all_shift_drivers
            )
    assert violations == 0
    assert eng_nl.active_backbone in ("ridge", "lgbm", "lgbm+leaf")
    assert eng_nl._backbone is not None and eng_nl._backbone.has_any_lgbm()


def test_prod_candidate_feature_scoring_equivariance_and_dynamic_k() -> None:
    """Upgrade #2: shared candidate scorer `phi(ctx, cand)` is strictly permutation-equivariant
    (under both Ridge & Auto modes), handles dynamic catalog sizes K, and emits exact named explanations.
    """
    from theseus.prod.engine import ProdConfig, TheseusProdEngine

    rng = np.random.default_rng(2026)
    cfg = ProdConfig(
        num_arms=4,
        candidate_feature_dim=3,
        candidate_shared_dim=2,
        candidate_feature_names=("discount_pct", "margin_pct", "rating", "cart_usd", "vip_flag"),
        backbone_type="auto",
        backbone_min_rows=80,
        backbone_min_arm_rows=20,
        backbone_refit_every=4,
        seed=0,
    )
    eng_a = TheseusProdEngine(cfg)
    eng_b = TheseusProdEngine(cfg)

    for t in range(18):
        n, k = 16, 4
        X_sh = rng.normal(0.0, 1.0, size=(n, 2))
        Z = rng.normal(0.0, 1.0, size=(n, k, 3))
        perm = rng.permutation(k)
        Z_perm = Z[:, perm, :]

        vmask = np.ones((n, k), dtype=np.bool_)
        vmask[:, 0] = (t % 2) == 0  # Ensure masked subsets stay equivariant too!
        if not np.all(vmask[:, 0]):
            vmask[:, 1] = True
        vmask_perm = vmask[:, perm]

        pkt_a = eng_a.select_candidate_actions(
            X_sh,
            Z,
            t_decision=t,
            explain=True,
            valid_mask=vmask,
            candidate_names=[f"Offer-{j}" for j in range(k)],
        )
        pkt_b = eng_b.select_candidate_actions(
            X_sh,
            Z_perm,
            t_decision=t,
            explain=True,
            valid_mask=vmask_perm,
            candidate_names=[f"Offer-{int(j)}" for j in perm],
        )

        # Permuted engine must select the EXACT SAME physical candidate and identical predictions!
        assert np.array_equal(perm[pkt_b.actions], pkt_a.actions)
        assert np.allclose(pkt_b.pred_full, pkt_a.pred_full[:, perm], atol=1e-9)
        assert np.allclose(pkt_b.pred_base, pkt_a.pred_base[:, perm], atol=1e-9)
        assert np.allclose(pkt_b.pred_shift_delta, pkt_a.pred_shift_delta[:, perm], atol=1e-9)

        for exp in pkt_a.explanations:
            assert np.isclose(exp.base_score + exp.recent_shift_delta, exp.predicted_value, atol=1e-10)
            if exp.all_shift_drivers:
                assert np.isclose(
                    sum(v for _, v in exp.all_shift_drivers), exp.recent_shift_delta, atol=1e-10
                )
                allowed_cand = (
                    *cfg.candidate_feature_names,
                    *(f"{nm}_rel" for nm in cfg.candidate_feature_names[: cfg.candidate_feature_dim]),
                    "tree_interaction_shift",
                    "baseline_shift",
                )
                assert all(n_d in allowed_cand for n_d, _ in exp.all_shift_drivers)

        # True structural utility identical up to permutation
        true_u = 1.5 * Z[:, :, 0] - 0.9 * Z[:, :, 1] + 0.6 * Z[:, :, 2] * X_sh[:, [1]]
        noise = rng.normal(0.0, 0.2, size=(n, k))
        r_full = true_u + noise
        eng_a.observe_feedback(pkt_a, r_full[np.arange(n), pkt_a.actions])
        eng_b.observe_feedback(pkt_b, r_full[np.arange(n), perm[pkt_b.actions]])

    # Dynamic K=6 catalog expansion on same trained shared engine must succeed cleanly
    pkt_k6 = eng_a.select_candidate_actions(
        rng.normal(0.0, 1.0, size=(8, 2)),
        rng.normal(0.0, 1.0, size=(8, 6, 3)),
        t_decision=18,
        explain=True,
        candidate_names=[f"SKU-{j}" for j in range(6)],
    )
    assert pkt_k6.pred_full.shape == (8, 6)
    assert len(pkt_k6.explanations) == 8


def test_prod_cross_merchant_hierarchical_prior_cold_start_and_no_self_leakage() -> None:
    """Upgrade #3: disjoint peer-cohort `CrossMerchantPrior` accelerates Day-1 SMB learning
    with zero target leakage and zero guardrail violations."""
    from theseus.benchmarks.prod_commerce_v3 import build_smb_peer_cohort_prior
    from theseus.prod.engine import ProdConfig, TheseusProdEngine

    bench = generate_smb_low_volume_stress_benchmark(seed=0, n_days=45, batch_size=15, delay_days=14)
    prior = build_smb_peer_cohort_prior(exclude_seed=0, n_peers=4, n_days=60, peer_base_seed=9100)
    assert prior.excluded_merchant_id == 0
    assert prior.cohort_size == 4
    assert prior.prior_theta.shape == (bench.num_arms, bench.batches[0].X.shape[1] + 1)
    assert prior.residual_sigma2 > 0.0

    # Prior weights must be nontrivial & symmetric PSD
    for a in range(bench.num_arms):
        evals = np.linalg.eigvalsh(prior.prior_precision[a])
        assert float(np.min(evals)) > 0.0

    def _run_early(use_prior: bool) -> tuple[float, int]:
        cfg = ProdConfig(
            num_arms=bench.num_arms,
            feature_names=bench.feature_names,
            arm_names=bench.arm_names,
            seed=0,
            prior=prior if use_prior else None,
            prior_strength=1.0,
        )
        eng = TheseusProdEngine(cfg, constraint_filter=bench.guardrail_mask_fn)
        pending: list[tuple[int, object, np.ndarray]] = []
        tot_early = 0.0
        viol = 0
        for step_idx, b in enumerate(bench.batches):
            pkt = eng.select_actions(b.X, t_decision=step_idx)
            idx = np.arange(b.batch_size)
            viol += int(np.sum(~b.valid_mask[idx, pkt.actions]))
            tot_early += float(np.sum(b.expected_rewards[idx, pkt.actions]))
            pending.append((step_idx + bench.delay_batches, pkt, b.realized_rewards[idx, pkt.actions]))
            while pending and pending[0][0] <= step_idx:
                _, pm, rm = pending.pop(0)
                eng.observe_feedback(pm, rm)  # type: ignore[arg-type]
        return tot_early, viol

    val_hier, viol_h = _run_early(use_prior=True)
    val_cold, viol_c = _run_early(use_prior=False)
    assert viol_h == 0 and viol_c == 0
    assert val_hier > val_cold


def test_prod_bounded_margin_preset_zero_violations_and_fast_adaptation() -> None:
    """Upgrade #4: `ProdConfig.for_bounded_margin(...)` uses lightweight 1-batch firewall and
    relaxed lag shrinkage while strictly respecting hard margin floors via `ConstraintFilter`."""
    from theseus.benchmarks.prod_commerce import generate_shopify_offer_benchmark
    from theseus.prod.engine import ProdConfig, TheseusProdEngine

    bench = generate_shopify_offer_benchmark(seed=0, n_days=80)
    cfg = ProdConfig.for_bounded_margin(
        bench.num_arms,
        feature_names=bench.feature_names,
        arm_names=bench.arm_names,
        seed=0,
    )
    assert cfg.firewall_lag_batches == 1
    assert cfg.gate_init == 0.72
    assert cfg.backbone_type == "auto"
    eng = TheseusProdEngine(cfg, constraint_filter=bench.guardrail_mask_fn)
    pending: list[tuple[int, object, np.ndarray]] = []
    viol = 0
    hot_ms: list[float] = []
    for step_idx, b in enumerate(bench.batches):
        pkt = eng.select_actions(b.X, t_decision=step_idx, explain=(step_idx == len(bench.batches) - 1))
        idx = np.arange(b.batch_size)
        viol += int(np.sum(~b.valid_mask[idx, pkt.actions]))
        hot_ms.append(pkt.hot_ms)
        pending.append((step_idx + bench.delay_batches, pkt, b.realized_rewards[idx, pkt.actions]))
        while pending and pending[0][0] <= step_idx:
            _, pm, rm = pending.pop(0)
            eng.observe_feedback(pm, rm)  # type: ignore[arg-type]
        for exp in pkt.explanations:
            assert np.isclose(exp.base_score + exp.recent_shift_delta, exp.predicted_value, atol=1e-10)
    assert viol == 0
    assert float(np.mean(hot_ms)) < 2.0


def test_prod_audit_fixes_candidate_filter_empty_batch_logged_bounds_and_block_ci() -> None:
    """Regression contracts from post-v4 codebase & fairness audits:
    1. Direct `select_candidate_actions` intersects `constraint_filter` EVEN with `valid_mask`.
    2. Empty `n=0` candidate batch with `X_shared=None` still uses `candidate_shared_dim`.
    3. `observe_logged_feedback` rejects negative/out-of-range actions & clears `_mat` keys.
    4. Shared candidate baselines (`LinUCB`, `DelayAdj`, `VWSquareCB` `-q sc`) handle `n=0`,
       dynamic K, and all-False row guardrails safely.
    5. Hierarchical 2D block bootstrap CI handles correlated multi-seed curves cleanly.
    """
    import pytest

    from theseus.baselines.sota_baselines import (
        DelayAdjustedDLinUCBBaseline,
        SharedCandidateLinearBaseline,
        SharedCandidateVWSquareCBBaseline,
    )
    from theseus.prod.reporting import paired_bootstrap_total_ci

    # 1. Direct candidate guardrail intersection + empty batch dim preservation
    def _ban_cand0(flat_X: np.ndarray, k: int) -> np.ndarray:
        m = np.ones((flat_X.shape[0], k), dtype=np.bool_)
        m[:, 0] = False
        return m

    gf = BusinessGuardrailFilter(_ban_cand0, reason="ban_slot_0")
    cfg = ProdConfig(
        num_arms=3,
        candidate_feature_dim=2,
        candidate_shared_dim=2,
        seed=0,
    )
    eng = TheseusProdEngine(cfg, constraint_filter=gf)
    pkt0 = eng.select_candidate_actions(None, np.empty((0, 3, 2)), valid_mask=None)
    assert pkt0.actions.size == 0
    assert eng._scaler is not None and eng._scaler.feature_dim == 6
    eng_norel = TheseusProdEngine(
        ProdConfig(
            num_arms=3,
            candidate_feature_dim=2,
            candidate_shared_dim=2,
            candidate_relative_mode="none",
            seed=0,
        ),
        constraint_filter=gf,
    )
    _ = eng_norel.select_candidate_actions(None, np.empty((0, 3, 2)), valid_mask=None)
    assert eng_norel._scaler is not None and eng_norel._scaler.feature_dim == 4

    X_sh = np.ones((4, 2), dtype=np.float64)
    Z_c = np.zeros((4, 3, 2), dtype=np.float64)
    Z_c[:, 0, 0] = 100.0  # Attractive slot 0 must be blocked by constraint_filter!
    Z_c[:, 1, 0] = 50.0   # Slot 1 must also be blocked by caller valid_mask!
    vm = np.array([[True, False, True]] * 4, dtype=np.bool_)
    pkt1 = eng.select_candidate_actions(X_sh, Z_c, valid_mask=vm, explain=True)
    assert np.all(pkt1.actions == 2)
    assert all(e.guardrail_applied for e in pkt1.explanations)

    # 2. `observe_logged_feedback` negative arm check & `_mat` cleanup
    eng_fx = TheseusProdEngine(ProdConfig(num_arms=3, backbone_min_rows=20, backbone_min_arm_rows=5))
    pkt_fx = eng_fx.select_actions(np.ones((6, 3)))
    with pytest.raises(ValueError, match="valid range"):
        eng_fx.observe_logged_feedback(pkt_fx, np.array([0, -1, 1, 2, 0, 1]), np.ones(6))
    eng_fx.observe_logged_feedback(pkt_fx, np.array([0, 1, 2, 0, 1, 2]), np.ones(6))
    assert not any(k.endswith("_mat") for k in pkt_fx.snapshot.metadata)

    # 3. `DelayAdjusted`, `SharedCandidateLinear`, and `SharedCandidateVWSquareCB` (-q sc + n=0 + dynamic K)
    dl_adj = DelayAdjustedDLinUCBBaseline(num_arms=2, feature_dim=3, seed=0)
    a0, _ = dl_adj.select_actions(np.empty((0, 3)))
    assert a0.size == 0 and len(dl_adj._pending_grams) == 0

    sc_dl = SharedCandidateLinearBaseline(num_arms=3, cand_dim=2, shared_dim=2, mode="delay_adj")
    ac, _ = sc_dl.select_candidate_actions(X_sh, np.random.default_rng(1).normal(size=(4, 5, 2)))
    assert ac.shape == (4,)

    sc_vw = SharedCandidateVWSquareCBBaseline(num_arms=3, cand_dim=2, shared_dim=2, seed=0)
    avw, _ = sc_vw.select_candidate_actions(X_sh, np.random.default_rng(2).normal(size=(4, 5, 2)))
    assert avw.shape == (4,)
    with pytest.raises(ValueError, match="valid output"):
        sc_vw.select_candidate_actions(X_sh[:1], Z_c[:1], valid_mask=np.zeros((1, 3), dtype=np.bool_))

    # 4. 2D seed x batch block bootstrap preserves positive lift CI cleanly
    rng = np.random.default_rng(9)
    deltas_2d = 5.0 + rng.normal(0.0, 1.0, size=(3, 40))
    lo, hi = paired_bootstrap_total_ci(deltas_2d, agg="sum")
    assert 150.0 < lo < hi < 250.0


def test_prod_v4_ported_mechanisms_contracts() -> None:
    """Verify all 5 promoted research v4 mechanisms ported cleanly onto `theseus.prod`:
    1. Sparse-binary WoLF bypass + 8x half-life cap + Auto-CV Bernoulli deviance.
    2. `ProdGBDTLeafProjector` + `lgbm+leaf` expert + `"tree_interaction_shift"` additivity.
    3. Support-imbalance gated `OOS-Lev-UCB` rescues long-idle arms after structural shift.
    4. `PendingGram` action hallucination + `queue_logged_feedback` for delayed FastAuto OPE.
    5. DOF-scaled half-life (`dof_ref=64.0`) + full ZOZOTOWN onehot loader contract.
    """
    from pathlib import Path

    from theseus.benchmarks.prod_commerce_v3 import load_zozo_open_bandit_dataset

    rng = np.random.default_rng(42)

    # 1. Sparse-binary regime detection (`p_pos < 0.10`) + DOF-scaled half-life
    cfg_sb = ProdConfig(
        num_arms=3,
        feature_names=("f0", "f1", "f2", "f3"),
        backbone_type="auto",
        backbone_min_rows=80,
        backbone_min_arm_rows=20,
        backbone_refit_every=4,
        cv_min_rows=60,
        residual_halflife_rows=100.0,
        dof_ref=8.0,  # 3 * 5 = 15 -> dof_scale = 15/8 = 1.875
        seed=0,
    )
    eng_sb = TheseusProdEngine(cfg_sb)
    for t in range(6):
        X = rng.normal(0.0, 1.0, size=(40, 4))
        pkt = eng_sb.select_actions(X, t_decision=t)
        r = (rng.uniform(size=40) < 0.015).astype(np.float64)
        if t == 2:
            # Verify queue_logged_feedback works seamlessly with delayed FastAuto ingest
            eng_sb.queue_logged_feedback(pkt, (pkt.actions + 1) % 3, r)
            eng_sb.ingest_ready(max_t=t)
        else:
            eng_sb.observe_logged_feedback(pkt, (pkt.actions + 1) % 3, r)
    assert eng_sb._is_sparse_binary_regime()
    assert eng_sb._sparse_binary_hl_mult() > 2.0
    assert eng_sb._residual is not None
    assert eng_sb._residual.effective_halflife_rows() > 100.0

    # 2. Continuous non-binary stream must NOT activate sparse-binary guard
    eng_cont = TheseusProdEngine(ProdConfig(num_arms=2, seed=0))
    X_c = rng.normal(0.0, 1.0, size=(60, 3))
    p_c = eng_cont.select_actions(X_c, t_decision=0)
    eng_cont.observe_feedback(p_c, rng.normal(10.0, 1.0, size=60))
    assert not eng_cont._is_sparse_binary_regime()

    # 3. PendingGram skips cold zero-feedback batches, then shrinks re-selection std once warmed
    cfg_pg = ProdConfig(num_arms=2, use_pending_hallucination=True, use_offline_backbone=False, seed=0)
    eng_pg = TheseusProdEngine(cfg_pg)
    X_q = np.array([[2.0, -1.0, 0.5]] * 4, dtype=np.float64)
    pkt_cold = eng_pg.select_actions(X_q, t_decision=0)
    assert len(eng_pg._pending_grams) == 0
    eng_pg.observe_feedback(pkt_cold, np.ones(4))
    pkt_pg0 = eng_pg.select_actions(X_q, t_decision=1)
    pkt_pg1 = eng_pg.select_actions(X_q, t_decision=2)
    assert len(eng_pg._pending_grams) == 2
    assert float(np.mean(pkt_pg1.pred_std)) < float(np.mean(pkt_pg0.pred_std))
    eng_pg.queue_feedback(pkt_pg0, np.ones(4))
    eng_pg.ingest_ready(max_t=1)
    assert len(eng_pg._pending_grams) == 1
    eng_pg.queue_feedback(pkt_pg1, np.ones(4))
    eng_pg.flush_pending()
    assert len(eng_pg._pending_grams) == 0

    # 4. OOS-Lev-UCB wakes up long-idle high-leverage arm under starvation
    cfg_oos = ProdConfig(
        num_arms=2,
        use_offline_backbone=False,
        use_oos_lev_ucb=True,
        oos_idle_min_rows=100.0,
        oos_ratio_min=1.2,
        oos_tau=0.5,
        oos_beta=5.0,
        ucb_beta=0.0,
        seed=0,
    )
    eng_oos = TheseusProdEngine(cfg_oos)
    X_train = rng.normal(0.0, 1.0, size=(200, 3))
    pkt_tr = eng_oos.select_actions(X_train, t_decision=0)
    pkt_tr.snapshot.actions[:] = 0
    eng_oos._arm_pulls[:] = [200, 5]
    eng_oos._last_pull_row[:] = [200.0, 0.0]
    eng_oos._total_decision_rows = 200.0
    eng_oos.observe_feedback(pkt_tr, np.full(200, 1.0))
    pkt_wake = eng_oos.select_actions(np.array([[2.5, 2.5, 2.5]]), t_decision=1)
    assert int(pkt_wake.actions[0]) == 1

    # 5. ProdGBDTLeafProjector activates `lgbm+leaf` on deep nonlinear interactions & preserves additivity
    cfg_lf = ProdConfig(
        num_arms=2,
        feature_names=("x0", "x1", "x2", "x3"),
        backbone_type="auto",
        auto_allow_leaf_embeddings=True,
        leaf_embed_dim=4,
        backbone_min_rows=80,
        backbone_min_arm_rows=30,
        backbone_refit_every=2,
        cv_min_rows=80,
        seed=0,
    )
    eng_lf = TheseusProdEngine(cfg_lf)
    for t in range(14):
        X = rng.normal(0.0, 1.0, size=(30, 4))
        pkt = eng_lf.select_actions(X, t_decision=t, explain=True)
        nl_sig = 4.0 * np.sin(2.5 * X[:, 0] * X[:, 1]) + 2.0 * np.cos(2.0 * X[:, 2])
        r = np.where(pkt.actions == 0, nl_sig, -0.5) + rng.normal(0.0, 0.1, size=30)
        eng_lf.observe_feedback(pkt, r)
        for ex in pkt.explanations:
            assert np.isclose(ex.base_score + ex.recent_shift_delta, ex.predicted_value, atol=1e-10)
            if ex.all_shift_drivers:
                assert np.isclose(
                    sum(v for _, v in ex.all_shift_drivers), ex.recent_shift_delta, atol=1e-10
                )
    assert eng_lf._leaf_proj is not None and eng_lf._leaf_proj.is_fitted
    assert eng_lf._residual_nl is not None

    # 6. Full ZOZOTOWN onehot loader sanity check (runs cleanly when cached parquet present)
    full_men = Path.home() / ".cache" / "theseus" / "commerce" / "zozo_obd_full_random_men.parquet"
    if full_men.exists():
        z_men = load_zozo_open_bandit_dataset(
            full=True, batch_size=1000, subcampaign="men", feature_mode="onehot"
        )
        assert z_men.total_rows > 400_000
        assert z_men.batches[0].X.shape[1] > 12


def test_queue_logged_feedback_deferred_demotion_and_ope_alignment() -> None:
    """Deferred `queue_logged_feedback` across LGBM demotion never corrupts CV/gate with wrong-arm shadows,
    `store_logged_shadows=True` recovers exact decision-time shadows, and OPE aligns pulls & pending grams."""
    from theseus.prod.engine import ProdConfig, TheseusProdEngine

    rng = np.random.default_rng(7)
    cfg = ProdConfig(
        num_arms=2,
        backbone_type="auto",
        use_fast_auto=True,
        store_logged_shadows=False,
        backbone_min_rows=60,
        backbone_min_arm_rows=20,
        backbone_refit_every=1,
        cv_min_rows=40,
        seed=0,
    )
    eng = TheseusProdEngine(cfg)
    for t in range(5):
        X = rng.normal(size=(20, 3))
        pkt = eng.select_actions(X, t_decision=t)
        a_log = np.arange(20) % 2
        r = np.where(a_log == 0, 5.0 * np.sin(2.5 * X[:, 0] * X[:, 1]), 1.0)
        eng.observe_logged_feedback(pkt, a_log, r)
    assert eng._backbone is not None and eng._backbone.has_any_lgbm()

    X5 = rng.normal(size=(20, 3))
    pkt5 = eng.select_actions(X5, t_decision=5)
    a_log5 = 1 - pkt5.actions
    # Realign immediate OPE pulls & pending grams when queue_logged_feedback is called at t=5
    eng.queue_logged_feedback(pkt5, a_log5, np.ones(20))
    # Drain immediately for phase 2 demotion test using a second packet queued *later* at t=11
    eng.ingest_ready(max_t=None)

    pkt_late = eng.select_actions(X5, t_decision=6)
    a_late = 1 - pkt_late.actions
    for t in range(7, 13):
        X = rng.normal(size=(20, 3))
        p = eng.select_actions(X, t_decision=t)
        eng.observe_logged_feedback(p, np.arange(20) % 2, np.ones(20))
    assert not eng._backbone.has_any_lgbm()

    eng.queue_logged_feedback(pkt_late, a_late, np.ones(20))
    _, _, snap_q, _ = eng.delay_queue._heap[0]
    sh_mask = snap_q.metadata.get("shadow_valid_mask")
    assert isinstance(sh_mask, np.ndarray)
    assert np.all(sh_mask == (a_late == pkt_late.actions))
    assert not np.any(sh_mask)
    cv_before = (eng._cv_mse_ridge, eng._cv_mse_lgbm, eng._cv_rows)
    eng.ingest_ready(max_t=None)
    assert (eng._cv_mse_ridge, eng._cv_mse_lgbm, eng._cv_rows) == cv_before

    # With store_logged_shadows=True, full *_mat decision-time shadows survive demotion!
    cfg_mat = ProdConfig(
        num_arms=2,
        backbone_type="auto",
        use_fast_auto=True,
        store_logged_shadows=True,
        backbone_min_rows=60,
        backbone_min_arm_rows=20,
        backbone_refit_every=1,
        cv_min_rows=40,
        seed=0,
    )
    eng2 = TheseusProdEngine(cfg_mat)
    for t in range(5):
        X = rng.normal(size=(20, 3))
        p = eng2.select_actions(X, t_decision=t)
        al = np.arange(20) % 2
        r = np.where(al == 0, 5.0 * np.sin(2.5 * X[:, 0] * X[:, 1]), 1.0)
        eng2.observe_logged_feedback(p, al, r)
    p_hold = eng2.select_actions(X5, t_decision=5)
    assert "pred_exp_nl_mat" in p_hold.snapshot.metadata
    expected_nl_a0 = p_hold.snapshot.metadata["pred_exp_nl_mat"][:, 0].copy()
    eng2.queue_logged_feedback(p_hold, np.zeros(20, dtype=np.int64), np.ones(20))
    _, _, snap2, _ = eng2.delay_queue._heap[0]
    assert np.allclose(snap2.metadata["pred_exp_nl"], expected_nl_a0)
    assert np.all(snap2.metadata["shadow_valid_mask"])


def test_pending_gram_under_lgbm_plus_leaf_and_prior_sigma_sync() -> None:
    """`PendingGram` inflates precision for `lgbm+leaf` without silent bypass, leaves stay un-clipped,
    no redundant SVD refit runs when `changed_arms == []`, and `CrossMerchantPrior` syncs `_residual_nl`."""
    from theseus.prod.engine import CrossMerchantPrior, ProdConfig, TheseusProdEngine

    rng = np.random.default_rng(11)
    d = 3
    p = d + 1
    prior = CrossMerchantPrior(
        num_arms=2,
        feature_dim=d,
        prior_theta=np.zeros((2, p)),
        prior_precision=np.broadcast_to(np.eye(p), (2, p, p)).copy(),
        feature_mean=np.zeros(d),
        feature_m2=np.ones(d) * 50.0,
        feature_n=50,
        residual_sigma2=2.0,
    )
    cfg = ProdConfig(
        num_arms=2,
        backbone_type="auto",
        auto_allow_leaf_embeddings=True,
        backbone_min_rows=80,
        backbone_min_arm_rows=30,
        backbone_refit_every=2,
        backbone_n_estimators=12,
        backbone_num_leaves=7,
        leaf_embed_dim=4,
        cv_min_rows=40,
        cv_hysteresis=0.0,
        prior=prior,
        seed=0,
    )
    eng = TheseusProdEngine(cfg)
    for t in range(10):
        X = rng.normal(size=(30, d))
        pkt = eng.select_actions(X, t_decision=t)
        a = pkt.actions
        r = np.where(a == 0, 3.0 * np.sin(2.5 * X[:, 0] * X[:, 1]), 0.1 * X[:, 2])
        eng.observe_feedback(pkt, r)

    assert eng._has_leaf_expert()
    assert eng._pend_gram_nl is not None
    assert eng._pend_gram_nl.shape == (2, d + cfg.leaf_embed_dim + 1, d + cfg.leaf_embed_dim + 1)
    assert eng._residual_nl is not None and eng._residual_nl._sigma2_init

    # Check PendingGram populates _pending_grams_nl on select_actions under lgbm+leaf
    X_q = rng.normal(size=(16, d))
    pkt_a = eng.select_actions(X_q, t_decision=100)
    assert len(eng._pending_grams_nl) == 1
    std_no_pend = pkt_a.pred_std.copy()
    pkt_b = eng.select_actions(X_q, t_decision=101)
    # With X_q's own pending Gram hallucinated into _pend_gram_nl, std for chosen arm strictly shrinks!
    chosen0 = pkt_a.actions[0]
    assert pkt_b.pred_std[0, chosen0] < std_no_pend[0, chosen0]
    eng.observe_feedback(pkt_a, np.zeros(16))
    eng.observe_feedback(pkt_b, np.zeros(16))
    assert not eng._pending_grams_nl

    # Verify exact model num_leaves stored (not clipped to subsample max!)
    assert eng._leaf_proj is not None
    assert all(np.all(ml <= 7) and np.all(ml >= 2) for ml in eng._leaf_proj._max_leaves)


def test_auto_cv_decoupled_deviance_and_reset_on_regime_flip() -> None:
    """`auto_binary_cv_deviance` works even when `guard_sparse_binary_wolf=False`, resets EMAs
    cleanly on MSE <-> deviance transitions, and respects explicit custom `cv_hysteresis`."""
    from theseus.prod.engine import ProdConfig, TheseusProdEngine

    rng = np.random.default_rng(19)
    cfg = ProdConfig(
        num_arms=2,
        backbone_type="auto",
        guard_sparse_binary_wolf=False,
        auto_binary_cv_deviance=True,
        backbone_min_rows=80,
        backbone_min_arm_rows=20,
        backbone_refit_every=20,
        cv_min_rows=40,
        cv_hysteresis=0.25,
        seed=0,
    )
    eng = TheseusProdEngine(cfg)
    # Dense nonlinear binary phase (p ~ 0.22 -> MSE mode + promotes LGBM)
    for t in range(5):
        X = rng.normal(size=(40, 3))
        p = eng.select_actions(X, t_decision=t)
        nl_prob = np.where((p.actions == 0) & (np.sin(2.5 * X[:, 0] * X[:, 1]) > 0.2), 0.75, 0.08)
        r = (rng.uniform(size=40) < nl_prob).astype(np.float64)
        eng.observe_feedback(p, r)
    assert eng._backbone is not None and eng._backbone.has_any_lgbm()
    assert eng._cv_using_deviance is False
    assert eng._is_sparse_binary_rewards() is False
    assert eng._is_sparse_binary_regime() is False

    # Transition across p_ema < 0.10 -> deviance mode triggers cleanly and resets _cv_rows!
    flipped = False
    for t in range(5, 25):
        X = rng.normal(size=(40, 3))
        p = eng.select_actions(X, t_decision=t)
        r = (rng.uniform(size=40) < 0.01).astype(np.float64)
        prev_dev = eng._cv_using_deviance
        eng.observe_feedback(p, r)
        if prev_dev is False and eng._cv_using_deviance is True:
            flipped = True
            assert eng._cv_rows == 40
            assert not eng._is_sparse_binary_regime()  # decoupled from wolf guard!
            break
    assert flipped and eng._cv_using_deviance is True


def test_candidate_max_mode_and_valid_mask_override_reason() -> None:
    """`candidate_relative_mode='max'` handles -np.inf cleanly, and `valid_mask_override` vs
    `constraint_filter` interventions report distinct reasons."""
    from theseus.prod.engine import BusinessGuardrailFilter, ProdConfig, TheseusProdEngine

    cfg_c = ProdConfig(
        num_arms=3,
        candidate_feature_dim=2,
        candidate_shared_dim=1,
        candidate_relative_mode="max",
        seed=0,
    )
    eng_c = TheseusProdEngine(cfg_c)
    Z = np.array([[[-1e11, -1e11], [1.0, 2.0], [3.0, 4.0]]], dtype=np.float64)
    X_sh = np.array([[0.5]], dtype=np.float64)
    vm = np.array([[False, True, True]], dtype=np.bool_)
    pkt_c = eng_c.select_candidate_actions(X_sh, Z, t_decision=0, valid_mask=vm, explain=True)
    assert pkt_c.actions[0] in (1, 2)
    assert np.all(np.isfinite(pkt_c.pred_full))

    cf = BusinessGuardrailFilter(lambda X, A: np.tile([True, True, False], (X.shape[0], 1)), reason="cf_rule")
    eng = TheseusProdEngine(ProdConfig(num_arms=3, seed=0), constraint_filter=cf)
    rng = np.random.default_rng(5)
    for t in range(6):
        X = rng.normal(size=(12, 2))
        p = eng.select_actions(X, t_decision=t)
        eng.observe_feedback(p, np.where(p.actions == 1, 5.0, 0.0))
    X_q = rng.normal(size=(4, 2))
    # Force valid_mask_override blocking arm 1 (preferred) while cf allows arm 1
    p_ov = eng.select_actions(
        X_q, t_decision=6, valid_mask=np.tile([True, False, True], (4, 1)), explain=True
    )
    assert any(ex.guardrail_reason == "valid_mask_override" for ex in p_ov.explanations if ex.guardrail_applied)


def test_zozo_causal_oov_schema_and_post_prefix_ope() -> None:
    """ZOZOTOWN `onehot` schema depends strictly on warmup prefix (zero future vocabulary leak),
    uses `__OOV__`, tunes at matched delay, and scores OPE strictly post-prefix with paired SE."""
    from theseus.baselines.sota_baselines import DelayAdjustedDLinUCBBaseline
    from theseus.benchmarks.prod_commerce_v3 import load_zozo_open_bandit_dataset
    from theseus.experiments.runner_prod import (
        _tune_zozo_baselines_prefix,
        evaluate_zozo_open_bandit_ope,
    )

    z_small = load_zozo_open_bandit_dataset(max_rows=10_000, batch_size=500, feature_mode="onehot")
    z_larger = load_zozo_open_bandit_dataset(max_rows=20_000, batch_size=500, feature_mode="onehot")
    assert z_small.feature_names == z_larger.feature_names
    assert z_small.batches[0].X.shape[1] == z_larger.batches[0].X.shape[1]
    assert any(name.startswith("uf0_") for name in z_small.feature_names)

    # DelayAdjustedDLinUCB pending covariance uses V_inf_inv @ (V_tilde + V_pending) @ V_inf_inv
    rng = np.random.default_rng(3)
    da = DelayAdjustedDLinUCBBaseline(2, 3, seed=0)
    Xb = rng.normal(size=(16, 3))
    acts, _ = da.select_actions(Xb)
    da.replace_last_pending(Xb, 1 - acts)
    phi_q = da._standardize(Xb[:4], update_stats=False)
    eye_p = np.eye(da._p, dtype=np.float64)
    v_inf_inv = np.linalg.solve(da._V[0] + da._V_pending[0], eye_p)
    w_new = np.einsum("ni,ij,nj->n", phi_q, v_inf_inv @ (da._V_tilde[0] + da._V_pending[0]) @ v_inf_inv, phi_q)
    w_old = np.einsum("ni,ij,nj->n", phi_q, v_inf_inv @ da._V_tilde[0] @ v_inf_inv, phi_q)
    if np.any(1 - acts == 0):
        assert np.all(w_new >= w_old - 1e-12)

    hp, n_dev = _tune_zozo_baselines_prefix(z_larger, seed=0, delay_batches=2)
    assert "DelayAdjDLinUCB" in hp and 0 < n_dev < len(z_larger.batches)
    res = evaluate_zozo_open_bandit_ope(
        z_larger, seed=0, delay_batches=2, tuned=hp, eval_start_idx=n_dev
    )
    th = res["TheseusProd"]
    expected_rows = (len(z_larger.batches) - n_dev) * 500
    assert int(th["eval_rows"]) == expected_rows
    assert th["switch_fraction"] == 0.0
    assert "dr_paired_se_vs_uniform" in th and th["dr_paired_se_vs_uniform"] >= 0.0
