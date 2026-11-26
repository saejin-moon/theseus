"""Stage 1 (`prod` branch) Hardened Engine, Guardrail, Explainability & Commerce Contract Tests."""

from __future__ import annotations

import numpy as np

from theseus.benchmarks.prod_commerce import (
    generate_shopify_offer_benchmark,
    generate_stripe_payment_benchmark,
    load_uci_online_retail_benchmark,
)
from theseus.experiments.runner_prod import _eval_smb_baseline, _eval_theseus_prod
from theseus.prod.engine import (
    BusinessGuardrailFilter,
    ProdConfig,
    TheseusProdEngine,
)
from theseus.prod.reporting import compute_merchant_roi_summary, render_merchant_report_md


def test_prod_guardrails_exact_clamped_explanations_and_no_false_flags() -> None:
    rng = np.random.default_rng(7)
    feat_names = ("cart_usd", "margin", "mobile", "returning")
    arm_names = ("None", "FreeShip", "10Pct", "20Pct")

    # 1. Permanently forbidden arm 1 MUST produce 0 false guardrail_applied flags when arm 0 wins!
    forbid_arm1 = BusinessGuardrailFilter(
        lambda X, k: np.column_stack(
            [
                np.ones(X.shape[0], dtype=np.bool_),
                np.zeros(X.shape[0], dtype=np.bool_),  # permanently forbidden
                np.ones(X.shape[0], dtype=np.bool_),
                np.ones(X.shape[0], dtype=np.bool_),
            ]
        ),
        reason="disabled_promo",
    )
    eng_perm = TheseusProdEngine(
        ProdConfig(num_arms=4, feature_names=feat_names, arm_names=arm_names, seed=0),
        constraint_filter=forbid_arm1,
    )
    for step in range(8):
        X = rng.normal(0.0, 1.0, size=(15, 4))
        pkt = eng_perm.select_actions(X, t_decision=step, explain=True)
        assert np.all(pkt.actions != 1)
        # Arm 0 clearly dominates so unconstrained choice is Arm 0 -> 0 guardrail interventions after warmup!
        r = np.where(pkt.actions == 0, 20.0, 2.0)
        eng_perm.observe_feedback(pkt, r)
    pkt_final = eng_perm.select_actions(rng.normal(0.0, 1.0, size=(15, 4)), t_decision=8, explain=True)
    assert pkt_final.guardrail_interventions == 0
    assert all(not ex.guardrail_applied for ex in pkt_final.explanations)

    # 2. Exact additive identity on BOTH predicted_value AND all_shift_drivers (even under clamping!)
    guard = BusinessGuardrailFilter(
        lambda X, k: np.column_stack(
            [
                np.ones(X.shape[0], dtype=np.bool_),
                np.ones(X.shape[0], dtype=np.bool_),
                np.ones(X.shape[0], dtype=np.bool_),
                X[:, 1] >= 0.35,
            ]
        ),
        reason="margin_floor",
    )
    cfg = ProdConfig(
        num_arms=4,
        feature_names=feat_names,
        arm_names=arm_names,
        backbone_min_rows=120,
        backbone_min_arm_rows=20,
        backbone_refit_every=4,
        firewall_lag_batches=2,
        seed=7,
    )
    engine = TheseusProdEngine(cfg, constraint_filter=guard)
    for step in range(14):
        X = np.column_stack(
            [
                rng.uniform(20.0, 200.0, size=25),
                rng.uniform(0.15, 0.55, size=25),
                rng.binomial(1, 0.5, size=25),
                rng.binomial(1, 0.5, size=25),
            ]
        )
        pkt = engine.select_actions(X, t_decision=step, explain=True)
        assert np.all(pkt.propensities == 1.0)
        assert np.all(guard.get_mask(X, 4)[np.arange(25), pkt.actions])
        for ex in pkt.explanations:
            assert np.isclose(ex.base_score + ex.recent_shift_delta, ex.predicted_value, atol=1e-9)
            if ex.all_shift_drivers:
                assert np.isclose(
                    sum(c for _, c in ex.all_shift_drivers), ex.recent_shift_delta, atol=1e-9
                )
        r = np.where(pkt.actions == 3, 25.0, 10.0) + rng.normal(0.0, 0.5, size=25)
        engine.observe_feedback(pkt, r)

    # Force an extreme outlier context to trigger heavy-tail clamping & re-check exact driver sum!
    X_extreme = np.array([[5000.0, 0.50, 1.0, 1.0]], dtype=np.float64)
    pkt_ext = engine.select_actions(X_extreme, t_decision=99, explain=True)
    ex0 = pkt_ext.explanations[0]
    assert np.isclose(ex0.base_score + ex0.recent_shift_delta, ex0.predicted_value, atol=1e-9)
    if ex0.all_shift_drivers:
        assert np.isclose(sum(c for _, c in ex0.all_shift_drivers), ex0.recent_shift_delta, atol=1e-9)
    assert engine.backbone_refits >= 1
    assert engine.total_guardrail_interventions >= 1


def test_prod_constant_arm_and_ctr_scale_invariance_and_reanchoring() -> None:
    rng = np.random.default_rng(13)

    # 1. Constant-target arm must NOT promote a LightGBM tree over unpenalized Ridge!
    cfg_const = ProdConfig(
        num_arms=2, backbone_min_rows=80, backbone_min_arm_rows=20, backbone_refit_every=2, seed=0
    )
    eng_const = TheseusProdEngine(cfg_const)
    for step in range(8):
        X = rng.normal(0.0, 1.0, size=(20, 3))
        pkt = eng_const.select_actions(X, t_decision=step)
        r = np.full(20, 10.0, dtype=np.float64)
        eng_const.observe_feedback(pkt, r)
    assert eng_const._backbone is not None
    assert all(b is None for b in eng_const._backbone._lgbm_boosters)

    # 2. Small CTR-scale rewards in [0, 0.04]: reward_scale & pred_std stay proportional (no 0.25 floor!)
    cfg_ctr = ProdConfig(num_arms=2, use_offline_backbone=False, seed=0)
    eng_ctr = TheseusProdEngine(cfg_ctr)
    for step in range(10):
        X = rng.normal(0.0, 1.0, size=(20, 3))
        pkt = eng_ctr.select_actions(X, t_decision=step)
        r = np.clip(0.02 + 0.008 * X[:, 0] * (2 * pkt.actions - 1), 0.0, 0.05)
        eng_ctr.observe_feedback(pkt, r)
    pkt_c = eng_ctr.select_actions(rng.normal(0.0, 1.0, size=(10, 3)), t_decision=10)
    assert float(np.mean(pkt_c.pred_std)) < 0.05  # properly scaled to CTR magnitude!

    # 3. Empty batch & 1D context input safety
    pkt_empty = eng_ctr.select_actions(np.empty((0, 3), dtype=np.float64), t_decision=11)
    assert pkt_empty.actions.shape == (0,)
    eng_ctr.observe_feedback(pkt_empty, np.empty(0, dtype=np.float64))
    pkt_1d = eng_ctr.select_actions(np.array([0.1, 0.2, 0.3], dtype=np.float64), t_decision=12)
    assert pkt_1d.actions.shape == (1,)

    # 4. Post-refit re-anchoring: changed arm resets & re-anchors cleanly while unchanged arm
    #    residual matrices AND `_sigma2_ema` remain 100% BIT-IDENTICAL!
    cfg_ra = ProdConfig(
        num_arms=2,
        firewall_lag_batches=2,
        backbone_min_rows=140,
        backbone_min_arm_rows=40,
        backbone_refit_every=1,
        seed=0,
    )
    eng_ra = TheseusProdEngine(cfg_ra)
    for step in range(9):
        X = rng.normal(0.0, 1.0, size=(30, 3))
        pkt = eng_ra.select_actions(X, t_decision=step)
        # Force balanced exploration via direct feedback rewards:
        # Arm 0 = strong nonlinear XOR/product -> promotes LightGBM; Arm 1 = pure constant -> stays Ridge!
        a_forced = np.arange(30, dtype=np.int64) % 2
        pkt.snapshot.actions[:] = a_forced
        r = np.where(
            a_forced == 0,
            25.0 * np.sin(2.5 * X[:, 0]) * np.cos(2.5 * X[:, 1]),
            5.0,
        )
        # Capture Arm 1 residual state immediately before confirmation triggers refit
        if eng_ra._residual is not None and eng_ra.backbone_generation == 0 and eng_ra._conf_rows >= 120:
            lam1_before = eng_ra._residual._lam[1].copy()
            b1_before = eng_ra._residual._b[1].copy()
            delta1_before = eng_ra._residual._delta[1].copy()
            sigma2_before = eng_ra._residual._sigma2_ema
            # Directly invoke _confirm_into_backbone (isolates re-anchoring from step-level update_weights)
            Xf, af, rf = eng_ra._firewall_buf.popleft()
            eng_ra._confirm_into_backbone(Xf, af, rf)
            assert eng_ra.backbone_generation >= 1
            assert eng_ra._backbone is not None
            assert eng_ra._backbone._lgbm_boosters[0] is not None
            assert eng_ra._backbone._lgbm_boosters[1] is None
            assert np.array_equal(eng_ra._residual._lam[1], lam1_before)
            assert np.array_equal(eng_ra._residual._b[1], b1_before)
            assert np.array_equal(eng_ra._residual._delta[1], delta1_before)
            assert eng_ra._residual._sigma2_ema == sigma2_before
            break
        eng_ra.observe_feedback(pkt, r)
    assert eng_ra.backbone_generation >= 1


def test_prod_lag_gate_phase_collapse_and_batch_reordering() -> None:
    rng = np.random.default_rng(19)

    # 1. Phase-inverted periodic stream -> g_lag collapses < 0.15
    cfg_inv = ProdConfig(
        num_arms=2,
        use_offline_backbone=False,
        gate_halflife_rows=80.0,
        gate_prior_weight=5.0,
        residual_halflife_rows=40.0,
        seed=1,
    )
    eng_inv = TheseusProdEngine(cfg_inv)
    delay = 6
    pending: list[tuple[int, object, np.ndarray]] = []
    for step in range(48):
        X = rng.normal(0.0, 1.0, size=(20, 3))
        phase = float(np.sin(2.0 * np.pi * step / 12.0))
        pkt = eng_inv.select_actions(X, t_decision=step)
        r = phase * (2.0 * pkt.actions - 1.0) + rng.normal(0.0, 0.1, size=20)
        pending.append((step + delay, pkt, r))
        while pending and pending[0][0] <= step:
            _, pm, rm = pending.pop(0)
            eng_inv.observe_feedback(pm, rm)  # type: ignore[arg-type]
    assert eng_inv.delay_confidence < 0.15

    # 2. Persistent shift -> g_lag climbs > 0.70
    cfg_per = ProdConfig(
        num_arms=2,
        use_offline_backbone=False,
        gate_halflife_rows=80.0,
        gate_prior_weight=5.0,
        residual_halflife_rows=80.0,
        seed=1,
    )
    eng_per = TheseusProdEngine(cfg_per)
    for step in range(36):
        X = rng.normal(0.0, 1.0, size=(20, 3))
        pkt = eng_per.select_actions(X, t_decision=step)
        sign = 1.0 if step < 12 else -1.5
        r = sign * X[:, 0] * (2.0 * pkt.actions - 1.0) + rng.normal(0.0, 0.08, size=20)
        eng_per.observe_feedback(pkt, r)
    assert eng_per.delay_confidence > 0.70

    # 3. Genuine ascending t_decision reordering via observe_feedback_batch + skipped IDs!
    eng_ord = TheseusProdEngine(ProdConfig(num_arms=2, use_offline_backbone=False, seed=0))
    ingested_ts: list[int] = []
    orig_ingest = eng_ord._ingest_snapshot

    def spy_ingest(snap, rew):  # type: ignore[no-untyped-def]
        ingested_ts.append(snap.t_decision)
        orig_ingest(snap, rew)

    eng_ord._ingest_snapshot = spy_ingest  # type: ignore[method-assign]
    p0 = eng_ord.select_actions(rng.normal(size=(8, 3)), t_decision=0)
    _p1_dropped = eng_ord.select_actions(rng.normal(size=(8, 3)), t_decision=1)
    p2 = eng_ord.select_actions(rng.normal(size=(8, 3)), t_decision=2)
    p4 = eng_ord.select_actions(rng.normal(size=(8, 3)), t_decision=4)
    # Deliver out-of-order batch [4, 2, 0] with 1 and 3 dropped -> ingested strictly as [0, 2, 4]!
    eng_ord.observe_feedback_batch(
        [(p4, rng.normal(size=8)), (p2, rng.normal(size=8)), (p0, rng.normal(size=8))]
    )
    assert ingested_ts == [0, 2, 4]


def test_prod_e2e_shopify_stripe_uci_span_and_report_rendering() -> None:
    # 1. Verify UCI Online Retail II spans FULL 2 years with post-warmup Q4 peak events!
    uci = load_uci_online_retail_benchmark(seed=0)
    assert len(uci.batches) >= 200
    post_warmup_peaks = [i for i, b in enumerate(uci.batches) if i >= 40 and b.is_peak_event]
    assert len(post_warmup_peaks) >= 15  # both Q4 2010 and Q4 2011 present post-warmup!

    # 2. End-to-end Shopify & Stripe benchmarks + Switch-DR & negative-lift formatting test
    for bench in (
        generate_shopify_offer_benchmark(seed=0, n_days=120),
        generate_stripe_payment_benchmark(seed=0, n_days=120),
    ):
        pcfg = ProdConfig(
            num_arms=bench.num_arms,
            feature_names=bench.feature_names,
            arm_names=bench.arm_names,
            seed=0,
        )
        res_th, exps, th_bv, _ = _eval_theseus_prod(
            bench, pcfg, "TheseusProd", seed=0, collect_explanations=True
        )
        res_rules, ru_bv = _eval_smb_baseline(bench, "StaticRules", seed=0)
        res_sml, _ = _eval_smb_baseline(bench, "StaticOfflineLGBM", seed=0)
        assert res_th.guardrail_violations == 0
        assert res_th.mean_hot_ms < 2.0
        assert res_th.total_value > res_rules.total_value
        assert res_th.total_value > res_sml.total_value
        assert len(exps) >= 2

        summary = compute_merchant_roi_summary(
            benchmark_name=bench.name,
            unit_label=bench.unit_label,
            method_seed_values={
                "TheseusProd": [res_th.total_value],
                "StaticRules": [res_rules.total_value],
                "StaticOfflineLGBM": [res_sml.total_value],
                "RollingLGBM": [res_sml.total_value],
                "OnlineDLinUCB": [res_rules.total_value],
            },
            peak_fdr_by_method={"TheseusProd": res_th.peak_fdr},
            guardrail_violations=res_th.guardrail_violations,
            mean_hot_ms=res_th.mean_hot_ms,
            mean_delay_confidence=res_th.mean_delay_confidence,
            batch_lift_vs_rules=th_bv - ru_bv,
            chargeback_rate_theseus=res_th.chargeback_rate,
            chargeback_rate_rules=res_rules.chargeback_rate,
            peak_recovery_batches=res_th.peak_recovery_batches,
            sample_explanations=exps,
        )
        md = render_merchant_report_md([summary])
        assert bench.name in md and "+-" not in md and "Top Drivers: warmup" not in md
        if bench.name == "stripe_payment_risk_retry":
            assert bench.batches[0].fraud_slip_probs == (1.0, 0.18, 0.85, 0.0)

    # 3. Seed-level fallback CI (when batch_lift_vs_rules is None) must bootstrap MEAN, not SUM!
    fb_summary = compute_merchant_roi_summary(
        benchmark_name="fallback_ci_check",
        unit_label="USD",
        method_seed_values={
            "TheseusProd": [200.0, 220.0, 210.0, 230.0, 190.0],
            "StaticRules": [100.0, 100.0, 100.0, 100.0, 100.0],
            "StaticOfflineLGBM": [150.0, 150.0, 150.0, 150.0, 150.0],
            "RollingLGBM": [160.0, 160.0, 160.0, 160.0, 160.0],
            "OnlineDLinUCB": [170.0, 170.0, 170.0, 170.0, 170.0],
        },
        peak_fdr_by_method={},
        guardrail_violations=0,
        mean_hot_ms=0.3,
        mean_delay_confidence=0.4,
        batch_lift_vs_rules=None,
    )
    lo, hi = fb_summary.lift_vs_rules_ci95
    assert 85.0 <= lo <= fb_summary.lift_vs_rules_abs <= hi <= 135.0
