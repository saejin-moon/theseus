"""Stage 1 (`prod` branch) Engine, Guardrail, Explainability & Commerce Contract Tests."""

from __future__ import annotations

import numpy as np

from theseus.benchmarks.prod_commerce import (
    generate_shopify_offer_benchmark,
    generate_stripe_payment_benchmark,
)
from theseus.experiments.runner_prod import _eval_smb_baseline, _eval_theseus_prod
from theseus.prod.engine import (
    BusinessGuardrailFilter,
    ProdConfig,
    TheseusProdEngine,
)
from theseus.prod.reporting import compute_merchant_roi_summary, render_merchant_report_md


def test_prod_guardrails_additive_explanation_and_offline_refit() -> None:
    rng = np.random.default_rng(7)
    feat_names = ("cart_usd", "margin", "mobile", "returning")
    arm_names = ("None", "FreeShip", "10Pct", "20Pct")

    # Forbid arm 3 whenever margin < 0.35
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
        backbone_min_arm_rows=15,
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
        # Deterministic propensity == 1.0
        assert np.all(pkt.propensities == 1.0)
        # Hard guardrail never violated
        mask = guard.get_mask(X, 4)
        assert np.all(mask[np.arange(25), pkt.actions])
        # Exact additive explanation identity for every row!
        assert len(pkt.explanations) == 25
        for ex in pkt.explanations:
            assert np.isclose(
                ex.base_score + ex.recent_shift_delta, ex.predicted_value, atol=1e-9
            )
            assert ex.chosen_arm_name in arm_names
            if ex.guardrail_applied:
                assert ex.guardrail_reason == "margin_floor"
            for fname, _ in ex.top_shift_drivers:
                assert fname in feat_names

        # Make arm 3 artificially lucrative to force guardrail interventions on low-margin rows
        r = np.where(pkt.actions == 3, 25.0, 10.0) + rng.normal(0.0, 0.5, size=25)
        engine.observe_feedback(pkt, r)

    assert engine.backbone_refits >= 1
    assert engine.total_guardrail_interventions >= 1


def test_prod_lag_gate_collapses_on_phase_inverted_delay_and_tracks_persistent_shift() -> None:
    rng = np.random.default_rng(19)

    # 1. Phase-inverted periodic stream: delay tau = half-period -> residual predicts opposite sign!
    cfg_inv = ProdConfig(
        num_arms=2,
        use_offline_backbone=False,
        gate_halflife_rows=80.0,
        gate_prior_weight=5.0,
        residual_decay=0.95,
        seed=1,
    )
    eng_inv = TheseusProdEngine(cfg_inv)
    delay = 6  # period = 12 batches -> delay=6 is exact 180-degree phase inversion!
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

    # 2. Persistent shift with tiny delay -> residual tracks cleanly & g_lag stays high!
    cfg_per = ProdConfig(
        num_arms=2,
        use_offline_backbone=False,
        gate_halflife_rows=80.0,
        gate_prior_weight=5.0,
        residual_decay=0.985,
        seed=1,
    )
    eng_per = TheseusProdEngine(cfg_per)
    for step in range(36):
        X = rng.normal(0.0, 1.0, size=(20, 3))
        pkt = eng_per.select_actions(X, t_decision=step)
        # Persistent regime shift at step 12 that stays constant for 24 batches!
        sign = 1.0 if step < 12 else -1.5
        r = sign * X[:, 0] * (2.0 * pkt.actions - 1.0) + rng.normal(0.0, 0.08, size=20)
        eng_per.observe_feedback(pkt, r)
    assert eng_per.delay_confidence > 0.70


def test_prod_non_deadlocking_abandoned_carts_and_e2e_commerce_benchmarks() -> None:
    # 1. Skipped / abandoned t_decision IDs never stall maturation
    cfg = ProdConfig(num_arms=3, use_offline_backbone=False, seed=0)
    eng = TheseusProdEngine(cfg)
    rng = np.random.default_rng(0)
    p0 = eng.select_actions(rng.normal(size=(10, 4)), t_decision=0)
    _p1_abandoned = eng.select_actions(rng.normal(size=(10, 4)), t_decision=1)  # never returns!
    p2 = eng.select_actions(rng.normal(size=(10, 4)), t_decision=2)
    assert eng.observe_feedback(p2, rng.normal(size=10)) == 1
    assert eng.observe_feedback(p0, rng.normal(size=10)) == 1

    # 2. End-to-end Shopify & Stripe benchmarks: 0 violations, < 2.5 ms Hot Path, beat StaticRules!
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
        res_th, exps = _eval_theseus_prod(
            bench, pcfg, "TheseusProd", seed=0, collect_explanations=True
        )
        res_rules = _eval_smb_baseline(bench, "StaticRules", seed=0)
        res_sml = _eval_smb_baseline(bench, "StaticOfflineLGBM", seed=0)
        assert res_th.guardrail_violations == 0
        assert res_th.mean_hot_ms < 2.5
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
            sample_explanations=exps,
        )
        md = render_merchant_report_md([summary])
        assert bench.name in md and "Incremental Lift vs. Rules" in md
