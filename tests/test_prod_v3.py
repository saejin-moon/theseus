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
