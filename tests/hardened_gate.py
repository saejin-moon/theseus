"""Stage 3B hardened verification gate targeting 24 critical spec invariants and edge cases.

Every test in this module is derived strictly from `SPEC.md` and `src/theseus/**/*.pyi`
using only public contracts (zero private attribute access).
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pytest

import theseus.eval.runner as eval_runner
from theseus.core.drift import BidirectionalTransferConflict
from theseus.core.math import LinearGLMModel, fit_glm_map
from theseus.core.memory import RegimeBank
from theseus.core.types import (
    ActionMask,
    HybridCandidate,
    OnlineFeatureScaler,
    TaskSpec,
    TheseusConfig,
)
from theseus.engine.adaptive import TheseusEngine
from theseus.engine.backbone import PluggableSlowBackbone
from theseus.engine.config import AdaptiveConfig, DecisionPacket
from theseus.engine.explain import paired_bootstrap_total_ci
from theseus.eval.baselines import VWSquareCBBaseline
from theseus.eval.benchmarks import (
    BanditBatch,
    BanditBenchmark,
    CommerceBatch,
    CommerceBenchmark,
    LoggedBanditBatch,
    LoggedBanditOPEBenchmark,
    load_zozo_open_bandit_dataset,
)
from theseus.eval.runner import (
    compute_post_shift_recovery,
    exact_sign_permutation_p,
    run_mdp_suite,
    run_prod_suite,
    tune_bandit_baselines_dev,
    tune_zozo_baselines_prefix,
)
from theseus.loops.bandit import (
    BanditCandidate,
    CorralArbiter,
    TheseusBanditLoop,
)
from theseus.loops.mdp import TheseusMDPQAgent
from theseus.loops.supervised import MetaArbiter

# ---------------------------------------------------------------------------
# Mutants #1 & #2: BidirectionalTransferConflict (z-significance & AND logic)
# ---------------------------------------------------------------------------


def test_mutant_01_transfer_conflict_requires_z_significance() -> None:
    """Mutant #1: BidirectionalTransferConflict must enforce z_old, z_new > z_threshold."""
    rng = np.random.default_rng(11)
    n = 16
    x_old = rng.normal(size=(n, 2))
    x_new = rng.normal(size=(n, 2))
    # Contradictory slopes with moderate noise so mean diffs exceed small tau=0.02
    # while z-scores remain well below a strict z_threshold=10.0.
    y_old = 2.0 * x_old[:, 0] + rng.normal(scale=0.6, size=n)
    y_new = -2.0 * x_new[:, 0] + rng.normal(scale=0.6, size=n)

    spec = TaskSpec("regression", 1)
    old_model: LinearGLMModel = fit_glm_map(x_old, y_old, spec, l2=1.0)
    new_model: LinearGLMModel = fit_glm_map(x_new, y_new, spec, l2=1.0)

    detector_strict = BidirectionalTransferConflict(tau=0.02, z_threshold=10.0, l2=1.0)
    res_strict = detector_strict.evaluate(
        x_old, y_old, x_new, y_new, old_model, new_model, spec
    )
    assert res_strict.old_degradation > 0.02
    assert res_strict.new_improvement > 0.02
    assert not res_strict.triggered

    # Also test standard z_threshold=1.645 with high-variance noisy slices (mean > tau, z <= 1.645)
    r_hi = np.random.default_rng(0)
    x_hi_old = r_hi.normal(size=(12, 2))
    x_hi_new = r_hi.normal(size=(12, 2))
    y_hi_old = 1.0 * x_hi_old[:, 0] + r_hi.normal(scale=2.5, size=12)
    y_hi_new = -1.0 * x_hi_new[:, 0] + r_hi.normal(scale=2.5, size=12)
    m_old = fit_glm_map(x_hi_old, y_hi_old, spec, l2=1.0)
    m_new = fit_glm_map(x_hi_new, y_hi_new, spec, l2=1.0)
    res_std = BidirectionalTransferConflict(tau=0.05, z_threshold=1.645, l2=1.0).evaluate(
        x_hi_old, y_hi_old, x_hi_new, y_hi_new, m_old, m_new, spec
    )
    assert res_std.old_degradation > 0.05
    assert res_std.new_improvement > 0.05
    assert not res_std.triggered


def test_mutant_02_transfer_conflict_requires_both_directions() -> None:
    """Mutant #2: Unidirectional shift (only new improves or only old degrades) must NOT trigger."""
    rng = np.random.default_rng(22)
    n = 40
    spec = TaskSpec("regression", 1)

    # Direction A: old has feature 1 == 0; new activates feature 1 with strong weight.
    # New model predicts old accurately (old_degradation <= 0), while old misses feature 1 on new.
    x_old = np.column_stack([rng.normal(size=n), np.zeros(n)])
    y_old = 2.0 * x_old[:, 0] + rng.normal(scale=0.05, size=n)
    x_new = rng.normal(size=(n, 2))
    y_new = 2.0 * x_new[:, 0] + 4.0 * x_new[:, 1] + rng.normal(scale=0.05, size=n)

    m_old = fit_glm_map(x_old, y_old, spec, l2=0.5)
    m_new = fit_glm_map(x_new, y_new, spec, l2=0.5)
    det = BidirectionalTransferConflict(tau=0.08, z_threshold=1.645, l2=0.5)
    res_a = det.evaluate(x_old, y_old, x_new, y_new, m_old, m_new, spec)
    assert res_a.new_improvement > 1.0
    assert res_a.old_degradation <= 0.08
    assert not res_a.triggered

    # Symmetric Direction B: new has feature 1 == 0; old uses feature 1.
    res_b = det.evaluate(x_new, y_new, x_old, y_old, m_new, m_old, spec)
    assert res_b.old_degradation > 1.0
    assert res_b.new_improvement <= 0.08
    assert not res_b.triggered

    # True bidirectional conflict MUST trigger
    y_opp = -2.0 * x_new[:, 0] - 4.0 * x_new[:, 1] + rng.normal(scale=0.05, size=n)
    m_opp = fit_glm_map(x_new, y_opp, spec, l2=0.5)
    res_true = det.evaluate(x_new, y_new, x_new, y_opp, m_new, m_opp, spec)
    assert res_true.triggered


# ---------------------------------------------------------------------------
# Mutants #3 & #4: RegimeBank hysteresis & dormancy culling floor
# ---------------------------------------------------------------------------


def test_mutant_03_regime_bank_hysteresis_margin() -> None:
    """Mutant #3: RegimeBank.select_active_regime must retain active regime within hysteresis_eps."""
    spec = TaskSpec("regression", 1)
    bank = RegimeBank(
        spec,
        l2=0.01,
        hysteresis_eps=0.5,
        use_hysteresis=True,
        incubation_batches=0,
    )
    x = np.ones((20, 2), dtype=np.float64)
    y_a = np.zeros(20, dtype=np.float64)
    y_b = np.full(20, 0.2, dtype=np.float64)

    reg_a = bank.spawn_regime(x, x, y_a, step=0, immediate_mature=True)
    reg_b = bank.spawn_regime(x, x, y_b, step=0, immediate_mature=True)

    # Activate regime A cleanly on y=0.0
    active_id, _ = bank.select_active_regime(x, y_a, step=1)
    assert active_id == reg_a.regime_id
    switches_before = bank.total_switches

    # Evaluate on y=0.18: regime B has lower loss (~0.0004 vs ~0.0324), diff < hysteresis_eps (0.5).
    active_id2, _ = bank.select_active_regime(x, np.full(20, 0.18), step=2)
    assert active_id2 == reg_a.regime_id
    assert bank.total_switches == switches_before

    # When loss gap exceeds hysteresis_eps (y=3.0), it MUST switch to regime B.
    active_id3: int | None = None
    for s in range(3, 12):
        active_id3, _ = bank.select_active_regime(x, np.full(20, 3.0), step=s)
    assert active_id3 == reg_b.regime_id
    assert bank.total_switches > switches_before


def test_mutant_04_regime_bank_cull_retains_at_least_one_mature() -> None:
    """Mutant #4: RegimeBank.cull_dormant must never drop below 1 mature specialist."""
    spec = TaskSpec("regression", 1)
    x = np.ones((10, 2), dtype=np.float64)
    y = np.zeros(10, dtype=np.float64)

    # Case 1: Single mature entry with active_regime_id unset (None)
    bank1 = RegimeBank(spec, dormancy_batches=2)
    bank1.spawn_regime(x, x, y, step=0, immediate_mature=True)
    culled1 = bank1.cull_dormant(step=100)
    assert len(bank1.mature_entries) == 1
    assert culled1 == []

    # Case 2: Multiple dormant mature entries without select_active_regime
    bank2 = RegimeBank(spec, dormancy_batches=2)
    for _ in range(3):
        bank2.spawn_regime(x, x, y, step=0, immediate_mature=True)
    bank2.cull_dormant(step=100)
    assert len(bank2.mature_entries) >= 1


# ---------------------------------------------------------------------------
# Mutant #5: PluggableSlowBackbone 1.5% OOS CV promotion margin
# ---------------------------------------------------------------------------


def test_mutant_05_backbone_lgbm_requires_1_5_pct_cv_margin() -> None:
    """Mutant #5: PluggableSlowBackbone must promote LightGBM iff lgbm_cv < 0.985 * ridge_cv."""
    rng = np.random.default_rng(7)
    n = 400
    x = rng.normal(size=(n, 4))
    scaler = OnlineFeatureScaler(4)
    x_std = scaler.transform_and_update(x)
    actions = np.zeros(n, dtype=np.int64)
    noise = 0.25 * rng.normal(size=n)
    xor_signal = np.where(x[:, 0] > 0, 1.0, -1.0) * np.where(x[:, 1] > 0, 1.0, -1.0)

    # Just below the 1.5% promotion threshold (lgbm_cv / ridge_cv in (0.985, 1.0))
    for c in (0.160, 0.161, 0.162, 0.163):
        y = 0.4 * x[:, 0] + c * xor_signal + noise
        cfg = AdaptiveConfig(
            num_arms=1,
            backbone_type="auto",
            backbone_min_arm_rows=40,
            backbone_n_estimators=60,
            backbone_num_leaves=15,
            backbone_lr=0.06,
            seed=0,
        )
        bb = PluggableSlowBackbone(1, 4, cfg)
        bb.refit_nonlinear(x, x_std, actions, y, force_cv=True)
        assert not bb.has_any_lgbm(), f"Expected no LGBM promotion at c={c}"

    # Above the 1.5% threshold, LGBM MUST promote
    y_strong = 0.4 * x[:, 0] + 0.166 * xor_signal + noise
    bb_strong = PluggableSlowBackbone(
        1,
        4,
        AdaptiveConfig(
            num_arms=1,
            backbone_type="auto",
            backbone_min_arm_rows=40,
            backbone_n_estimators=60,
            backbone_num_leaves=15,
            backbone_lr=0.06,
            seed=0,
        ),
    )
    bb_strong.refit_nonlinear(x, x_std, actions, y_strong, force_cv=True)
    assert bb_strong.has_any_lgbm()


# ---------------------------------------------------------------------------
# Mutants #6, #7, #8: TheseusEngine IRLS targets & candidate lexsort
# ---------------------------------------------------------------------------


def test_mutant_06_logged_feedback_sparse_binary_logit_irls() -> None:
    """Mutant #6: observe_logged_feedback must apply 1-step IRLS logit targeting on sparse {0,1}."""
    rng = np.random.default_rng(0)
    cfg_logit = AdaptiveConfig(
        num_arms=2,
        use_offline_backbone=False,
        use_lag_gate=False,
        use_wolf=False,
        guard_sparse_binary_wolf=False,
        bandit_sparse_binary_logit=True,
    )
    cfg_linear = AdaptiveConfig(
        num_arms=2,
        use_offline_backbone=False,
        use_lag_gate=False,
        use_wolf=False,
        guard_sparse_binary_wolf=False,
        bandit_sparse_binary_logit=False,
    )
    eng_logit = TheseusEngine(cfg_logit)
    eng_linear = TheseusEngine(cfg_linear)

    for step in range(15):
        x = rng.normal(size=(20, 3))
        pkt_a = eng_logit.select_actions(x, t_decision=step)
        pkt_b = eng_linear.select_actions(x, t_decision=step)
        la = np.zeros(20, dtype=np.int64)
        lr = np.zeros(20, dtype=np.float64)
        if step % 3 == 2:
            lr[0] = 1.0  # sparse positive rate (~1.7% < 10%)
        eng_logit.observe_logged_feedback(pkt_a, la, lr)
        eng_linear.observe_logged_feedback(pkt_b, la, lr)

    x_probe = np.ones((1, 3), dtype=np.float64)
    q_logit = eng_logit.select_actions(x_probe, t_decision=99)
    q_linear = eng_linear.select_actions(x_probe, t_decision=99)
    assert np.max(np.abs(q_logit.pred_fast_raw - q_linear.pred_fast_raw)) > 0.02


def test_mutant_07_supervised_irls_fisher_division_and_clip() -> None:
    """Mutant #7: observe_supervised must divide by Fisher weight p*(1-p) and clip to [-8, 8]."""
    cfg = AdaptiveConfig(
        num_arms=2,
        link_type="logit",
        use_offline_backbone=False,
        use_lag_gate=False,
        use_wolf=False,
        residual_l2=1.0,
        residual_halflife_rows=1000.0,
        clamp_sigma_mult=100.0,
    )
    eng = TheseusEngine(cfg)
    x = np.ones((20, 2), dtype=np.float64)
    y = np.ones(20, dtype=np.int64)

    # At p_base = 0.5, w = 0.25 -> (y - p_base)/w = [-2.0, +2.0] (4x larger than y - p_base)
    pkt1 = eng.predict_supervised(x, t_decision=0, task_type="classification")
    eng.observe_supervised(pkt1, y, task_type="classification")
    pkt2 = eng.predict_supervised(x[:1], t_decision=1, task_type="classification")
    # Un-divided mutant gives ~0.48; true IRLS gives ~1.90
    assert pkt2.pred_fast[0, 1] > 1.2
    assert pkt2.pred_fast[0, 0] < -1.2

    # Extreme backbone confidence (p_base ~ 0.99, y = 0) must still respect [-8, 8] clipping
    cfg_clip = AdaptiveConfig(
        num_arms=2,
        link_type="logit",
        use_offline_backbone=True,
        use_firewall=False,
        backbone_type="ridge",
        backbone_l2=0.01,
        use_lag_gate=False,
        use_wolf=False,
        residual_l2=1e-4,
        residual_halflife_rows=1000.0,
        clamp_sigma_mult=100.0,
    )
    eng_clip = TheseusEngine(cfg_clip)
    rng = np.random.default_rng(3)
    for step in range(25):
        xb = rng.normal(size=(20, 2))
        pk = eng_clip.predict_supervised(xb, t_decision=step, task_type="classification")
        eng_clip.observe_supervised(pk, np.ones(20, dtype=np.int64), task_type="classification")
    pk_ext = eng_clip.predict_supervised(np.ones((20, 2)), t_decision=25, task_type="classification")
    eng_clip.observe_supervised(pk_ext, np.zeros(20, dtype=np.int64), task_type="classification")
    pk_after = eng_clip.predict_supervised(np.ones((1, 2)), t_decision=26, task_type="classification")
    assert np.all(np.abs(pk_after.pred_fast) <= 8.5)


def test_mutant_08_candidate_selection_canonical_lexsort() -> None:
    """Mutant #8: select_candidate_actions must update Welford scaler in canonical lexsort order."""
    rng = np.random.default_rng(8)
    cfg1 = AdaptiveConfig(
        num_arms=3,
        candidate_feature_dim=2,
        candidate_shared_dim=0,
        candidate_relative_mode="none",
        use_offline_backbone=False,
    )
    cfg2 = AdaptiveConfig(
        num_arms=3,
        candidate_feature_dim=2,
        candidate_shared_dim=0,
        candidate_relative_mode="none",
        use_offline_backbone=False,
    )
    e1, e2 = TheseusEngine(cfg1), TheseusEngine(cfg2)

    for step in range(25):
        z = rng.uniform(0.1, 3.7, size=(3, 4, 2))
        perm = rng.permutation(4)
        e1.select_candidate_actions(None, z, t_decision=step)
        e2.select_candidate_actions(None, z[:, perm, :], t_decision=step)

    z_test = np.array([[[0.5, 1.2], [1.7, 0.4], [2.3, 3.1], [0.9, 2.0]]])
    r1 = e1.select_candidate_actions(None, z_test, t_decision=100)
    r2 = e2.select_candidate_actions(None, z_test, t_decision=100)
    assert np.array_equal(r1.pred_std, r2.pred_std)
    assert np.array_equal(r1.pred_full, r2.pred_full)


# ---------------------------------------------------------------------------
# Mutant #9: AdaptiveConfig holdout_frac upper bound 0.5
# ---------------------------------------------------------------------------


def test_mutant_09_adaptive_config_holdout_frac_bounds() -> None:
    """Mutant #9: AdaptiveConfig must reject holdout_frac > 0.5 or < 0.0."""
    AdaptiveConfig(num_arms=2, holdout_frac=0.0)
    AdaptiveConfig(num_arms=2, holdout_frac=0.5)
    for bad in (-0.01, 0.501, 0.75, 1.0):
        with pytest.raises(ValueError):
            AdaptiveConfig(num_arms=2, holdout_frac=bad)


# ---------------------------------------------------------------------------
# Mutant #10: paired_bootstrap_total_ci circular block bootstrap length
# ---------------------------------------------------------------------------


def test_mutant_10_paired_bootstrap_block_length() -> None:
    """Mutant #10: Default circular block bootstrap must use b_len ~ T^(1/3) > 1 on autocorrelated series."""
    # Strongly positively autocorrelated series of length T=216 (216^(1/3) = 6)
    cycle = np.concatenate([np.ones(18), -np.ones(18)])
    deltas = np.tile(cycle, 6)
    lo_auto, hi_auto = paired_bootstrap_total_ci(deltas, n_boot=1000, seed=42, block_len=None)
    lo_b1, hi_b1 = paired_bootstrap_total_ci(deltas, n_boot=1000, seed=42, block_len=1)
    width_auto = hi_auto - lo_auto
    width_b1 = hi_b1 - lo_b1
    assert width_auto > 1.7 * width_b1


# ---------------------------------------------------------------------------
# Mutants #11, #12, #13, #14: Loop ActionMask enforcement, regime switch, cooldown
# ---------------------------------------------------------------------------


def test_mutant_11_meta_arbiter_combine_enforces_mask() -> None:
    """Mutant #11: MetaArbiter.combine must enforce ActionMask on combined scores & probs."""
    spec = TaskSpec("multiclass", 3)
    arbiter = MetaArbiter(spec, TheseusConfig())
    cand = HybridCandidate(
        name="anchor",
        scores=np.array([[10.0, 1.0, 0.0]], dtype=np.float64),
        probs=np.array([[0.98, 0.01, 0.01]], dtype=np.float64),
        epistemic_var=np.ones((1, 3), dtype=np.float64),
        components=("anchor",),
    )
    mask = ActionMask(np.array([[False, True, True]], dtype=bool))
    ens_scores, probs, _ = arbiter.combine([cand], mask=mask)
    assert ens_scores[0, 0] <= -1e8
    assert probs is not None
    assert probs[0, 0] == 0.0
    assert np.isclose(np.sum(probs[0]), 1.0)


def test_mutant_12_corral_arbiter_compose_enforces_mask() -> None:
    """Mutant #12: CorralArbiter.compose_unified_policy must zero out masked arms after probe/floor."""
    arbiter = CorralArbiter(num_arms=3, config=TheseusConfig(propensity_floor=0.05))
    cand = BanditCandidate(
        name="anchor",
        scores=np.array([[10.0, 1.0, 0.0]], dtype=np.float64),
        epistemic_var=np.ones((1, 3), dtype=np.float64),
        policy_probs=np.array([[0.0, 0.5, 0.5]], dtype=np.float64),
        components=("anchor",),
    )
    p_probe = np.array([[0.8, 0.1, 0.1]], dtype=np.float64)
    gamma = np.array([0.2], dtype=np.float64)
    mask = ActionMask(np.array([[False, True, True]], dtype=bool))

    pi, _, _ = arbiter.compose_unified_policy([cand], p_probe=p_probe, gamma=gamma, mask=mask)
    assert pi[0, 0] == 0.0
    assert np.isclose(np.sum(pi[0]), 1.0)


def test_mutant_13_bandit_loop_lifts_corral_weights_on_regime_switch() -> None:
    """Mutant #13: TheseusBanditLoop.observe_feedback must call arbiter.on_regime_switch()."""
    rng = np.random.default_rng(1)
    cfg = TheseusConfig(
        use_regime_pool=True,
        use_hysteresis=False,
        bocpd_shift_threshold=0.25,
        spawn_cooldown_batches=1,
        min_era_size=10,
        conflict_tau=0.01,
    )
    loop = TheseusBanditLoop(num_arms=2, config=cfg)
    for step in range(15):
        x = rng.normal(size=(20, 3))
        pkt = loop.select_actions(x, t_decision=step)
        r = np.where(pkt.actions == 0, 1.0, 0.0)
        loop.observe_feedback(pkt, r)

    observed_lift = False
    for step in range(15, 25):
        x = rng.normal(size=(20, 3))
        pkt = loop.select_actions(x, t_decision=step)
        r = np.where(pkt.actions == 1, 2.0, -1.0)
        min_before = min(loop.arbiter.weights.values())
        prev_active = loop.bank.active_regime_id
        loop.observe_feedback(pkt, r)
        if loop.bank.active_regime_id != prev_active and min_before < 0.05:
            min_after = min(loop.arbiter.weights.values())
            assert min_after > 0.10
            observed_lift = True
    assert observed_lift


def test_mutant_14_bandit_loop_respects_spawn_cooldown() -> None:
    """Mutant #14: TheseusBanditLoop.observe_feedback must enforce spawn_cooldown_batches."""
    rng = np.random.default_rng(1)
    cooldown = 8
    cfg = TheseusConfig(
        use_regime_pool=True,
        spawn_cooldown_batches=cooldown,
        bocpd_shift_threshold=0.05,
        conflict_tau=0.001,
        min_era_size=10,
    )
    loop = TheseusBanditLoop(num_arms=2, config=cfg)
    spawn_steps: list[int] = []
    prev_spawns = loop.bank.total_spawns
    for step in range(20):
        x = rng.normal(size=(20, 3))
        pkt = loop.select_actions(x, t_decision=step)
        r = np.full(20, 4.0 if step % 2 == 0 else -4.0, dtype=np.float64)
        loop.observe_feedback(pkt, r)
        if loop.bank.total_spawns > prev_spawns:
            spawn_steps.append(step)
            prev_spawns = loop.bank.total_spawns

    assert len(spawn_steps) >= 2
    for s_prev, s_next in zip(spawn_steps, spawn_steps[1:], strict=False):
        assert s_next - s_prev >= cooldown


# ---------------------------------------------------------------------------
# Mutants #15 & #16: TheseusMDPQAgent Double-Q target & BOCPD hard target sync
# ---------------------------------------------------------------------------


def test_mutant_15_mdp_double_q_uses_polyak_target_not_online() -> None:
    """Mutant #15: TheseusMDPQAgent must evaluate next-state Q on lagged Polyak target network."""
    def run_probe(tau: float) -> tuple[float, float]:
        agent = TheseusMDPQAgent(
            num_actions=2,
            gamma=0.90,
            batch_size=4,
            target_tau=tau,
            bocpd_sync_thresh=1.1,
            config=AdaptiveConfig(
                num_arms=2,
                use_offline_backbone=False,
                use_lag_gate=False,
                use_wolf=False,
                use_firewall=False,
                residual_l2=0.1,
                clamp_sigma_mult=100.0,
            ),
            seed=0,
        )
        s0 = np.array([1.0, 0.0], dtype=np.float64)
        s1 = np.array([0.0, 1.0], dtype=np.float64)
        for _ in range(4):
            agent.observe_transition(s0, 0, 0.0, s0)
        for _ in range(4):
            agent.observe_transition(s1, 0, 3.0, s1)
        q_s1 = agent.select_action(s1)[1]
        for _ in range(4):
            agent.observe_transition(s0, 0, 0.0, s1)
        q_s0 = agent.select_action(s0)[1]
        return q_s1, q_s0

    q_s1_slow, q_s0_slow = run_probe(1e-9)
    _, q_s0_instant = run_probe(1.0)
    assert q_s1_slow > 1.0
    assert q_s0_slow < 0.1
    assert q_s0_instant > 1.0


def test_mutant_16_mdp_bocpd_triggers_hard_target_sync() -> None:
    """Mutant #16: TheseusMDPQAgent must trigger hard target sync when changepoint_prob >= thresh."""
    agent = TheseusMDPQAgent(
        num_actions=2,
        gamma=0.90,
        batch_size=4,
        target_tau=0.01,
        bocpd_sync_thresh=0.20,
        config=AdaptiveConfig(
            num_arms=2,
            use_offline_backbone=False,
            use_lag_gate=False,
            residual_halflife_rows=20.0,
            shift_halflife_rows=10.0,
        ),
        seed=0,
    )
    s0 = np.array([1.0, 0.0], dtype=np.float64)
    for _ in range(12):
        agent.observe_transition(s0, 0, 0.0, s0)
    for _ in range(8):
        agent.observe_transition(s0, 0, 4.0, s0)
    assert agent.hard_sync_count >= 1


# ---------------------------------------------------------------------------
# Mutants #17–#20: Evaluation statistics, recovery, MDP post-shift, guardrails
# ---------------------------------------------------------------------------


def test_mutant_17_exact_sign_permutation_mc_includes_ties() -> None:
    """Mutant #17: exact_sign_permutation_p MC path (n > 12) must include >= obs ties."""
    assert exact_sign_permutation_p(np.zeros(14, dtype=np.float64), seed=0, n_perms=500) == 1.0
    assert exact_sign_permutation_p(np.zeros(10, dtype=np.float64), seed=0, n_perms=500) == 1.0
    assert exact_sign_permutation_p(np.ones(14, dtype=np.float64), seed=0, n_perms=1000) < 0.01


def test_mutant_18_post_shift_recovery_looks_forward() -> None:
    """Mutant #18: compute_post_shift_recovery must scan forward cp + h, not backward cp - h."""
    # Pre-shift is bad (2.0), recovers at cp + 3
    losses_rec = np.array([2.0] * 10 + [2.0, 2.0, 2.0, 0.05, 0.05, 0.05], dtype=np.float64)
    oracle = np.zeros_like(losses_rec)
    rec_h = compute_post_shift_recovery(
        losses_rec, changepoint_steps=[10], oracle_losses=oracle, margin=0.1, max_horizon=5
    )
    assert rec_h == 3.0

    # Pre-shift is good (0.05), post-shift never recovers (2.0)
    losses_never = np.array([0.05] * 10 + [2.0] * 6, dtype=np.float64)
    rec_never = compute_post_shift_recovery(
        losses_never, changepoint_steps=[10], oracle_losses=oracle, margin=0.1, max_horizon=5
    )
    assert rec_never >= 5.0


def test_mutant_19_run_mdp_suite_post_shift_reward_uses_second_half() -> None:
    """Mutant #19: run_mdp_suite must compute post_shift_reward over rews[horizon // 2:]."""
    results = run_mdp_suite(
        seeds=(0,),
        horizon=400,
        theseus_configs={"theseus_check": AdaptiveConfig(num_arms=5, use_offline_backbone=False)},
    )
    by_method = {r.method: r for r in results}
    fitted_q = by_method["FittedQ"]
    rolling_q = by_method["RollingQ"]
    theseus_res = by_method["theseus_check"]

    # Pre-shift first half is similar for RollingQ & FittedQ; second half post-shift diverges sharply.
    assert rolling_q.post_shift_reward - fitted_q.post_shift_reward > 0.8
    assert theseus_res.post_shift_reward - fitted_q.post_shift_reward > 1.2


def test_mutant_20_run_prod_suite_counts_guardrail_violations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutant #20: run_prod_suite must count out-of-mask guardrail violations."""
    def make_tiny_commerce() -> CommerceBenchmark:
        batches = []
        for _ in range(4):
            x = np.ones((5, 2), dtype=np.float64)
            exp = np.tile([1.0, 0.0], (5, 1))
            mask = np.tile([False, True], (5, 1))
            batches.append(
                CommerceBatch(
                    X=x,
                    expected_rewards=exp,
                    realized_rewards=exp.copy(),
                    valid_mask=mask,
                    baseline_actions=np.ones(5, dtype=np.int64),
                    optimal_valid_rewards=np.zeros(5, dtype=np.float64),
                )
            )
        return CommerceBenchmark(
            name="TinyP2",
            unit_label="USD",
            num_arms=2,
            feature_names=("f0", "f1"),
            arm_names=("a0", "a1"),
            batches=batches,
            delay_batches=0,
            guardrail_mask_fn=lambda X, k: np.tile([False, True], (X.shape[0], 1)),
        )

    orig_sel = TheseusEngine.select_actions

    def violating_select(
        self: TheseusEngine,
        X: np.ndarray,
        t_decision: int | None = None,
        explain: bool = False,
        valid_mask: np.ndarray | None = None,
        entity_ids: list[str] | None = None,
        baseline_actions: np.ndarray | None = None,
    ) -> DecisionPacket:
        pkt = orig_sel(
            self,
            X,
            t_decision=t_decision,
            explain=explain,
            valid_mask=valid_mask,
            entity_ids=entity_ids,
            baseline_actions=baseline_actions,
        )
        return DecisionPacket(
            t_decision=pkt.t_decision,
            actions=np.zeros_like(pkt.actions),  # violates valid_mask [False, True]
            propensities=pkt.propensities,
            pred_base=pkt.pred_base,
            pred_fast_raw=pkt.pred_fast_raw,
            pred_shift_delta=pkt.pred_shift_delta,
            pred_full=pkt.pred_full,
            pred_std=pkt.pred_std,
            g_lag=pkt.g_lag,
            beta_used=pkt.beta_used,
            guardrail_interventions=pkt.guardrail_interventions,
            hot_ms=pkt.hot_ms,
            snapshot=pkt.snapshot,
            explanations=pkt.explanations,
            is_holdout=pkt.is_holdout,
        )

    monkeypatch.setattr(eval_runner, "make_commerce_benchmark", lambda b_key, seed=0: make_tiny_commerce())
    monkeypatch.setattr(TheseusEngine, "select_actions", violating_select)

    summaries = run_prod_suite(
        benchmarks=["p2"], seeds=1, include_ablations=False, include_zozo=False
    )
    assert summaries[0].guardrail_violations == 20


# ---------------------------------------------------------------------------
# Mutants #21, #22, #23, #24: Zero-leakage causal tuning/vocab & VW reward sign
# ---------------------------------------------------------------------------


def test_mutant_21_tune_bandit_baselines_dev_zero_leakage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutant #21: tune_bandit_baselines_dev must tune strictly on bench.batches[:n_dev]."""
    rng = np.random.default_rng(12)

    def make_bench(tail_mode: str) -> BanditBenchmark:
        batches = []
        for i in range(10):
            x = rng.normal(size=(20, 3))
            exp = np.tile(np.array([1.0, 0.0]), (20, 1))
            real = exp.copy()
            if i >= 2:
                if tail_mode == "nan":
                    x = np.full((20, 3), np.nan)
                    real = np.full((20, 2), np.nan)
                elif tail_mode == "flipped":
                    real = np.tile(
                        np.array([-1000.0, 1000.0] if i % 2 == 0 else [1000.0, -1000.0]),
                        (20, 1),
                    )
            batches.append(
                BanditBatch(
                    X=x,
                    expected_rewards=exp,
                    realized_rewards=real,
                    optimal_actions=np.zeros(20, dtype=np.int64),
                    optimal_rewards=np.ones(20, dtype=np.float64),
                )
            )
        return BanditBenchmark(name="elec2", num_arms=2, batches=batches, changepoint_steps=[])

    monkeypatch.setattr(
        eval_runner,
        "make_bandit_benchmark",
        lambda stream_key, seed=0, max_rows=25000: make_bench("clean"),
    )
    res_clean = tune_bandit_baselines_dev("elec2", max_rows=200)

    monkeypatch.setattr(
        eval_runner,
        "make_bandit_benchmark",
        lambda stream_key, seed=0, max_rows=25000: make_bench("nan"),
    )
    res_nan = tune_bandit_baselines_dev("elec2", max_rows=200)

    monkeypatch.setattr(
        eval_runner,
        "make_bandit_benchmark",
        lambda stream_key, seed=0, max_rows=25000: make_bench("flipped"),
    )
    res_flip = tune_bandit_baselines_dev("elec2", max_rows=200)

    assert res_clean[1] == 2
    assert res_clean == res_nan
    assert res_clean == res_flip


def test_mutant_22_tune_zozo_baselines_prefix_zero_leakage() -> None:
    """Mutant #22: tune_zozo_baselines_prefix must tune strictly on bench.batches[:n_dev]."""
    def make_logged(tail_mode: str) -> LoggedBanditOPEBenchmark:
        rng = np.random.default_rng(13)
        batches = []
        for i in range(10):
            x = rng.normal(size=(20, 4))
            acts = np.zeros(20, dtype=np.int64)
            rews = np.ones(20, dtype=np.float64)
            props = np.full(20, 0.5, dtype=np.float64)
            mask = np.ones((20, 2), dtype=bool)
            if i >= 2:
                if tail_mode == "nan":
                    x = np.full((20, 4), np.nan)
                    rews = np.full(20, np.nan)
                    props = np.full(20, -1.0)
                elif tail_mode == "flipped":
                    acts = np.full(20, i % 2, dtype=np.int64)
                    rews = np.full(20, 1000.0 if i % 2 == 1 else -1000.0)
            batches.append(
                LoggedBanditBatch(
                    X=x, actions=acts, rewards=rews, propensities=props, valid_mask=mask
                )
            )
        return LoggedBanditOPEBenchmark(
            name="zozo_test",
            num_arms=2,
            feature_names=("f0", "f1", "f2", "f3"),
            arm_names=("a0", "a1"),
            batches=batches,
            n_dev_prefix_batches=2,
        )

    res_clean = tune_zozo_baselines_prefix(make_logged("clean"), seed=0)
    res_nan = tune_zozo_baselines_prefix(make_logged("nan"), seed=0)
    res_flip = tune_zozo_baselines_prefix(make_logged("flipped"), seed=0)
    assert res_clean[1] == 2
    assert res_clean == res_nan
    assert res_clean == res_flip


def test_mutant_23_zozo_onehot_vocab_isolates_dev_prefix(tmp_path: Path) -> None:
    """Mutant #23: load_zozo_open_bandit_dataset must build one-hot vocab strictly from rows[:dev_rows]."""
    def write_pq(pq_path: Path, tail_vals: list[str]) -> None:
        con = duckdb.connect()
        rows = []
        for i in range(40):
            uf0 = "p0" if i < 20 else tail_vals[i - 20]
            rows.append(
                (
                    f"2020-01-01 00:00:{i:02d}",
                    i % 4,
                    0,
                    float(i % 2),
                    0.25,
                    uf0,
                    "u1",
                    "u2",
                    "u3",
                    0.1,
                    0.2,
                    0.3,
                    0.4,
                )
            )
        con.execute(
            "CREATE TABLE t (ts TIMESTAMP, item_id INTEGER, position INTEGER, click DOUBLE, "
            "propensity_score DOUBLE, uf0 VARCHAR, uf1 VARCHAR, uf2 VARCHAR, uf3 VARCHAR, "
            "aff0 DOUBLE, aff1 DOUBLE, aff2 DOUBLE, aff3 DOUBLE)"
        )
        con.executemany("INSERT INTO t VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        con.execute(f"COPY t TO '{pq_path}' (FORMAT PARQUET)")
        con.close()

    dir_clean = tmp_path / "clean"
    dir_oov = tmp_path / "oov"
    dir_clean.mkdir()
    dir_oov.mkdir()

    write_pq(dir_clean / "zozo_obd_v1.parquet", ["p0"] * 20)
    write_pq(dir_oov / "zozo_obd_v1.parquet", [f"tail_only_{k}" for k in range(20)])

    b_clean = load_zozo_open_bandit_dataset(
        max_rows=40, batch_size=10, cache_dir=dir_clean, feature_mode="onehot"
    )
    b_oov = load_zozo_open_bandit_dataset(
        max_rows=40, batch_size=10, cache_dir=dir_oov, feature_mode="onehot"
    )
    assert b_clean.feature_names == b_oov.feature_names
    assert any("__OOV__" in name for name in b_oov.feature_names)
    assert not any("tail_only_" in name for name in b_oov.feature_names)


def test_mutant_24_vw_squarecb_maximizes_positive_reward() -> None:
    """Mutant #24: VWSquareCBBaseline must pass -reward as VW cost (maximizing reward)."""
    vw = VWSquareCBBaseline(
        num_arms=2, feature_dim=2, seed=0, gamma_scale=10.0, learning_rate=0.5
    )
    rng = np.random.default_rng(0)
    arm1_rates: list[float] = []
    for step in range(40):
        x = rng.normal(size=(20, 2))
        acts, props = vw.select_actions(x)
        rews = np.where(acts == 1, 1.0, 0.0).astype(np.float64)
        vw.update(x, acts, rews, props)
        if step >= 20:
            arm1_rates.append(float(np.mean(acts == 1)))
    assert float(np.mean(arm1_rates)) > 0.85
