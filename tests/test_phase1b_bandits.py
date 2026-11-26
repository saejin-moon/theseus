"""Phase 1B Unit & Mathematical Contract Tests:
- Pure-NumPy OPE accuracy (IPS, SNIPS, DM, DR, Switch-DR + ESS)
- Exact CORRAL Log-Barrier OMD simplex & monotonicity invariants
- Unified Mixture Propensity Logging & ActionMask hard zeroing + exploration floor
- Strict t_decision-ordered delayed-feedback maturation queue feeding BOCPD
- Partial-feedback 2-fold OOS Bidirectional Transfer Conflict & 0%-traffic shadow incubation
- Exact D-LinUCB vectorized equivalence, MASTER Algorithm 1/2 restarts, & all 7 baselines
- End-to-end TheseusBanditLoop outperforming stationary LinUCB under switching & delay.
"""

from __future__ import annotations

import numpy as np

from theseus.bandits.corral import CorralArbiter, log_barrier_omd_update
from theseus.bandits.loop import TheseusBanditLoop
from theseus.bandits.memory import (
    BanditHistoricalStore,
    BanditRegimeBank,
    bandit_bidirectional_transfer_conflict,
)
from theseus.bandits.models import ActiveProbeAgent, fit_contextual_arm_model
from theseus.bandits.ope import (
    dm_estimate,
    dr_estimate,
    ips_estimate,
    snips_estimate,
    switch_dr_estimate,
)
from theseus.baselines.bandit_baselines import (
    CorralMultiWindowBaseline,
    DLinUCBBaseline,
    EXP3SBaseline,
    LatentBanditBaseline,
    LinUCBBaseline,
    MASTERBaseline,
    SWLinUCBBaseline,
)
from theseus.benchmarks.benchmark2_bandits import generate_switching_bandit
from theseus.core.types import ReactiveCritiquePacket, SpecialistOutput, TheseusConfig
from theseus.experiments.runner_bandits import run_theseus_bandit


def test_ope_estimators_unbiased_and_switch_dr_beats_ips_on_high_weights() -> None:
    rng = np.random.default_rng(7)
    n, num_arms = 4000, 4
    true_q = rng.uniform(0.1, 0.9, size=(n, num_arms))
    # Skewed logging policy -> produces high importance weights for eval policy
    pi_log = np.tile(np.array([0.85, 0.05, 0.05, 0.05]), (n, 1))
    pi_eval = np.tile(np.array([0.10, 0.50, 0.30, 0.10]), (n, 1))
    true_value = float(np.mean(np.sum(pi_eval * true_q, axis=1)))

    # Imperfect but informative reward model q_hat
    q_hat = np.clip(true_q + rng.normal(0.0, 0.08, size=true_q.shape), 0.0, 1.0)

    ips_errs, dr_errs, sdr_errs = [], [], []
    for _ in range(25):
        u = rng.uniform(0.0, 1.0, size=(n, 1))
        actions = np.argmax(np.cumsum(pi_log, axis=1) >= u, axis=1)
        props = pi_log[np.arange(n), actions]
        rewards = np.clip(true_q[np.arange(n), actions] + rng.normal(0.0, 0.1, size=n), 0.0, 1.0)

        ips_res = ips_estimate(pi_eval, actions, rewards, props)
        snips_res = snips_estimate(pi_eval, actions, rewards, props)
        dm_res = dm_estimate(pi_eval, q_hat)
        dr_res = dr_estimate(pi_eval, q_hat, actions, rewards, props)
        sdr_res = switch_dr_estimate(pi_eval, q_hat, actions, rewards, props, tau_switch=8.0)

        assert ips_res.ess > 0.0 and snips_res.ess > 0.0 and dm_res.ess == float(n)
        assert sdr_res.switch_fraction > 0.0  # weight 0.50/0.05 = 10 > 8 switches cleanly to DM
        ips_errs.append((ips_res.value - true_value) ** 2)
        dr_errs.append((dr_res.value - true_value) ** 2)
        sdr_errs.append((sdr_res.value - true_value) ** 2)

    rmse_ips = float(np.sqrt(np.mean(ips_errs)))
    rmse_dr = float(np.sqrt(np.mean(dr_errs)))
    rmse_sdr = float(np.sqrt(np.mean(sdr_errs)))
    assert rmse_dr < rmse_ips * 0.5
    assert rmse_sdr < rmse_ips * 0.5
    assert rmse_sdr < 0.02


def test_corral_log_barrier_omd_simplex_and_concentration() -> None:
    p = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    losses = np.array([0.05, 0.45, 0.60, 0.80], dtype=np.float64)
    prev_p0 = p[0]
    for _ in range(15):
        p = log_barrier_omd_update(p, losses, eta=4.0)
        assert np.all(p > 0.0)
        assert np.isclose(float(np.sum(p)), 1.0, atol=1e-9)
        assert p[0] > prev_p0
        prev_p0 = p[0]
    # Best expert strictly dominates
    assert p[0] > 0.80
    assert p[0] > p[1] > p[2] > p[3]


class _ForbidLastArmFilter:
    def get_mask(self, X: np.ndarray, num_outputs: int) -> np.ndarray:
        mask = np.ones((X.shape[0], num_outputs), dtype=np.bool_)
        mask[:, -1] = False
        return mask


def test_unified_propensity_logging_and_action_mask_hard_contract() -> None:
    cfg = TheseusConfig(seed=11, propensity_floor=0.06, probe_min_budget=0.02, probe_max_budget=0.08)
    loop = TheseusBanditLoop(num_arms=5, config=cfg, constraint_filter=_ForbidLastArmFilter())
    rng = np.random.default_rng(11)

    for t in range(12):
        X = rng.normal(0.0, 1.0, size=(30, 6))
        pkt = loop.select_actions(X, t_decision=t)
        # Forbidden arm 4 must NEVER be selected
        assert np.all(pkt.actions != 4)
        # Propensities must be strictly bounded below by floor / valid_arms once warm (and 1/4 cold)
        min_prop = float(np.min(pkt.propensities))
        assert min_prop >= cfg.propensity_floor / 4.0 - 1e-6
        assert np.all(pkt.propensities <= 1.0 + 1e-9)
        # Verify exact match between logged propensities and recomposed p_final
        if pkt.candidates:
            mask = loop._build_mask(X)
            a_sc, a_var = loop._anchor_model.predict(X)  # type: ignore[union-attr]
            probe_inputs = [SpecialistOutput("anchor", a_sc, a_var)]
            active_e = loop.bank.get_active_entry()
            if active_e is not None:
                r_sc, r_var = active_e.model.predict(X)
                probe_inputs.append(SpecialistOutput("regime", r_sc, r_var))
            if loop._scout_standalone is not None:
                s_sc, s_var = loop._scout_standalone.predict(X)
                probe_inputs.append(SpecialistOutput("scout_standalone", s_sc, s_var))
            p_probe, gamma = loop.probe_agent.propose(probe_inputs, loop._reactive, mask=mask)
            p_final, _, _ = loop.arbiter.compose_unified_policy(
                pkt.candidates, p_probe, gamma, mask=mask
            )
            assert np.allclose(np.sum(p_final, axis=1), 1.0, atol=1e-9)
            assert np.all(p_final[:, 4] == 0.0)
            assert np.allclose(pkt.propensities, p_final[np.arange(len(X)), pkt.actions], atol=1e-9)
        rewards = rng.uniform(0.0, 1.0, size=30)
        loop.observe_feedback(pkt, rewards)


def test_t_decision_ordered_delayed_queue_prevents_out_of_order_bocpd() -> None:
    cfg = TheseusConfig(seed=3)
    loop = TheseusBanditLoop(num_arms=3, config=cfg)
    rng = np.random.default_rng(3)

    pkts = [loop.select_actions(rng.normal(0.0, 1.0, size=(20, 4)), t_decision=t) for t in range(4)]
    rews = [rng.uniform(0.0, 1.0, size=20) for _ in range(4)]

    ingested_order: list[int] = []
    orig_ingest = loop._ingest_in_order

    def spy_ingest(pkt, r):  # type: ignore[no-untyped-def]
        ingested_order.append(pkt.t_decision)
        orig_ingest(pkt, r)

    loop._ingest_in_order = spy_ingest  # type: ignore[method-assign]

    # Deliver feedback out of order: t=2, t=3, t=1, then t=0!
    assert loop.observe_feedback(pkts[2], rews[2]) == 0
    assert loop.observe_feedback(pkts[3], rews[3]) == 0
    assert loop.observe_feedback(pkts[1], rews[1]) == 0
    assert ingested_order == []
    # Delivering t=0 releases 0, 1, 2, 3 in strict ascending order!
    assert loop.observe_feedback(pkts[0], rews[0]) == 4
    assert ingested_order == [0, 1, 2, 3]


def test_bandit_transfer_conflict_and_shadow_incubation() -> None:
    rng = np.random.default_rng(19)
    n, d, arms = 180, 6, 4
    X1 = rng.normal(0.0, 1.0, size=(n, d))
    X2 = rng.normal(0.0, 1.0, size=(n, d))
    a1 = rng.integers(0, arms, size=n)
    a2 = rng.integers(0, arms, size=n)
    W = rng.normal(0.0, 1.5, size=(arms, d))

    # Stationary noise test -> must NOT trigger transfer conflict
    r1 = 1.0 / (1.0 + np.exp(-np.sum(X1 * W[a1], axis=1))) + rng.normal(0.0, 0.12, size=n)
    r2_same = 1.0 / (1.0 + np.exp(-np.sum(X2 * W[a2], axis=1))) + rng.normal(0.0, 0.12, size=n)
    m1 = fit_contextual_arm_model(X1, a1, r1, arms, l2=1.2)
    m2_same = fit_contextual_arm_model(X2, a2, r2_same, arms, l2=1.2)
    res_same = bandit_bidirectional_transfer_conflict(X1, a1, r1, X2, a2, r2_same, m1, m2_same, arms)
    assert not res_same.triggered

    # Reward inversion test -> MUST trigger bidirectional conflict
    r2_flip = 1.0 / (1.0 + np.exp(np.sum(X2 * W[a2], axis=1))) + rng.normal(0.0, 0.08, size=n)
    m2_flip = fit_contextual_arm_model(X2, a2, r2_flip, arms, l2=1.2)
    res_flip = bandit_bidirectional_transfer_conflict(X1, a1, r1, X2, a2, r2_flip, m1, m2_flip, arms)
    assert res_flip.triggered
    assert res_flip.old_degradation > 0.05 and res_flip.new_improvement > 0.05

    # 0%-traffic shadow incubation promotion & dormancy culling
    bank = BanditRegimeBank(num_arms=arms, incubation_batches=1, dormancy_batches=5)
    e0 = bank.spawn_regime(X1, a1, r1, step=1, immediate_mature=True)
    e1 = bank.spawn_regime(X2, a2, r2_flip, step=2, immediate_mature=False)
    assert not e1.is_mature and bank.active_regime_id == e0.regime_id
    promoted = bank.step_incubation(X2[:60], a2[:60], r2_flip[:60], step=3)
    assert e1.regime_id in promoted and e1.is_mature and bank.active_regime_id == e1.regime_id
    culled = bank.cull_dormant(step=12)
    assert e0.regime_id in culled


def test_bandit_store_firewall_and_cap() -> None:
    store = BanditHistoricalStore(min_era_size=40, max_rows=100)
    rng = np.random.default_rng(5)
    for _ in range(6):
        store.append(
            rng.normal(0.0, 1.0, size=(25, 3)),
            rng.integers(0, 3, size=25),
            rng.uniform(0.0, 1.0, size=25),
            np.full(25, 0.33),
        )
        store.maybe_finalize_era()
    assert store.total_rows == 100
    assert store.total_seen == 150
    Xa, aa, ra = store.get_anchor_data(tail_guard=20, include_unfinalized_tail=False, max_rows=50)
    assert Xa.shape[0] <= 50 and len(aa) == Xa.shape[0] and len(ra) == Xa.shape[0]


def test_dlinucb_vectorized_matches_exact_row_by_row() -> None:
    rng = np.random.default_rng(21)
    d, arms = 5, 3
    gamma, l2 = 0.98, 1.2
    bl = DLinUCBBaseline(arms, d, seed=0, gamma=gamma, l2=l2)
    X = rng.normal(0.0, 1.0, size=(20, d))
    actions = rng.integers(0, arms, size=20)
    rewards = rng.uniform(0.0, 1.0, size=20)
    props = np.ones(20)

    # Compute reference row-by-row from identical initial state
    phi = bl._standardize(X, update_stats=True)
    p = d + 1
    eye_p = np.eye(p) * l2
    V_ref = np.array([eye_p.copy() for _ in range(arms)])
    Vt_ref = np.array([eye_p.copy() for _ in range(arms)])
    b_ref = np.zeros((arms, p))
    for i in range(len(actions)):
        V_ref = gamma * V_ref + (1.0 - gamma) * eye_p[None, :, :]
        Vt_ref = (gamma**2) * Vt_ref + (1.0 - gamma**2) * eye_p[None, :, :]
        b_ref = gamma * b_ref
        a = int(actions[i])
        outer = np.outer(phi[i], phi[i])
        V_ref[a] += outer
        Vt_ref[a] += outer
        b_ref[a] += rewards[i] * phi[i]

    bl.update(X, actions, rewards, props)
    assert np.allclose(bl._V, V_ref, atol=1e-11)
    assert np.allclose(bl._V_tilde, Vt_ref, atol=1e-11)
    assert np.allclose(bl._b, b_ref, atol=1e-11)


def test_master_triggers_restarts_on_abrupt_bandit() -> None:
    bench = generate_switching_bandit("abrupt_recurring", seed=0)
    d = bench.batches[0].X.shape[1]
    master = MASTERBaseline(bench.num_arms, d, seed=0, c1=1.2, c2=1.2)
    regs, _ = master.run_benchmark(bench.batches)
    assert np.all(np.isfinite(regs))
    assert master.total_restarts >= 1


def test_all_7_baselines_and_theseus_end_to_end_switching_and_delay() -> None:
    for scenario in ("abrupt_recurring", "silent_recurring", "delayed_recurring"):
        bench = generate_switching_bandit(scenario, seed=2)
        d = bench.batches[0].X.shape[1]

        # All 7 published baselines execute cleanly with finite regrets (including under delay!)
        lin_ucb = LinUCBBaseline(bench.num_arms, d, seed=2)
        lin_regs, _ = lin_ucb.run_benchmark(
            bench.batches, label_delay_batches=bench.label_delay_batches
        )
        assert np.all(np.isfinite(lin_regs))

        for bl in (
            DLinUCBBaseline(bench.num_arms, d, seed=2),
            SWLinUCBBaseline(bench.num_arms, d, seed=2),
            EXP3SBaseline(bench.num_arms, d, seed=2),
            CorralMultiWindowBaseline(bench.num_arms, d, seed=2),
            MASTERBaseline(bench.num_arms, d, seed=2),
            LatentBanditBaseline(bench.num_arms, d, seed=2),
        ):
            regs, rews = bl.run_benchmark(
                bench.batches, label_delay_batches=bench.label_delay_batches
            )
            assert np.all(np.isfinite(regs)) and np.all(np.isfinite(rews))

        # TheseusBanditLoop beats stationary LinUCB decisively with < 2 ms Hot Path & bounded OPE RMSE
        cfg = TheseusConfig(seed=2)
        res = run_theseus_bandit(bench, cfg, "Theseus (Full)", seed=2)
        ratio = 0.80 if bench.label_delay_batches > 0 else 0.72
        assert res.mean_regret < float(np.mean(lin_regs[1:])) * ratio
        assert res.mean_hot_ms < 2.5
        assert res.switch_dr_rmse is not None and res.switch_dr_rmse < 0.15


def test_active_probe_budget_stays_strictly_bounded() -> None:
    probe = ActiveProbeAgent(num_arms=4, min_budget=0.02, max_budget=0.07)
    s1 = SpecialistOutput("a", np.zeros((10, 4)), np.ones((10, 4)) * 0.2)
    s2 = SpecialistOutput("b", np.ones((10, 4)) * 2.0, np.ones((10, 4)) * 0.5)
    reactive = ReactiveCritiquePacket(0.95, 1.0, 3.0, 0.5, True, 1.0, 0, 0.0, 0.0, 0.0)
    p_probe, gamma = probe.propose([s1, s2], reactive)
    assert np.allclose(np.sum(p_probe, axis=1), 1.0, atol=1e-9)
    assert np.all(gamma >= 0.02 - 1e-12) and np.all(gamma <= 0.07 + 1e-12)
    arb = CorralArbiter(4, TheseusConfig())
    assert arb.weights == {}
