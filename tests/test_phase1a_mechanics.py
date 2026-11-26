"""Unit tests for Phase 1A mathematical mechanics:
- Stateless Laplace-Fisher MAP prior + feature-dimension recompilation
- Model-agnostic Bidirectional Transfer Conflict (triggers on inversion, silent on 15% noise)
- Truncated O(R_max) BOCPD bounded state & abrupt shift detection
- 0%-traffic shadow incubation, pointer hysteresis, and dormancy culling
- Murphy Brier decomposition identity and paired LOO specialist attribution.
"""

from __future__ import annotations

import numpy as np

from theseus.core.math_utils import fit_glm_map, murphy_brier_decomposition, softmax
from theseus.core.memory import RegimeBank
from theseus.core.types import HybridCandidate, TaskSpec, TheseusConfig
from theseus.critic.decomposed_critic import DecomposedCritic
from theseus.drift.monitor import BidirectionalTransferConflict, BOCPDMonitor


def test_laplace_fisher_prior_alters_small_slice_and_recompiles_new_dims() -> None:
    rng = np.random.default_rng(101)
    ts = TaskSpec(task_type="binary", num_outputs=2)

    # Era 0: strong invariant signal on col 0, weak on col 1..5
    X0 = rng.normal(size=(300, 6))
    y0 = (2.5 * X0[:, 0] + 0.2 * X0[:, 1] > 0).astype(np.int64)

    # Era 1 small slice (n=25): keeps col 0 invariant, adds signal on col 2
    X1 = rng.normal(size=(25, 6))
    y1 = (2.0 * X1[:, 0] + 1.5 * X1[:, 2] > 0).astype(np.int64)

    bank_fisher = RegimeBank(ts, use_fisher_prior=True, fisher_prior_strength=10.0, incubation_batches=0)
    bank_nofisher = RegimeBank(ts, use_fisher_prior=False, incubation_batches=0)

    bank_fisher.spawn_regime(X0, X0, y0, step=1, immediate_mature=True)
    bank_nofisher.spawn_regime(X0, X0, y0, step=1, immediate_mature=True)

    child_f = bank_fisher.spawn_regime(X1, X1, y1, step=2, immediate_mature=True)
    child_nf = bank_nofisher.spawn_regime(X1, X1, y1, step=2, immediate_mature=True)

    # Laplace-Fisher MAP prior must produce a strictly distinct solution (unlike SGD warm-start on convex loss!)
    assert not np.allclose(child_f.model.weights, child_nf.model.weights, atol=1e-2)

    # Feature dimension change (6 -> 12) must cleanly recompile all stored bank specialists
    def expanded_feat_fn(X: np.ndarray) -> np.ndarray:
        return np.hstack([X, X**2])

    bank_fisher.recompile_all(expanded_feat_fn)
    for entry in bank_fisher.entries.values():
        assert entry.model.weights.shape == (12, 2)
        s, v = entry.model.predict(expanded_feat_fn(X1))
        assert s.shape == (25, 2) and np.all(np.isfinite(s)) and np.all(v > 0)


def test_bidirectional_transfer_conflict_fires_on_inversion_and_silent_on_stationary_noise() -> None:
    ts = TaskSpec(task_type="binary", num_outputs=2)
    detector = BidirectionalTransferConflict(tau=0.08, z_threshold=1.645)

    # 1. Stationary 15% label-flip noise across 20 random trials: should almost never falsely fire
    false_alarms = 0
    for seed in range(20):
        rng = np.random.default_rng(1000 + seed)
        w = np.array([1.8, -1.2, 0.8, -0.5, 0.0, 0.0])
        X_old = rng.normal(size=(200, 6))
        p_old = 0.85 * (1.0 / (1.0 + np.exp(-(X_old @ w)))) + 0.075
        y_old = (rng.uniform(size=200) < p_old).astype(np.int64)

        X_new = rng.normal(size=(60, 6))
        p_new = 0.85 * (1.0 / (1.0 + np.exp(-(X_new @ w)))) + 0.075
        y_new = (rng.uniform(size=60) < p_new).astype(np.int64)

        m_old = fit_glm_map(X_old, y_old, ts, l2=0.8)
        m_new = fit_glm_map(X_new, y_new, ts, l2=0.8)
        res = detector.evaluate(X_old, y_old, X_new, y_new, m_old, m_new, ts)
        if res.triggered:
            false_alarms += 1
    assert false_alarms <= 1, f"Too many false alarms under stationary 15% noise: {false_alarms}/20"

    # 2. Abrupt rule inversion: MUST trigger cleanly
    rng = np.random.default_rng(55)
    w = np.array([2.0, -1.5, 1.0, 0.0, 0.0, 0.0])
    X_old = rng.normal(size=(200, 6))
    y_old = (X_old @ w > 0).astype(np.int64)
    X_inv = rng.normal(size=(60, 6))
    y_inv = (-(X_inv @ w) > 0).astype(np.int64)
    m_old = fit_glm_map(X_old, y_old, ts, l2=0.5)
    m_inv = fit_glm_map(X_inv, y_inv, ts, l2=0.5)
    res_inv = detector.evaluate(X_old, y_old, X_inv, y_inv, m_old, m_inv, ts)
    assert res_inv.triggered
    assert res_inv.old_degradation > 0.5
    assert res_inv.new_improvement > 0.5


def test_truncated_bocpd_constant_memory_no_variance_collapse_and_shift_detection() -> None:
    rng = np.random.default_rng(77)
    bocpd = BOCPDMonitor(hazard=1.0 / 50.0, max_run_length=60)

    # 2,000 stationary draws from N(10, 2^2): verify std_est does NOT collapse as 1/sqrt(t)!
    calm_probs = []
    for _ in range(2000):
        st = bocpd.update(float(rng.normal(10.0, 2.0)))
        assert bocpd.active_length <= 61
        assert np.isclose(np.sum(bocpd.run_length_posterior), 1.0, atol=1e-9)
        calm_probs.append(st.changepoint_prob)

    assert 1.4 <= bocpd.estimated_std <= 2.6, f"Variance collapsed or exploded: {bocpd.estimated_std}"
    assert np.mean(calm_probs[-200:]) < 0.15

    # Abrupt 3.5-sigma mean shift (10 -> 17) must spike changepoint probability
    shift_probs = []
    for _ in range(5):
        st = bocpd.update(float(rng.normal(17.0, 2.0)))
        shift_probs.append(st.changepoint_prob)
    assert max(shift_probs) > 0.35
    assert max(shift_probs) > 3.0 * float(np.mean(calm_probs[-200:]))


def test_shadow_incubation_hysteresis_blocking_and_dormancy_culling() -> None:
    rng = np.random.default_rng(91)
    ts = TaskSpec(task_type="binary", num_outputs=2)
    bank = RegimeBank(
        ts,
        incubation_batches=2,
        hysteresis_eps=0.15,
        dormancy_batches=5,
        use_hysteresis=True,
    )

    X0 = rng.normal(size=(150, 4))
    y0 = (2.0 * X0[:, 0] > 0).astype(np.int64)
    e0 = bank.spawn_regime(X0, X0, y0, step=1, immediate_mature=True)
    assert e0.is_mature and bank.active_regime_id == e0.regime_id

    # 1. Spawn a GARBAGE specialist that fails incubation -> MUST be rejected/culled!
    X_bad = rng.normal(size=(40, 4))
    y_bad = (2.0 * X_bad[:, 0] < 0).astype(np.int64)  # opposite to e0
    e_bad = bank.spawn_regime(X_bad, X_bad, y_bad, step=2, immediate_mature=False)
    bank.step_incubation(X0[:20], X0[:20], y0[:20], step=3, X_feat_fn=lambda x: x)
    prom_bad = bank.step_incubation(X0[20:40], X0[20:40], y0[20:40], step=4, X_feat_fn=lambda x: x)
    assert prom_bad == [] and e_bad.regime_id not in bank.entries

    # 2. Spawn genuine inverted regime 1 -> starts incubating (0% live traffic!)
    X1 = rng.normal(size=(60, 4))
    y1 = (-2.0 * X1[:, 0] > 0).astype(np.int64)
    e1 = bank.spawn_regime(X1, X1, y1, step=5, immediate_mature=False)
    assert not e1.is_mature
    active = bank.get_active_entry()
    assert active is not None and active.regime_id == e0.regime_id

    prom1 = bank.step_incubation(X1[:30], X1[:30], y1[:30], step=6, X_feat_fn=lambda x: x)
    assert prom1 == [] and not e1.is_mature
    prom2 = bank.step_incubation(X1[30:], X1[30:], y1[30:], step=7, X_feat_fn=lambda x: x)
    assert prom2 == [e1.regime_id] and e1.is_mature
    assert bank.active_regime_id == e1.regime_id

    # 3. Pointer hysteresis MUST BLOCK a tiny sub-barrier advantage (< hysteresis_eps=0.15)
    e0.ema_eval_loss = 0.45
    e1.ema_eval_loss = 0.47
    # Create nearly-neutral batch so e0 beats e1 by < 0.05 (below barrier 0.15)
    X_mid = np.zeros((20, 4), dtype=np.float64)
    y_mid = np.array([0, 1] * 10, dtype=np.int64)
    chosen_blocked, _ = bank.select_active_regime(X_mid, y_mid, step=8)
    assert chosen_blocked == e1.regime_id  # hysteresis held!

    # 4. Dormancy culling after > 5 steps of inactivity removes e0 while preserving e1
    culled = bank.cull_dormant(step=16)
    assert e0.regime_id in culled
    assert e1.regime_id in bank.entries


def test_murphy_brier_identity_and_loo_attribution() -> None:
    rng = np.random.default_rng(42)
    probs = softmax(rng.normal(size=(300, 6)))
    y = rng.integers(0, 6, size=300)
    bs, rel, res, unc = murphy_brier_decomposition(probs, y, n_bins=10)
    assert bs >= 0.0 and rel >= 0.0 and res >= 0.0 and unc >= 0.0
    # Discrete binning introduces small O(1/n_bins^2) residual; identity holds tightly
    assert abs(bs - (rel - res + unc)) < 0.03

    # Paired LOO attribution: removing the accurate specialist must yield positive Delta L
    ts = TaskSpec(task_type="binary", num_outputs=2)
    critic = DecomposedCritic(ts, TheseusConfig())
    y_bin = np.array([1, 1, 0, 0] * 10, dtype=np.int64)
    good_scores = np.where(y_bin[:, None] == 1, np.array([[-2.0, 2.0]]), np.array([[2.0, -2.0]]))
    bad_scores = np.zeros_like(good_scores)
    c_good = HybridCandidate("regime_only", good_scores, softmax(good_scores), np.ones_like(good_scores), ("regime",))
    c_bad = HybridCandidate("anchor_only", bad_scores, softmax(bad_scores), np.ones_like(bad_scores), ("anchor",))
    weights = {"regime_only": 0.8, "anchor_only": 0.2}
    assert c_good.probs is not None and c_bad.probs is not None
    ens_probs = 0.8 * c_good.probs + 0.2 * c_bad.probs
    ens_loss = float(np.mean(-np.log(ens_probs[np.arange(len(y_bin)), y_bin])))
    loo = critic.compute_loo_attributions(y_bin, [c_good, c_bad], weights, ens_loss)
    assert loo["regime"] > 0.2
    assert loo["anchor"] < 0.0
