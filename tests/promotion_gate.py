"""Verification & property tests for promoted Path A (supervised) & Path B (engine) improvements."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from theseus.core.types import ActionMask, DataBatch, HybridCandidate, TaskSpec, TheseusConfig
from theseus.engine.adaptive import TheseusEngine
from theseus.engine.backbone import PluggableSlowBackbone
from theseus.engine.config import AdaptiveConfig
from theseus.loops.supervised import MetaArbiter, TheseusLoop


def test_adaptive_config_promoted_presets_and_validation() -> None:
    """Promoted Path B presets configure IGW, forgetting, and residual trees with validation."""
    bm = AdaptiveConfig.for_bounded_margin(4)
    assert bm.exploration_mode == "igw"
    assert bm.anneal_ucb is True
    assert bm.igw_gamma_mult == 4.0

    rs = AdaptiveConfig.for_research(5)
    assert rs.exploration_mode == "igw"
    assert rs.igw_gamma_mult == 2.5
    assert rs.backbone_gamma < 1.0
    assert rs.backbone_cp_forget is True

    ctr = AdaptiveConfig.for_sparse_ctr(3)
    assert ctr.exploration_mode == "deterministic"
    assert ctr.tree_residual_only is True

    with pytest.raises(ValueError, match="igw_gamma_mult"):
        AdaptiveConfig(num_arms=3, igw_gamma_mult=0.0)
    with pytest.raises(ValueError, match="backbone_gamma"):
        AdaptiveConfig(num_arms=3, backbone_gamma=1.05)


def test_igw_exploration_simplex_mask_and_s_k_equivariance() -> None:
    """IGW mode produces valid masked propensities and respects canonical S_K symmetry."""
    rng = np.random.default_rng(11)
    cfg = AdaptiveConfig(num_arms=3, exploration_mode="igw", igw_gamma_mult=3.0, seed=7)
    eng = TheseusEngine(cfg)
    X0 = rng.normal(size=(30, 4))
    pkt0 = eng.select_actions(X0, t_decision=0)
    eng.observe_feedback(pkt0, rng.normal(loc=0.5, scale=0.3, size=30))

    X_eval = rng.normal(size=(12, 4))
    mask = np.ones((12, 3), dtype=bool)
    mask[:, 1] = False
    pkt = eng.select_actions(X_eval, t_decision=1, valid_mask=mask)
    assert np.all(pkt.actions != 1)
    assert np.all(pkt.propensities > 0.0)
    assert np.all(pkt.propensities <= 1.0 + 1e-12)

    # S_K equivariance through public select_candidate_actions with permuted slate candidates
    eng_a = TheseusEngine(AdaptiveConfig(num_arms=3, exploration_mode="igw", seed=42))
    eng_b = TheseusEngine(AdaptiveConfig(num_arms=3, exploration_mode="igw", seed=42))
    Z_cand = rng.normal(size=(6, 3, 4))
    perm = np.array([2, 0, 1], dtype=np.int64)
    pkt_a = eng_a.select_candidate_actions(None, Z_cand, t_decision=0)
    pkt_b = eng_b.select_candidate_actions(None, Z_cand[:, perm, :], t_decision=0)
    assert np.array_equal(pkt_a.actions, perm[pkt_b.actions])
    assert np.allclose(pkt_a.propensities, pkt_b.propensities)


def test_anneal_ucb_and_forgetting_ridge_dynamics() -> None:
    """anneal_ucb decays beta_used with confirmed rows; update_ridge gamma forgets old batches."""
    rng = np.random.default_rng(3)
    eng = TheseusEngine(
        AdaptiveConfig(
            num_arms=2,
            exploration_mode="deterministic",
            ucb_beta=0.4,
            anneal_ucb=True,
            backbone_gamma=0.98,
            backbone_cp_forget=True,
        )
    )
    pkt_early = eng.select_actions(rng.normal(size=(50, 3)), t_decision=0)
    eng.observe_feedback(pkt_early, np.zeros(50, dtype=np.float64))
    for t in range(1, 20):
        pkt_t = eng.select_actions(rng.normal(size=(200, 3)), t_decision=t)
        eng.observe_feedback(pkt_t, np.zeros(200, dtype=np.float64))
    pkt_late = eng.select_actions(rng.normal(size=(10, 3)), t_decision=21)
    assert pkt_late.beta_used < pkt_early.beta_used

    # Exponential forgetting pulls theta toward recent target even with identical features
    cfg = AdaptiveConfig(num_arms=2, backbone_l2=0.1)
    bb_static = PluggableSlowBackbone(feature_dim=2, num_arms=2, config=cfg)
    bb_forget = PluggableSlowBackbone(feature_dim=2, num_arms=2, config=cfg)
    X = np.ones((40, 2), dtype=np.float64)
    a = np.zeros(40, dtype=np.int64)
    for bb in (bb_static, bb_forget):
        bb.update_ridge(X, a, np.full(40, 5.0), gamma=1.0)
    bb_static.update_ridge(X, a, np.full(40, -5.0), gamma=1.0)
    bb_forget.update_ridge(X, a, np.full(40, -5.0), gamma=0.90)
    assert bb_forget.theta[0, 1] < bb_static.theta[0, 1]


def test_sparse_ctr_guard_and_tree_res_state_roundtrip() -> None:
    """Rare-event CTR streams stay stable and tree residuals survive to_state_dict/from_state_dict."""
    rng = np.random.default_rng(5)
    # Ultra-rare CTR (< 1% positives): engine must remain bounded and well-conditioned without nan/blowup
    ctr_cfg = AdaptiveConfig.for_sparse_ctr(3, seed=5)
    eng_ctr = TheseusEngine(ctr_cfg)
    for t in range(10):
        Xb = rng.normal(size=(120, 4))
        pkt = eng_ctr.select_actions(Xb, t_decision=t)
        r = np.zeros(120, dtype=np.float64)
        if t % 3 == 0:
            r[0] = 1.0  # ~0.27% positive rate
        eng_ctr.observe_feedback(pkt, r)
    pkt_check = eng_ctr.select_actions(rng.normal(size=(16, 4)), t_decision=11)
    assert np.all(np.isfinite(pkt_check.pred_full))
    assert np.all(np.abs(pkt_check.pred_full) < 25.0)

    # Nonlinear ground truth triggers tree residual fit cleanly and restores identically across persistence
    cfg = AdaptiveConfig(
        num_arms=2,
        backbone_type="ridge",
        tree_residual_only=True,
        backbone_refit_every=4,
        backbone_min_rows=80,
        seed=3,
    )
    bb = PluggableSlowBackbone(feature_dim=4, num_arms=2, config=cfg)
    X_raw = rng.normal(size=(360, 4))
    X_std = X_raw.copy()
    acts = rng.integers(0, 2, size=360, dtype=np.int64)
    targets = np.where((X_raw[:, 0] > 0.0) & (X_raw[:, 1] > 0.0), 2.5, -1.5) + np.where(acts == 1, 0.3, 0.0)
    bb.update_ridge(X_std, acts, targets)
    bb.refit_tree_residuals(X_raw, X_std, acts, targets)
    pred_before = bb.predict_tree_residual(X_raw[:10])
    assert pred_before is not None

    eng = TheseusEngine(cfg)
    for t in range(6):
        Xt = X_raw[t * 60 : (t + 1) * 60]
        pt = eng.select_actions(Xt, t_decision=t)
        rt = np.where((Xt[:, 0] > 0.0) & (Xt[:, 1] > 0.0), 2.5, -1.5)
        eng.observe_feedback(pt, rt)

    state = eng.to_state_dict()
    assert "r_scale_ema" in state["counters"]
    assert "res_boosters" in state["backbone"]
    eng_restored = TheseusEngine.from_state_dict(state)

    X_test = rng.normal(size=(12, 4))
    out_orig = eng.select_actions(X_test, t_decision=99)
    out_rest = eng_restored.select_actions(X_test, t_decision=99)
    assert np.allclose(out_orig.pred_full, out_rest.pred_full, atol=1e-10)
    assert np.array_equal(out_orig.actions, out_rest.actions)


def test_meta_arbiter_prob_mixture_onboarding_and_regression_fallback() -> None:
    """MetaArbiter mixes probabilities when enabled, respects masks, and onboard-protects weights."""
    spec_cls = TaskSpec(task_type="binary", num_outputs=2)
    arb = MetaArbiter(spec_cls, TheseusConfig(use_prob_mixture=True))
    c1 = HybridCandidate("a", np.log(np.array([[0.9, 0.1]])), np.array([[0.9, 0.1]]), np.ones((1, 2)), ("a",))
    c2 = HybridCandidate("b", np.log(np.array([[0.1, 0.9]])), np.array([[0.1, 0.9]]), np.ones((1, 2)), ("b",))

    # Equal weights in prob space yield [0.5, 0.5]; mask out class 0 -> [0.0, 1.0]
    _, p_unmasked, _ = arb.combine([c1, c2])
    assert p_unmasked is not None and np.allclose(p_unmasked, [[0.5, 0.5]])
    sc_m, p_m, _ = arb.combine([c1, c2], mask=ActionMask(np.array([[False, True]])))
    assert p_m is not None and p_m[0, 0] == 0.0 and sc_m[0, 0] <= -1e8

    # Update converges on c1; dynamically introducing c3 bounds its initial weight
    Xf = np.zeros((1, 2), dtype=np.float64)
    for _ in range(15):
        arb.update(Xf, np.array([0], dtype=np.int64), [c1, c2])
    w_c1_before = arb.weights["a"]
    c3 = HybridCandidate("new_spec", np.log(np.array([[0.5, 0.5]])), np.array([[0.5, 0.5]]), np.ones((1, 2)), ("new",))
    w_after = arb.update(Xf, np.array([0], dtype=np.int64), [c1, c2, c3])
    assert w_after["new_spec"] <= 0.05
    assert w_after["a"] > 0.85 * w_c1_before

    # Regression mode ignores use_prob_mixture and averages scores directly
    spec_reg = TaskSpec(task_type="regression", num_outputs=1)
    arb_reg = MetaArbiter(spec_reg, TheseusConfig(use_prob_mixture=True))
    r1 = HybridCandidate("r1", np.array([[4.0]]), None, np.ones((1, 1)), ("r1",))
    r2 = HybridCandidate("r2", np.array([[0.0]]), None, np.ones((1, 1)), ("r2",))
    sc_r, pr_r, _ = arb_reg.combine([r1, r2])
    assert pr_r is None and np.allclose(sc_r, [[2.0]])


def test_theseus_loop_specialists_set_feature_fn_and_delayed_stream() -> None:
    """Promoted TheseusLoop integrates global/NSE/LGBM specialists, recompiles cleanly, and handles delay."""
    rng = np.random.default_rng(19)
    spec = TaskSpec(task_type="binary", num_outputs=2)
    cfg = TheseusConfig(
        seed=19,
        min_era_size=40,
        use_firewall=False,
        rff_dim=16,
        rff_refit_every=5,
        lgbm_refit_every=4,
    )
    loop = TheseusLoop(spec, config=cfg)

    batches = []
    for t in range(12):
        X = rng.normal(size=(24, 5))
        y = ((X[:, 0] * X[:, 1] + 0.5 * X[:, 2]) > 0.0).astype(np.int64)
        batches.append(DataBatch(X=X, y=y, timestamps=np.full(24, float(t), dtype=np.float64)))

    recs_sync = loop.run_stream(batches, label_delay_batches=0)
    assert len(recs_sync) == 12
    _, _, final_cands, _ = loop.predict_batch(batches[0].X)
    cand_names = {c.name for c in final_cands}
    assert {"anchor", "global_glm", "rff_global", "rff_recent", "nse_pool", "lgbm_nl"}.issubset(cand_names)

    # Recompile with a 2-column projection; must rebuild global/RFF/NSE state without shape mismatch
    loop.set_feature_fn(lambda xr: xr[:, :2])
    sc2, pr2, cands2, sel2 = loop.predict_batch(batches[0].X)
    assert sc2.shape == (24, 2) and pr2 is not None and pr2.shape == (24, 2)
    rec2 = loop.update_batch(batches[0], sc2, pr2, cands2, sel2)
    assert np.isfinite(rec2.loss)

    # Delayed stream support (also check short stream shorter than delay drains safely)
    loop_del = TheseusLoop(spec, config=cfg)
    recs_del = loop_del.run_stream(batches[:4], label_delay_batches=6)
    assert [r.step for r in recs_del] == [0, 1, 2, 3]
    assert all(np.isfinite(r.loss) for r in recs_del)


@given(
    n_arms=st.integers(min_value=2, max_value=6),
    seed=st.integers(min_value=0, max_value=500),
    gamma_mult=st.floats(min_value=1.0, max_value=8.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=25)
def test_pbt_igw_propensity_simplex_valid(n_arms: int, seed: int, gamma_mult: float) -> None:
    """Property: IGW select_actions always outputs valid finite indices and strictly positive propensities."""
    rng = np.random.default_rng(seed)
    eng = TheseusEngine(AdaptiveConfig(num_arms=n_arms, exploration_mode="igw", igw_gamma_mult=gamma_mult, seed=seed))
    X = rng.normal(size=(8, 3))
    mask = np.ones((8, n_arms), dtype=bool)
    mask[:, -1] = False  # Always keep at least n_arms - 1 >= 1 valid arm
    pkt = eng.select_actions(X, t_decision=0, valid_mask=mask)
    assert np.all((pkt.actions >= 0) & (pkt.actions < n_arms - 1))
    assert np.all(np.isfinite(pkt.propensities) & (pkt.propensities > 0.0) & (pkt.propensities <= 1.0 + 1e-12))
