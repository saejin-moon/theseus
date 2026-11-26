"""Unit & mathematical contract tests for Phase 1A:
- Strict statelessness of specialist agents
- Anti-Recency Firewall invariance for Agent 1
- Hard ActionMask / ConstraintFilter enforcement
- Unified (N, K_out) logit/offset residual bounds on binary, 6-class multiclass, and regression.
"""

from __future__ import annotations

import numpy as np
import pytest

from theseus.agents.specialists import FastResidualScoutAgent, InvariantAnchorAgent
from theseus.core.loop import TheseusLoop
from theseus.core.math_utils import fit_glm_map, softmax
from theseus.core.memory import HistoricalStore
from theseus.core.types import (
    ActionMask,
    DataBatch,
    GlobalCritiquePacket,
    ReactiveCritiquePacket,
    TaskSpec,
    TheseusConfig,
    apply_action_mask,
)
from theseus.critic.decomposed_critic import DecomposedCritic


def test_stateless_specialists_are_bit_identical() -> None:
    rng = np.random.default_rng(7)
    ts = TaskSpec(task_type="binary", num_outputs=2)
    cfg = TheseusConfig()

    X1 = rng.normal(size=(120, 6))
    y1 = (X1[:, 0] + 0.5 * X1[:, 1] > 0).astype(np.int64)
    X2 = rng.normal(size=(120, 6))
    y2 = (X2[:, 0] - 0.8 * X2[:, 2] > 0).astype(np.int64)
    X_eval = rng.normal(size=(30, 6))

    eras_target = [(0, X1, y1), (1, X2, y2)]
    crit = GlobalCritiquePacket(num_finalized_eras=2)

    anchor = InvariantAnchorAgent(ts, cfg)
    m_before = anchor.fit(eras_target, crit)
    out_before = anchor.predict(m_before, X_eval)

    # Fit on completely unrelated garbage data in between
    X_junk = rng.normal(loc=10.0, scale=5.0, size=(200, 6))
    y_junk = rng.integers(0, 2, size=200)
    _ = anchor.fit([(99, X_junk, y_junk)], crit)

    # Re-fit on original eras -> must be bit-identical
    m_after = anchor.fit(eras_target, crit)
    out_after = anchor.predict(m_after, X_eval)

    np.testing.assert_array_equal(out_before.scores, out_after.scores)
    np.testing.assert_array_equal(out_before.epistemic_var, out_after.epistemic_var)

    # Same statelessness test for FastResidualScoutAgent
    scout = FastResidualScoutAgent(ts, cfg)
    reactive = ReactiveCritiquePacket(
        changepoint_prob=0.6,
        expected_run_length=3.0,
        covariate_shift_score=0.5,
        transfer_conflict_score=0.2,
        transfer_conflict_triggered=True,
        residual_shrinkage=0.6,
        active_regime_id=0,
        brier_reliability=0.02,
        brier_resolution=0.1,
        brier_uncertainty=0.2,
    )
    base_scores = np.zeros((120, 2), dtype=np.float64)
    r1 = scout.fit_residual(X1, y1, base_scores, reactive)
    d1 = scout.predict_delta(r1, X_eval)

    _ = scout.fit_residual(X_junk[:120], y_junk[:120], base_scores, reactive)

    r2 = scout.fit_residual(X1, y1, base_scores, reactive)
    d2 = scout.predict_delta(r2, X_eval)
    np.testing.assert_array_equal(d1.scores, d2.scores)


def test_anti_recency_firewall_shields_agent1_from_recent_tail_spike() -> None:
    rng = np.random.default_rng(13)
    ts = TaskSpec(task_type="binary", num_outputs=2)
    cfg_fw = TheseusConfig(min_era_size=100, use_firewall=True)
    cfg_no_fw = TheseusConfig(min_era_size=100, use_firewall=False)

    store = HistoricalStore(min_era_size=100)
    # Two clean finalized eras
    X_e0 = rng.normal(size=(120, 6))
    y_e0 = (X_e0[:, 0] > 0).astype(np.int64)
    store.append(X_e0, y_e0, np.arange(120, dtype=np.float64))
    assert store.maybe_finalize_era()

    X_e1 = rng.normal(size=(120, 6))
    y_e1 = (X_e1[:, 0] + X_e1[:, 1] > 0).astype(np.int64)
    store.append(X_e1, y_e1, np.arange(120, 240, dtype=np.float64))
    assert store.maybe_finalize_era()

    X_eval = rng.normal(size=(40, 6))
    anchor_fw = InvariantAnchorAgent(ts, cfg_fw)
    critic_fw = DecomposedCritic(ts, cfg_fw)

    eras_before, _ = store.get_finalized_eras()
    m0 = anchor_fw.fit(eras_before, GlobalCritiquePacket(num_finalized_eras=2))
    g_before = critic_fw.build_global_critique(eras_before, m0)
    out_before = anchor_fw.predict(anchor_fw.fit(eras_before, g_before), X_eval)

    # Inject extreme contradictory unfinalized recent tail spike (50 rows < min_era_size)
    X_spike = rng.normal(loc=5.0, scale=2.0, size=(50, 6))
    y_spike = (X_spike[:, 0] < 5.0).astype(np.int64)
    store.append(X_spike, y_spike, np.arange(240, 290, dtype=np.float64))

    eras_after, _ = store.get_finalized_eras()
    g_after = critic_fw.build_global_critique(eras_after, m0)
    out_after = anchor_fw.predict(anchor_fw.fit(eras_after, g_after), X_eval)

    # Firewalled GlobalCritiquePacket & Agent 1 must be 100% invariant to unfinalized tail spike!
    assert g_before == g_after
    np.testing.assert_array_equal(out_before.scores, out_after.scores)

    # Contrast: disabling firewall leaks the ACTUAL unfinalized tail X_spike + BOCPD decay into Agent 1
    eras_leaked, _ = store.get_finalized_eras(include_unfinalized_tail=True)
    assert len(eras_leaked) == 3 and eras_leaked[-1][1].shape[0] == 50
    critic_no_fw = DecomposedCritic(ts, cfg_no_fw)
    anchor_no_fw = InvariantAnchorAgent(ts, cfg_no_fw)
    g_leaked = critic_no_fw.build_global_critique(
        eras_leaked, m0, reactive_recency_decay=0.015
    )
    assert g_leaked.unfirewalled_recency_decay == 0.015
    out_leaked = anchor_no_fw.predict(anchor_no_fw.fit(eras_leaked, g_leaked), X_eval)
    assert not np.allclose(out_before.scores, out_leaked.scores)


def test_action_mask_and_constraint_filter_hard_enforcement() -> None:
    class _ForbidClassZeroFilter:
        def get_mask(self, X: np.ndarray, num_outputs: int) -> np.ndarray:
            mask = np.ones((X.shape[0], num_outputs), dtype=np.bool_)
            mask[:, 0] = False
            return mask

    # Reject all-False mask row
    with pytest.raises(ValueError, match="at least one valid output"):
        ActionMask(np.array([[False, False], [True, False]], dtype=np.bool_))

    scores = np.array([[5.0, 1.0, 0.5], [3.0, -1.0, 2.0]], dtype=np.float64)
    probs = softmax(scores)
    mask = ActionMask(np.array([[False, True, True], [False, False, True]], dtype=np.bool_))
    m_scores, m_probs = apply_action_mask(scores, probs, mask)
    assert m_probs is not None
    assert m_scores[0, 0] == -1e9
    assert m_probs[0, 0] == 0.0
    assert m_probs[1, 0] == 0.0 and m_probs[1, 1] == 0.0
    np.testing.assert_allclose(np.sum(m_probs, axis=1), 1.0, atol=1e-12)

    # End-to-end inside TheseusLoop on 6-class multiclass
    rng = np.random.default_rng(19)
    ts = TaskSpec(task_type="multiclass", num_outputs=6)
    loop = TheseusLoop(ts, TheseusConfig(), constraint_filter=_ForbidClassZeroFilter())
    for step in range(4):
        X = rng.normal(size=(25, 8))
        y = rng.integers(1, 6, size=25)
        batch = DataBatch(X=X, y=y, timestamps=np.arange(step * 25, (step + 1) * 25, dtype=np.float64))
        ens_s, ens_p, cands, sel = loop.predict_batch(X)
        assert ens_p is not None
        assert np.all(ens_p[:, 0] == 0.0)
        assert np.all(ens_s[:, 0] == -1e9)
        np.testing.assert_allclose(np.sum(ens_p, axis=1), 1.0, atol=1e-9)
        loop.update_batch(batch, ens_s, ens_p, cands, sel)


def test_multiclass_logit_offset_residual_stays_valid_probability_simplex() -> None:
    rng = np.random.default_rng(23)
    ts = TaskSpec(task_type="multiclass", num_outputs=6)
    cfg = TheseusConfig()

    X_base = rng.normal(size=(180, 10))
    W_true = rng.normal(size=(10, 6))
    y_base = np.argmax(X_base @ W_true, axis=1).astype(np.int64)
    base_model = fit_glm_map(X_base, y_base, ts, l2=1.0)

    # Shifted recent slice (inverted classes!)
    X_rec = rng.normal(size=(80, 10))
    y_rec = np.argmax(-(X_rec @ W_true), axis=1).astype(np.int64)
    base_logits_rec, _ = base_model.predict(X_rec)

    scout = FastResidualScoutAgent(ts, cfg)
    reactive = ReactiveCritiquePacket(
        changepoint_prob=0.85,
        expected_run_length=2.0,
        covariate_shift_score=0.0,
        transfer_conflict_score=0.5,
        transfer_conflict_triggered=True,
        residual_shrinkage=0.85,
        active_regime_id=0,
        brier_reliability=0.05,
        brier_resolution=0.1,
        brier_uncertainty=0.3,
    )
    res_model = scout.fit_residual(X_rec, y_rec, base_logits_rec, reactive)
    X_test = rng.normal(size=(40, 10))
    y_test = np.argmax(-(X_test @ W_true), axis=1).astype(np.int64)
    base_logits_test, _ = base_model.predict(X_test)
    delta_out = scout.predict_delta(res_model, X_test)

    combined_logits = base_logits_test + delta_out.scores
    combined_probs = softmax(combined_logits)
    assert combined_probs.shape == (40, 6)
    assert np.all(combined_probs > 0.0) and np.all(combined_probs < 1.0)
    np.testing.assert_allclose(np.sum(combined_probs, axis=1), 1.0, atol=1e-12)

    # Combined residual must dramatically improve accuracy over stale base on inverted test set
    base_acc = float(np.mean(np.argmax(base_logits_test, axis=1) == y_test))
    comb_acc = float(np.mean(np.argmax(combined_probs, axis=1) == y_test))
    assert comb_acc > base_acc + 0.25
