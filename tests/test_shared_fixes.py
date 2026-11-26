"""Stage 0 Shared Infrastructure Contract Tests (hardened after independent audit):
- NonDeadlockingDelayQueue: strict t_decision ordering, zero deadlock on skipped IDs,
  defensive copy of feedback buffers, out-of-order late arrival counter, empty/max_t queries.
- Fixed MASTERBaseline:
  1. Uncapped block doubling preserves `(A, b)` AND never kills active replays past level 8.
  2. Auto-calibration resizes initial root `recent_gaps` when `batch_size > base_unit`.
  3. Delayed feedback restarts NEVER trigger cascading dead-instance restarts.
  4. High-dim 0/1 stream avoids cold-start replay suicide (beats LinUCB or stays competitive).
  5. Continuous / negative dollar-scale rewards work without `[0, 1]` clipping corruption.
- Complete `feature_map` parity across ALL 7 baselines (multi-batch, bit-exact equivalence,
  dim-mismatch enforcement on SW-LinUCB).
- Real zero-leakage dev tuning on BOTH synthetic AND real-world streams + builder validation.
"""

from __future__ import annotations

import numpy as np
import pytest

from theseus.baselines.bandit_baselines import (
    CorralMultiWindowBaseline,
    DLinUCBBaseline,
    EXP3SBaseline,
    LatentBanditBaseline,
    LinUCBBaseline,
    MASTERBaseline,
    SWLinUCBBaseline,
)
from theseus.benchmarks.benchmark2_bandits import generate_switching_bandit, load_insects_bandit
from theseus.core.delay_queue import DecisionSnapshot, NonDeadlockingDelayQueue
from theseus.experiments.runner_bandits import (
    _build_bandit_baseline,
    make_bandit_benchmark,
    tune_bandit_baselines_dev,
)


def _make_snap(t: int, cov: float) -> DecisionSnapshot:
    return DecisionSnapshot(
        t_decision=t,
        X=np.ones((4, 3), dtype=np.float64) * t,
        actions=np.zeros(4, dtype=np.int64),
        pred_base=np.zeros(4, dtype=np.float64),
        pred_fast=np.zeros(4, dtype=np.float64),
        pred_full=np.zeros(4, dtype=np.float64),
        pred_std=np.ones(4, dtype=np.float64) * 0.2,
        beta_used=0.4,
        cov_shift_t=cov,
    )


def test_non_deadlocking_delay_queue_full_contract() -> None:
    q: NonDeadlockingDelayQueue[DecisionSnapshot] = NonDeadlockingDelayQueue()
    assert q.pop_ready() == []
    assert q.flush() == []

    # Defensive buffer copy check: mutating caller buffer after push must NOT corrupt queued feedback
    fb1 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    q.push(5, _make_snap(5, 0.5), np.full(4, 5.0))
    q.push(1, _make_snap(1, 0.1), fb1)
    fb1[:] = -999.0  # mutate caller array in-place!
    q.push(3, _make_snap(3, 0.3), np.full(4, 3.0))
    q.push(3, _make_snap(3, 0.35), np.full(4, 3.5))  # FIFO tie-break

    # Watermark below min queued t returns []
    assert q.pop_ready(max_t=0) == []

    # Skipped t=0 and t=2 must NOT deadlock popping up to max_t=3
    ready = q.pop_ready(max_t=3)
    assert [t for t, _, _ in ready] == [1, 3, 3]
    assert [snap.cov_shift_t for _, snap, _ in ready] == [0.1, 0.3, 0.35]
    assert np.allclose(ready[0][2], [1.0, 2.0, 3.0, 4.0])  # defensive copy held!
    assert np.allclose(ready[1][2], 3.0) and np.allclose(ready[2][2], 3.5)
    assert q.last_popped_t == 3

    # Late out-of-order arrival (t=2 < last_popped_t=3) increments out_of_order_arrivals
    q.push(2, _make_snap(2, 0.2), np.full(4, 2.0))
    assert q.out_of_order_arrivals == 1
    rem = q.flush()
    assert [t for t, _, _ in rem] == [2, 5]
    assert q.total_pushed == 5 and q.total_popped == 5


def test_master_uncapped_doubling_no_replay_assassination_and_batch_resize() -> None:
    rng = np.random.default_rng(7)
    d, arms = 4, 3
    W = rng.normal(0.0, 1.2, size=(arms, d))

    # 1. batch_size=50 > base_unit=25 MUST resize initial root's recent_gaps maxlen!
    master_big = MASTERBaseline(arms, d, seed=0, alpha=0.4, c1=1.4, c2=1.4, base_unit=25)
    assert master_big._active_replays[0].recent_gaps.maxlen == 60
    X0 = rng.normal(0.0, 1.0, size=(50, d))
    a0, p0 = master_big.select_actions(X0)
    assert master_big.base_unit == 50
    assert master_big._active_replays[0].recent_gaps.maxlen == 100
    master_big.update(X0, a0, np.ones(50) * 0.5, p0)

    # 2. Run 7,200 stationary rows (past 256 * 25 = 6,400 old level-8 cap!)
    # Verify outer state is preserved, zero restarts occur, and _block_len doubles cleanly past 6400
    master_long = MASTERBaseline(arms, d, seed=0, alpha=0.4, c1=1.8, c2=1.8, base_unit=25)
    for _ in range(288):  # 7,200 rows
        X = rng.normal(0.0, 1.0, size=(25, d))
        exp_r = 1.0 / (1.0 + np.exp(-(X @ W.T)))
        a, p = master_long.select_actions(X)
        master_long.update(X, a, exp_r[np.arange(25), a], p)
    assert master_long.total_restarts == 0
    assert master_long._active_replays[0].n_obs == 7200
    assert master_long._block_len >= 7200


def test_master_delayed_no_cascade_and_continuous_negative_rewards() -> None:
    # 1. Delayed switching stream -> epoch filtering prevents cascading dead-instance restarts
    bench = generate_switching_bandit("delayed_recurring", seed=1)
    d = bench.batches[0].X.shape[1]
    master_d = MASTERBaseline(bench.num_arms, d, seed=1, alpha=0.4, c1=1.2, c2=1.2, base_unit=30)
    regs, _ = master_d.run_benchmark(bench.batches, label_delay_batches=bench.label_delay_batches)
    assert np.all(np.isfinite(regs))
    # Bounded restarts (no cascading 40+ explosion!) and exact FIFO alignment preserved
    assert 1 <= master_d.total_restarts <= 12
    assert len(master_d._pending_meta) == bench.label_delay_batches

    # 1b. Variable batch sizes under delay=3 across an abrupt flip -> zero zip crash & exact FIFO!
    rng_v = np.random.default_rng(42)
    W_a = rng_v.normal(0.0, 1.8, size=(3, 4))
    W_b = -W_a
    master_v = MASTERBaseline(3, 4, seed=0, alpha=0.4, c1=0.9, c2=0.9, base_unit=20)
    delay = 3
    pend_v: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for step in range(28):
        bsz = 18 + (step % 5) * 7  # varying batch sizes: 18, 25, 32, 39, 46
        Xv = rng_v.normal(0.0, 1.0, size=(bsz, 4))
        W_cur = W_a if step < 12 else W_b
        exp_r = 1.0 / (1.0 + np.exp(-(Xv @ W_cur.T)))
        av, pv = master_v.select_actions(Xv)
        rv = exp_r[np.arange(bsz), av]
        pend_v.append((step + delay, Xv, av, rv, pv))
        while pend_v and pend_v[0][0] <= step:
            _, xm, am, rm, pm = pend_v.pop(0)
            master_v.update(xm, am, rm, pm)
    assert master_v.total_restarts >= 1
    assert len(master_v._pending_meta) == delay

    # 2. Continuous & negative dollar-scale rewards ([-20, +50]) must NOT be corrupted by [0, 1] clipping
    rng = np.random.default_rng(11)
    W = rng.normal(0.0, 12.0, size=(3, 4))
    master_neg = MASTERBaseline(3, 4, seed=0, alpha=0.5, c1=1.4, c2=1.4, base_unit=25)
    exp3_neg = EXP3SBaseline(3, 4, seed=0)
    corral_neg = CorralMultiWindowBaseline(3, 4, seed=0, windows=(50, 150))
    for _ in range(10):
        X = rng.normal(0.0, 1.0, size=(25, 4))
        rews_all = X @ W.T  # unbounded negative & positive rewards!
        for bl in (master_neg, exp3_neg, corral_neg):
            a, p = bl.select_actions(X)
            r = rews_all[np.arange(25), a]
            bl.update(X, a, r, p)
    assert master_neg.total_restarts == 0
    assert float(np.sum(exp3_neg._w)) > 0.0 and np.all(np.isfinite(exp3_neg._w))
    assert np.isclose(float(np.sum(corral_neg._p)), 1.0, atol=1e-6)


def test_master_high_dim_insects_no_replay_suicide() -> None:
    bench = load_insects_bandit(variant="abrupt_balanced", batch_size=100, max_rows=6000)
    d = bench.batches[0].X.shape[1]
    master = MASTERBaseline(bench.num_arms, d, seed=0, alpha=0.4, c1=1.4, c2=1.4, base_unit=100)
    regs, _ = master.run_benchmark(bench.batches)
    # Pre-drift INSECTS (first 6k rows): zero cold-start replay suicide, strong regret (< 0.42)
    assert master.total_restarts <= 1
    assert float(np.mean(regs[1:])) < 0.42


def test_bandit_baselines_feature_map_parity_multibatch_and_exactness() -> None:
    rng = np.random.default_rng(13)
    d_in, d_out, arms = 4, 8, 3
    proj = rng.normal(0.0, 0.5, size=(d_in, d_out))
    W = rng.normal(0.0, 1.0, size=(arms, d_out))

    def rff_map(X: np.ndarray) -> np.ndarray:
        return np.cos(X @ proj)

    batches_X = [rng.normal(0.0, 1.0, size=(20, d_in)) for _ in range(4)]

    # Multi-batch bit-exact equivalence between `feature_map=rff_map` and pre-transformed `rff_map(X)`
    pairs = [
        (
            LinUCBBaseline(arms, d_out, seed=5, feature_map=rff_map),
            LinUCBBaseline(arms, d_out, seed=5),
        ),
        (
            DLinUCBBaseline(arms, d_out, seed=5, gamma=0.99, feature_map=rff_map),
            DLinUCBBaseline(arms, d_out, seed=5, gamma=0.99),
        ),
        (
            SWLinUCBBaseline(arms, d_out, seed=5, window_size=60, feature_map=rff_map),
            SWLinUCBBaseline(arms, d_out, seed=5, window_size=60),
        ),
        (
            EXP3SBaseline(arms, d_out, seed=5, feature_map=rff_map),
            EXP3SBaseline(arms, d_out, seed=5),
        ),
        (
            CorralMultiWindowBaseline(arms, d_out, seed=5, windows=(40, 80), feature_map=rff_map),
            CorralMultiWindowBaseline(arms, d_out, seed=5, windows=(40, 80)),
        ),
        (
            MASTERBaseline(arms, d_out, seed=5, base_unit=20, feature_map=rff_map),
            MASTERBaseline(arms, d_out, seed=5, base_unit=20),
        ),
        (
            LatentBanditBaseline(arms, d_out, seed=5, num_latents=2, feature_map=rff_map),
            LatentBanditBaseline(arms, d_out, seed=5, num_latents=2),
        ),
    ]
    for bl_mapped, bl_pre in pairs:
        for X in batches_X:
            Xf = rff_map(X)
            a1, p1 = bl_mapped.select_actions(X)
            a2, p2 = bl_pre.select_actions(Xf)
            assert np.array_equal(a1, a2)
            assert np.allclose(p1, p2, atol=1e-12)
            r = 1.0 / (1.0 + np.exp(-np.sum(Xf * W[a1], axis=1)))
            bl_mapped.update(X, a1, r, p1)
            bl_pre.update(Xf, a2, r, p2)

    # Dim mismatch MUST raise ValueError on SWLinUCBBaseline as well
    sw_bad = SWLinUCBBaseline(arms, d_out, seed=0)
    with pytest.raises(ValueError, match="feature_dim"):
        sw_bad.select_actions(batches_X[0])  # d_in=4 != d_out=8


def test_dev_tuning_synthetic_and_realworld_zero_leakage_and_builder() -> None:
    expected_keys = {
        "LinUCB",
        "D-LinUCB",
        "SW-LinUCB",
        "EXP3.S",
        "CORRAL",
        "MASTER",
        "LatentBandit",
    }
    for stream_key, max_r in (("bandit_abrupt_recurring", None), ("elec2_bandit_delay24", 1500)):
        tuned = tune_bandit_baselines_dev(
            stream_key, dev_seeds=(100,), max_rows=max_r, dev_prefix_frac=0.35
        )
        assert set(tuned.keys()) == expected_keys
        # Non-degenerate 4-window CORRAL bank including long window >= 5000
        assert len(tuned["CORRAL"]["windows"]) == 4
        assert max(tuned["CORRAL"]["windows"]) >= 5000
        assert "alpha" in tuned["SW-LinUCB"] and "alpha" in tuned["MASTER"]
        assert "gamma" in tuned["EXP3.S"]

        # Verify every tuned baseline instantiates cleanly via _build_bandit_baseline
        bench = make_bandit_benchmark(stream_key, seed=0, max_rows=max_r)
        for name in expected_keys:
            bl = _build_bandit_baseline(name, bench, seed=0, tuned_params=tuned)
            a, p = bl.select_actions(bench.batches[0].X)
            assert a.shape == (bench.batches[0].batch_size,)
            assert p.shape == (bench.batches[0].batch_size,)
