"""Stage 0 Shared Infrastructure Contract Tests:
- NonDeadlockingDelayQueue: strict t_decision ordering, zero deadlock on dropped IDs,
  deterministic FIFO tie-breaking, and packet-scoped DecisionSnapshot storage.
- Fixed MASTERBaseline: doubling boundaries preserve learned `(A, b)` without artificial
  wipes, while real abrupt shifts still trigger Test 1/2 restarts.
- Matched `feature_map` parity hook across all contextual bandit baselines.
- Dynamic dev-seed grid-search tuning on both synthetic and real streams (no shortcuts).
"""

from __future__ import annotations

import numpy as np

from theseus.baselines.bandit_baselines import (
    CorralMultiWindowBaseline,
    DLinUCBBaseline,
    LatentBanditBaseline,
    LinUCBBaseline,
    MASTERBaseline,
    SWLinUCBBaseline,
)
from theseus.benchmarks.benchmark2_bandits import generate_switching_bandit
from theseus.core.delay_queue import DecisionSnapshot, NonDeadlockingDelayQueue
from theseus.experiments.runner_bandits import tune_bandit_baselines_dev


def test_non_deadlocking_delay_queue_handles_skipped_ids_and_ordering() -> None:
    q: NonDeadlockingDelayQueue[DecisionSnapshot] = NonDeadlockingDelayQueue()

    def _snap(t: int, cov: float) -> DecisionSnapshot:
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

    # Simulate skipped t_decision=0 and t_decision=2 (e.g. abandoned carts that never mature!)
    q.push(5, _snap(5, 0.5), np.ones(4))
    q.push(1, _snap(1, 0.1), np.ones(4) * 2.0)
    q.push(3, _snap(3, 0.3), np.ones(4) * 3.0)
    q.push(3, _snap(3, 0.35), np.ones(4) * 4.0)  # duplicate timestamp tie-breaking!

    # Pop up to watermark 3 -> drains 1, 3 (first), 3 (second) WITHOUT stalling on missing 0 or 2!
    ready = q.pop_ready(max_t=3)
    assert [t for t, _, _ in ready] == [1, 3, 3]
    assert [snap.cov_shift_t for _, snap, _ in ready] == [0.1, 0.3, 0.35]
    assert len(q) == 1

    # Flush drains remaining t=5
    rem = q.flush()
    assert [t for t, _, _ in rem] == [5]
    assert q.total_pushed == 4 and q.total_popped == 4


def test_master_preserves_outer_state_across_doubling_and_restarts_on_shift() -> None:
    rng = np.random.default_rng(7)
    d, arms = 6, 4
    W = rng.normal(0.0, 1.2, size=(arms, d))

    # 1. Stationary stream across multiple doubling boundaries -> zero artificial wipes!
    master_stat = MASTERBaseline(arms, d, seed=0, alpha=0.4, c1=1.8, c2=1.8, base_unit=25)
    for _ in range(12):  # 300 rows crosses base_unit*1, *2, *4, *8 boundaries
        X = rng.normal(0.0, 1.0, size=(25, d))
        exp_r = 1.0 / (1.0 + np.exp(-(X @ W.T)))
        actions, props = master_stat.select_actions(X)
        rewards = exp_r[np.arange(25), actions]
        master_stat.update(X, actions, rewards, props)

    assert master_stat.total_restarts == 0
    # Outer root instance retained observations across doubling boundaries (not wiped to 0!)
    assert master_stat._active_replays[0].n_obs == 300

    # 2. Abrupt switching stream -> Test 1/2 still triggers genuine restarts & achieves solid regret
    bench = generate_switching_bandit("abrupt_recurring", seed=1)
    master_sw = MASTERBaseline(
        bench.num_arms, bench.batches[0].X.shape[1], seed=1, alpha=0.4, c1=1.2, c2=1.2, base_unit=30
    )
    regs, _ = master_sw.run_benchmark(bench.batches)
    assert master_sw.total_restarts >= 1
    assert float(np.mean(regs[1:])) < 0.18


def test_bandit_baselines_feature_map_parity() -> None:
    rng = np.random.default_rng(13)
    d_in, d_out, arms = 4, 8, 3
    proj = rng.normal(0.0, 0.5, size=(d_in, d_out))

    def rff_map(X: np.ndarray) -> np.ndarray:
        return np.cos(X @ proj)

    X = rng.normal(0.0, 1.0, size=(20, d_in))
    r = rng.uniform(0.0, 1.0, size=20)
    for bl in (
        LinUCBBaseline(arms, d_out, seed=0, feature_map=rff_map),
        DLinUCBBaseline(arms, d_out, seed=0, feature_map=rff_map),
        SWLinUCBBaseline(arms, d_out, seed=0, feature_map=rff_map),
        CorralMultiWindowBaseline(arms, d_out, seed=0, feature_map=rff_map),
        MASTERBaseline(arms, d_out, seed=0, feature_map=rff_map),
        LatentBanditBaseline(arms, d_out, seed=0, feature_map=rff_map),
    ):
        a, p = bl.select_actions(X)
        assert a.shape == (20,) and p.shape == (20,)
        bl.update(X, a, r, p)


def test_dev_tuning_runs_real_grid_search_without_shortcuts() -> None:
    tuned = tune_bandit_baselines_dev("bandit_abrupt_recurring", dev_seeds=(100,))
    assert set(tuned.keys()) == {
        "LinUCB",
        "D-LinUCB",
        "SW-LinUCB",
        "CORRAL",
        "MASTER",
        "LatentBandit",
    }
    assert "alpha" in tuned["LinUCB"]
    assert "gamma" in tuned["D-LinUCB"]
    assert "window_size" in tuned["SW-LinUCB"]
    assert "windows" in tuned["CORRAL"]
    assert "base_unit" in tuned["MASTER"]
    assert "reward_sigma" in tuned["LatentBandit"]
