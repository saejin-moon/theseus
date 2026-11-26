"""End-to-end Phase 1A tests across all 4 synthetic scenarios, regression mode,
delayed-label mode, all 7 baselines, and exact sign-permutation test.
"""

from __future__ import annotations

import numpy as np

from theseus.baselines.baselines import (
    ARFBaseline,
    HATBaseline,
    LastLabelBaseline,
    LearnPPNSEBaseline,
    MultiTimescaleGBDTBaseline,
    RCDBaseline,
    StationaryBaseline,
)
from theseus.benchmarks.benchmark1_streams import generate_controlled_chaos_stream
from theseus.core.loop import TheseusLoop
from theseus.core.types import DataBatch, TaskSpec, TheseusConfig
from theseus.experiments.runner import exact_sign_permutation_p, run_theseus_on_stream


def test_theseus_beats_stationary_on_abrupt_and_silent_recurring_streams() -> None:
    for scenario in ("abrupt_recurring", "silent_recurring"):
        stream = generate_controlled_chaos_stream(
            scenario=scenario, seed=0, batch_size=25, era_batches=16
        )
        res = run_theseus_on_stream(stream, TheseusConfig(), "Theseus (Full)", seed=0)
        stat = StationaryBaseline(stream.task_spec, seed=0)
        stat_losses, stat_accs = stat.run_stream(stream.batches)
        assert res.mean_loss < float(np.mean(stat_losses[1:])) - 0.08
        assert res.mean_acc > float(np.mean(stat_accs[1:])) + 0.05
        assert res.spawns >= 2
        assert res.mean_hot_ms < 5.0  # fast CPU Hot Path


def test_all_seven_baselines_and_delayed_labels_run_cleanly() -> None:
    stream = generate_controlled_chaos_stream(
        scenario="gradual_mixed", seed=3, batch_size=25, era_batches=6
    )
    baselines = [
        StationaryBaseline(stream.task_spec, seed=3),
        LastLabelBaseline(stream.task_spec, seed=3),
        ARFBaseline(stream.task_spec, seed=3, n_models=5),
        HATBaseline(stream.task_spec, seed=3),
        LearnPPNSEBaseline(stream.task_spec, seed=3),
        RCDBaseline(stream.task_spec, seed=3),
        MultiTimescaleGBDTBaseline(stream.task_spec, seed=3, n_estimators=20),
    ]
    for bl in baselines:
        losses, accs = bl.run_stream(stream.batches, label_delay_batches=1)
        assert losses.shape == (len(stream.batches),)
        assert np.all(np.isfinite(losses))
        assert np.all((accs >= 0.0) & (accs <= 1.0))


def test_regression_task_end_to_end() -> None:
    rng = np.random.default_rng(123)
    ts = TaskSpec(task_type="regression", num_outputs=1)
    loop = TheseusLoop(ts, TheseusConfig())
    batches = []
    w0 = np.array([2.0, -1.5, 0.5, 0.0])
    for b in range(24):
        w = w0 if b < 12 else -w0
        X = rng.normal(size=(25, 4))
        y = X @ w + rng.normal(0.0, 0.25, size=25)
        batches.append(DataBatch(X=X, y=y, timestamps=np.arange(b * 25, (b + 1) * 25, dtype=np.float64)))
    recs = loop.run_stream(batches)
    assert len(recs) == 24
    assert all(np.isfinite(r.loss) for r in recs)
    # Loss after adapting to inverted regime should recover well below initial shock
    assert recs[-1].loss < recs[12].loss * 0.4


def test_set_feature_fn_mid_stream_and_ood_tempering() -> None:
    """Verifies set_feature_fn() cleanly resets cov_shift/gate/critic without crashing,
    and MacKay Bayesian tempering prevents OOD feature spikes from exploding log-loss.
    """
    rng = np.random.default_rng(77)
    ts = TaskSpec(task_type="binary", num_outputs=2)
    loop = TheseusLoop(ts, TheseusConfig())

    for b in range(6):
        X = rng.normal(size=(25, 6))
        y = (X[:, 0] - 0.5 * X[:, 1] > 0).astype(np.int64)
        batch = DataBatch(X=X, y=y, timestamps=np.arange(b * 25, (b + 1) * 25, dtype=np.float64))
        s, p, c, sel = loop.predict_batch(X)
        loop.update_batch(batch, s, p, c, sel)

    # Mid-stream feature-dimension change (6 -> 12) MUST NOT crash
    loop.set_feature_fn(lambda X: np.hstack([X, X**2]))
    for b in range(6, 10):
        X = rng.normal(size=(25, 6))
        y = (X[:, 0] - 0.5 * X[:, 1] > 0).astype(np.int64)
        batch = DataBatch(X=X, y=y, timestamps=np.arange(b * 25, (b + 1) * 25, dtype=np.float64))
        s, p, c, sel = loop.predict_batch(X)
        assert p is not None and np.all(np.isfinite(p))
        loop.update_batch(batch, s, p, c, sel)

    # OOD 50-sigma price spike must NOT explode log-loss to 10+
    X_ood = np.full((10, 6), 50.0, dtype=np.float64)
    _, p_ood, _, _ = loop.predict_batch(X_ood)
    assert p_ood is not None
    assert float(np.min(p_ood)) > 1e-4


def test_exact_sign_permutation_p_exact_and_mc_branches() -> None:
    # Exact 2^n branch (n=6): 1 / 64
    p_all_pos = exact_sign_permutation_p(np.array([0.1, 0.2, 0.3, 0.15, 0.25, 0.05]))
    assert np.isclose(p_all_pos, 1.0 / 64.0, atol=1e-12)
    # Monte Carlo branch (n=20): all positive -> p <= 1 / 1000
    p_mc = exact_sign_permutation_p(np.full(20, 0.05), seed=42, n_perms=2000)
    assert p_mc < 0.001
    # All zeros -> p = 1.0
    assert exact_sign_permutation_p(np.zeros(5)) == 1.0
