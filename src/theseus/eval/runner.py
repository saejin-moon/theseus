"""Unified evaluation, fair dev tuning, statistical tests, benchmark suites, and CLI."""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from theseus.core.ope import dr_estimate, ips_estimate, switch_dr_estimate
from theseus.core.types import FloatArray, IntArray, TheseusConfig, validate_1d_float
from theseus.engine.adaptive import TheseusEngine
from theseus.engine.config import AdaptiveConfig
from theseus.engine.explain import (
    BusinessGuardrailFilter,
    MerchantROISummary,
    compute_merchant_roi_summary,
    render_merchant_report_md,
)
from theseus.eval.baselines import (
    ARFBaseline,
    CorralMultiWindowBaseline,
    DelayAdjustedDLinUCBBaseline,
    DiscountedLinTSBaseline,
    DiscountedSARSABaseline,
    DLinUCBBaseline,
    DRLearnerUpliftBaseline,
    EXP3SBaseline,
    FittedQBaseline,
    GuardedCatBoostBanditBaseline,
    GuardedDLinUCBBaseline,
    GuardedOfflineLGBMBaseline,
    HATBaseline,
    LastLabelBaseline,
    LearnPPNSEBaseline,
    LinUCBBaseline,
    MASTERBaseline,
    MultiTimescaleGBDTBaseline,
    NeuralLinearTSBaseline,
    RCDBaseline,
    RiverARFOnlineBaseline,
    RollingQBaseline,
    StationaryBaseline,
    SWLinUCBBaseline,
    VWSquareCBBaseline,
)
from theseus.eval.benchmarks import (
    BanditBatch,
    LoggedBanditOPEBenchmark,
    SeasonalInventoryPricingMDP,
    generate_controlled_chaos_stream,
    load_elec2_stream,
    load_insects_stream,
    load_zozo_open_bandit_dataset,
    make_bandit_benchmark,
    make_commerce_benchmark,
)
from theseus.loops.bandit import BanditDecisionPacket, TheseusBanditLoop
from theseus.loops.mdp import MDPBenchmarkResult, TheseusMDPQAgent
from theseus.loops.supervised import TheseusLoop


@dataclass(frozen=True)
class RunMetrics:
    """Aggregate metrics for a single supervised benchmark run."""

    method: str
    stream: str
    seed: int
    mean_loss: float
    mean_acc: float
    post_shift_loss: float
    recovery_batches: float
    mean_hot_ms: float


@dataclass(frozen=True)
class BanditRunMetrics:
    """Aggregate metrics for a single contextual bandit benchmark run."""

    method: str
    stream: str
    seed: int
    mean_regret: float
    cum_regret: float
    mean_reward: float
    post_shift_regret: float
    recovery_batches: float
    mean_hot_ms: float
    switch_dr_rmse: float | None = None
    ips_rmse: float | None = None
    dr_rmse: float | None = None


@dataclass(frozen=True)
class ProdRunResult:
    """Aggregate metrics for a single commerce benchmark evaluation."""

    method: str
    benchmark: str
    seed: int
    total_value: float
    mean_value_per_tx: float
    mean_regret: float
    guardrail_violations: int
    peak_fdr: float | None
    chargeback_rate: float | None
    peak_recovery_batches: float | None
    mean_hot_ms: float
    mean_delay_confidence: float


def exact_sign_permutation_p(
    deltas: FloatArray,
    seed: int = 0,
    n_perms: int = 4000,
) -> float:
    """Two-sided paired sign-permutation p-value (exact enumeration when 2^n <= n_perms)."""
    d = validate_1d_float(deltas, name="deltas")
    n = d.shape[0]
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(d)))
    if n <= 12 and (1 << n) <= int(n_perms):
        bits = (np.arange(1 << n, dtype=np.int64)[:, None] >> np.arange(n, dtype=np.int64)) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        means = np.abs(np.mean(signs * d[None, :], axis=1))
        return float(np.mean(means >= obs - 1e-12))
    rng = np.random.default_rng(int(seed))
    signs_mc = rng.choice([-1.0, 1.0], size=(max(1, int(n_perms)), n))
    means_mc = np.abs(np.mean(signs_mc * d[None, :], axis=1))
    return float((float(np.sum(means_mc >= obs - 1e-12)) + 1.0) / (float(len(means_mc)) + 1.0))


def compute_post_shift_recovery(
    batch_losses: FloatArray,
    changepoint_steps: list[int],
    oracle_losses: FloatArray | None = None,
    margin: float = 0.12,
    max_horizon: int = 12,
) -> float:
    """Mean batches after each changepoint until loss returns within `margin` of baseline/oracle."""
    losses = validate_1d_float(batch_losses, name="batch_losses")
    if len(losses) == 0 or not changepoint_steps:
        return 0.0
    recs: list[float] = []
    for cp in changepoint_steps:
        if cp < 0 or cp >= len(losses):
            continue
        pre_mean = float(np.mean(losses[max(0, cp - 4) : cp])) if cp > 0 else float(np.min(losses))
        found = float(max_horizon)
        for h in range(min(int(max_horizon), len(losses) - cp)):
            thresh = (
                (float(oracle_losses[cp + h]) + margin)
                if oracle_losses is not None
                else (pre_mean + margin)
            )
            if float(losses[cp + h]) <= thresh:
                found = float(h)
                break
        recs.append(found)
    return float(np.mean(recs)) if recs else 0.0


def compute_peak_recovery(
    batch_regrets: list[float], peak_flags: list[bool]
) -> float | None:
    """Mean batches after peak-event transitions for regret to settle within margin."""
    if not batch_regrets or not any(peak_flags):
        return None
    arr = np.asarray(batch_regrets, dtype=np.float64)
    cps = [i for i, flag in enumerate(peak_flags) if flag and (i == 0 or not peak_flags[i - 1])]
    if not cps:
        return None
    return compute_post_shift_recovery(arr, cps, margin=max(0.05, 0.25 * float(np.std(arr))))


def _is_real_stream_key(key: str) -> bool:
    k = key.lower()
    return any(tok in k for tok in ("elec2", "insects", "bike", "uci_", "zozo"))


def _eval_bandit_prefix(
    bl_cls: type[Any],
    kwargs: dict[str, Any],
    batches: list[BanditBatch],
    delay: int,
) -> float:
    bl = bl_cls(**kwargs)
    regrets, _ = bl.run_benchmark(batches, label_delay_batches=delay)
    return float(np.mean(regrets)) if len(regrets) > 0 else float("inf")


def _grid_search_bandit(
    bl_cls: type[Any],
    base_kwargs: dict[str, Any],
    grid: list[dict[str, Any]],
    batches: list[BanditBatch],
    delay: int,
) -> dict[str, Any]:
    best_cfg = dict(grid[0])
    best_reg = float("inf")
    for cand in grid:
        reg = _eval_bandit_prefix(bl_cls, {**base_kwargs, **cand}, batches, delay)
        if reg < best_reg:
            best_reg = reg
            best_cfg = dict(cand)
    return best_cfg


def tune_bandit_baselines_dev(
    stream_key: str, max_rows: int = 25000
) -> tuple[dict[str, dict[str, Any]], int]:
    """Zero-leakage causal tuning on held-out dev seed (synthetic) or prefix (real)."""
    bench = make_bandit_benchmark(stream_key, seed=100, max_rows=max_rows)
    n_b = len(bench.batches)
    n_dev = max(2, min(n_b - 1, int(0.25 * n_b)))
    dev_batches = bench.batches[:n_dev]
    d = dev_batches[0].X.shape[1]
    base = {"num_arms": bench.num_arms, "feature_dim": d, "seed": 100}
    delay = bench.label_delay_batches

    tuned: dict[str, dict[str, Any]] = {
        "LinUCB": _grid_search_bandit(
            LinUCBBaseline, base, [{"alpha": a} for a in (0.12, 0.3, 0.7)], dev_batches, delay
        ),
        "DLinUCB": _grid_search_bandit(
            DLinUCBBaseline,
            base,
            [{"gamma": g, "alpha": a} for g in (0.96, 0.985, 0.995) for a in (0.15, 0.35, 0.7)],
            dev_batches,
            delay,
        ),
        "SWLinUCB": _grid_search_bandit(
            SWLinUCBBaseline,
            base,
            [{"window_size": w, "alpha": a} for w in (80, 160, 320) for a in (0.2, 0.5)],
            dev_batches,
            delay,
        ),
        "DelayDLinUCB": _grid_search_bandit(
            DelayAdjustedDLinUCBBaseline,
            base,
            [{"gamma": g, "alpha": a} for g in (0.96, 0.985, 0.995) for a in (0.15, 0.35, 0.7)],
            dev_batches,
            delay,
        ),
        "DiscountedLinTS": _grid_search_bandit(
            DiscountedLinTSBaseline,
            base,
            [{"gamma": g, "v_scale": v} for g in (0.97, 0.99) for v in (0.15, 0.35)],
            dev_batches,
            delay,
        ),
        "NeuralLinearTS": _grid_search_bandit(
            NeuralLinearTSBaseline,
            base,
            [{"gamma": g, "v_scale": v} for g in (0.97, 0.992) for v in (0.15, 0.35)],
            dev_batches,
            delay,
        ),
        "VWSquareCB": _grid_search_bandit(
            VWSquareCBBaseline,
            base,
            [
                {"gamma_scale": gs, "learning_rate": lr}
                for gs in (8.0, 20.0, 45.0)
                for lr in (0.15, 0.35)
            ],
            dev_batches,
            delay,
        )
        if len(dev_batches) >= 4
        else {"gamma_scale": 20.0, "learning_rate": 0.25},
        "MASTER": _grid_search_bandit(
            MASTERBaseline,
            base,
            [{"alpha": a} for a in (0.15, 0.35, 0.7)],
            dev_batches,
            delay,
        ),
    }
    return tuned, n_dev


def tune_prod_baselines_dev(
    b_key: str,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Causal dev-prefix tuning for commerce benchmarks (seed=100 prefix)."""
    bench = make_commerce_benchmark(b_key, seed=100)
    n_b = len(bench.batches)
    n_dev = max(2, min(n_b - 1, int(0.25 * n_b)))
    dev_batches = bench.batches[:n_dev]
    d = dev_batches[0].X.shape[1]

    def _score(bl_cls: type[Any], kwargs: dict[str, Any]) -> float:
        bl = bl_cls(bench.num_arms, d, seed=100, **kwargs)
        _, tot = _eval_commerce_baseline(bl, dev_batches, bench.delay_batches)
        return tot

    tuned: dict[str, dict[str, Any]] = {}
    for name, cls, grid in (
        (
            "DLinUCB",
            DLinUCBBaseline,
            [{"gamma": g, "alpha": a} for g in (0.97, 0.992) for a in (0.12, 0.3)],
        ),
        (
            "GuardedDLinUCB",
            GuardedDLinUCBBaseline,
            [{"gamma": g, "alpha": a} for g in (0.97, 0.992) for a in (0.12, 0.3)],
        ),
        (
            "DelayDLinUCB",
            DelayAdjustedDLinUCBBaseline,
            [{"gamma": g, "alpha": a} for g in (0.97, 0.992) for a in (0.12, 0.3)],
        ),
        (
            "VWSquareCB",
            VWSquareCBBaseline,
            [{"gamma_scale": gs, "learning_rate": lr} for gs in (10.0, 25.0) for lr in (0.15, 0.35)],
        ),
        (
            "GuardedOfflineLGBM",
            GuardedOfflineLGBMBaseline,
            [{"refit_every": r, "warmup_rows": w} for r in (8, 16) for w in (160, 320)],
        ),
    ):
        best_cfg = dict(grid[0])
        best_val = -float("inf")
        for cand in grid:
            val = _score(cls, cand)
            if val > best_val:
                best_val = val
                best_cfg = dict(cand)
        tuned[name] = best_cfg
    return tuned, n_dev


def _eval_commerce_baseline(
    bl: Any, batches: list[Any], delay: int
) -> tuple[list[float], float]:
    q: deque[tuple[int, Any, FloatArray]] = deque()
    vals: list[float] = []
    tot = 0.0
    for step, batch in enumerate(batches):
        acts, props = bl.select_actions(batch.X, valid_mask=batch.valid_mask)
        rews = batch.realized_rewards[np.arange(batch.batch_size), acts]
        b_tot = float(np.sum(rews))
        vals.append(b_tot)
        tot += b_tot
        q.append((step, (batch.X, acts, props), rews))
        while q and (step - q[0][0]) >= delay:
            _, (bx, ba, bp), br = q.popleft()
            bl.update(bx, ba, br, bp)
    while q:
        _, (bx, ba, bp), br = q.popleft()
        bl.update(bx, ba, br, bp)
    return vals, tot


def tune_zozo_baselines_prefix(
    bench: LoggedBanditOPEBenchmark,
    seed: int = 0,
    delay_batches: int = 0,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Tune baselines strictly on `bench.batches[:bench.n_dev_prefix_batches]`."""
    n_dev = max(1, min(len(bench.batches), int(bench.n_dev_prefix_batches)))
    prefix = bench.batches[: min(n_dev, 120)]
    d = prefix[0].X.shape[1]

    def _score_logged(bl_cls: type[Any], kwargs: dict[str, Any]) -> float:
        bl = bl_cls(bench.num_arms, d, seed=seed, **kwargs)
        q: deque[tuple[int, Any]] = deque()
        vals: list[float] = []
        for step, batch in enumerate(prefix):
            acts, _ = bl.select_actions(batch.X, valid_mask=batch.valid_mask)
            pi_eval = np.zeros((batch.batch_size, bench.num_arms), dtype=np.float64)
            pi_eval[np.arange(batch.batch_size), acts] = 1.0
            q_hat = np.zeros((batch.batch_size, bench.num_arms), dtype=np.float64)
            vals.append(
                switch_dr_estimate(
                    pi_eval, q_hat, batch.actions, batch.rewards, batch.propensities
                ).value
            )
            q.append((step, batch))
            while q and (step - q[0][0]) >= delay_batches:
                _, db = q.popleft()
                bl.update(db.X, db.actions, db.rewards, db.propensities)
        return float(np.mean(vals)) if vals else 0.0

    tuned: dict[str, dict[str, Any]] = {}
    for name, cls, grid in (
        (
            "DLinUCB",
            DLinUCBBaseline,
            [{"gamma": g, "alpha": a} for g in (0.98, 0.995) for a in (0.1, 0.3)],
        ),
        (
            "DelayDLinUCB",
            DelayAdjustedDLinUCBBaseline,
            [{"gamma": g, "alpha": a} for g in (0.98, 0.995) for a in (0.1, 0.3)],
        ),
        (
            "VWSquareCB",
            VWSquareCBBaseline,
            [{"gamma_scale": gs, "learning_rate": lr} for gs in (15.0, 40.0) for lr in (0.15, 0.35)],
        ),
        (
            "DiscountedLinTS",
            DiscountedLinTSBaseline,
            [{"gamma": g, "v_scale": v} for g in (0.98, 0.995) for v in (0.1, 0.25)],
        ),
    ):
        best_cfg = dict(grid[0])
        best_val = -float("inf")
        for cand in grid:
            v = _score_logged(cls, cand)
            if v > best_val:
                best_val = v
                best_cfg = dict(cand)
        tuned[name] = best_cfg
    return tuned, n_dev


def _make_supervised_stream(stream_key: str, seed: int, max_rows: int | None) -> Any:
    k = stream_key.lower()
    if k == "elec2":
        return load_elec2_stream(max_rows=max_rows)
    if k.startswith("insects"):
        var = k.replace("insects_", "") if "_" in k else "abrupt_balanced"
        if var == "reoccurring":
            var = "incremental_reoccurring_balanced"
        return load_insects_stream(variant=var, max_rows=max_rows)
    return generate_controlled_chaos_stream(scenario=k, seed=seed)


def _eval_theseus_engine_supervised(stream: Any, seed: int) -> RunMetrics:
    eng = TheseusEngine(
        AdaptiveConfig.for_research(num_arms=stream.task_spec.num_outputs, seed=seed)
    )
    task_t = "classification" if stream.task_spec.is_classification else "regression"
    q: deque[tuple[int, Any, Any]] = deque()
    losses: list[float] = []
    accs: list[float] = []
    lat: list[float] = []
    for step, batch in enumerate(stream.batches):
        pkt = eng.predict_supervised(batch.X, task_type=task_t, t_decision=step)
        lat.append(pkt.hot_ms)
        if batch.y is not None:
            y_int = np.asarray(batch.y, dtype=np.int64)
            if stream.task_spec.is_classification:
                p_c = np.clip(pkt.probs[np.arange(batch.batch_size), y_int], 1e-12, 1.0)
                losses.append(float(-np.mean(np.log(p_c))))
                accs.append(float(np.mean(np.argmax(pkt.probs, axis=1) == y_int)))
            else:
                losses.append(float(np.mean((pkt.pred_full - batch.y.reshape(batch.batch_size, -1)) ** 2)))
            q.append((step, pkt, batch.y))
        while q and (step - q[0][0]) >= stream.label_delay_batches:
            _, dp, dy = q.popleft()
            eng.observe_supervised(dp, dy, task_type=task_t)
    while q:
        _, dp, dy = q.popleft()
        eng.observe_supervised(dp, dy, task_type=task_t)
    l_arr = np.asarray(losses, dtype=np.float64)
    cp = stream.changepoint_steps[0] if stream.changepoint_steps else len(l_arr) // 2
    return RunMetrics(
        method="TheseusEngine",
        stream=stream.name,
        seed=seed,
        mean_loss=float(np.mean(l_arr)),
        mean_acc=float(np.mean(accs)) if accs else 0.0,
        post_shift_loss=float(np.mean(l_arr[cp:])) if len(l_arr) > cp else float(np.mean(l_arr)),
        recovery_batches=compute_post_shift_recovery(l_arr, stream.changepoint_steps, stream.oracle_losses),
        mean_hot_ms=float(np.mean(lat)) if lat else 0.0,
    )


def run_supervised_suite(
    streams: list[str],
    seeds: int = 20,
    workers: int = 1,
    ablations: bool = False,
    tune_baselines: bool = False,
    max_rows: int | None = 25000,
    base_cfg: TheseusConfig | None = None,
    baselines: list[str] | None = None,
    output: Path | None = None,
) -> dict[str, Any]:
    _ = workers
    bl_names = (
        baselines
        if baselines is not None
        else ["Stationary", "LastLabel", "ARF", "HAT", "LearnPPNSE", "RCD", "MTGBDT"]
    )
    bl_map: dict[str, type[Any]] = {
        "Stationary": StationaryBaseline,
        "LastLabel": LastLabelBaseline,
        "ARF": ARFBaseline,
        "HAT": HATBaseline,
        "LearnPPNSE": LearnPPNSEBaseline,
        "RCD": RCDBaseline,
        "MTGBDT": MultiTimescaleGBDTBaseline,
    }
    results: dict[str, list[dict[str, Any]]] = {}
    for s_key in streams:
        tuned_sup: dict[str, dict[str, Any]] = {}
        if tune_baselines:
            dev_s = _make_supervised_stream(s_key, seed=100, max_rows=max_rows)
            n_dev = max(2, min(len(dev_s.batches) - 1, int(0.25 * len(dev_s.batches))))
            dev_b = dev_s.batches[:n_dev]
            sup_grids: tuple[tuple[str, type[Any], list[dict[str, Any]]], ...] = (
                ("LearnPPNSE", LearnPPNSEBaseline, [{"a": 0.5, "b": 5.0}, {"a": 0.3, "b": 3.0}]),
                ("RCD", RCDBaseline, [{"max_pool": 8}, {"max_pool": 16}]),
                ("MTGBDT", MultiTimescaleGBDTBaseline, [{"window_size": 600, "decay_rate": 0.004}, {"window_size": 1200, "decay_rate": 0.002}]),
            )
            for b_name, cls, grid in sup_grids:
                if b_name not in bl_names:
                    continue
                best_c = dict(grid[0])
                best_l = float("inf")
                for cand in grid:
                    bl = cls(dev_s.task_spec, seed=100, **cand)
                    _, bl_l = bl.run_stream(dev_b, label_delay_batches=dev_s.label_delay_batches)
                    m_l = float(np.mean(bl_l))
                    if m_l < best_l:
                        best_l = m_l
                        best_c = dict(cand)
                tuned_sup[b_name] = best_c

        rows_out: list[dict[str, Any]] = []
        n_seeds = 1 if _is_real_stream_key(s_key) else max(1, int(seeds))
        for seed in range(n_seeds):
            stream = _make_supervised_stream(s_key, seed, max_rows)
            cp = stream.changepoint_steps[0] if stream.changepoint_steps else len(stream.batches) // 2
            cfg = base_cfg if base_cfg is not None else TheseusConfig(seed=seed, min_era_size=80)
            loop = TheseusLoop(stream.task_spec, config=cfg)
            recs = loop.run_stream(
                stream.batches, label_delay_batches=stream.label_delay_batches
            )
            losses = np.array([r.loss for r in recs], dtype=np.float64)
            accs = [r.accuracy for r in recs if r.accuracy is not None]
            rows_out.append(
                asdict(
                    RunMetrics(
                        method="TheseusLoop",
                        stream=s_key,
                        seed=seed,
                        mean_loss=float(np.mean(losses)),
                        mean_acc=float(np.mean(accs)) if accs else 0.0,
                        post_shift_loss=float(np.mean(losses[cp:])) if len(losses) > cp else float(np.mean(losses)),
                        recovery_batches=compute_post_shift_recovery(
                            losses, stream.changepoint_steps, stream.oracle_losses
                        ),
                        mean_hot_ms=float(np.mean([r.hot_latency_ms for r in recs])),
                    )
                )
            )
            eng_m = _eval_theseus_engine_supervised(stream, seed)
            rows_out.append(asdict(eng_m))

            if ablations:
                for ab_name, overrides in (
                    ("Theseus_NoRegime", {"use_regime_pool": False}),
                    ("Theseus_NoResidual", {"use_residual": False}),
                    ("Theseus_NoFirewall", {"use_firewall": False}),
                ):
                    ab_cfg = TheseusConfig(seed=seed, min_era_size=cfg.min_era_size, **overrides)
                    ab_recs = TheseusLoop(stream.task_spec, config=ab_cfg).run_stream(
                        stream.batches, label_delay_batches=stream.label_delay_batches
                    )
                    ab_l = np.array([r.loss for r in ab_recs], dtype=np.float64)
                    ab_a = [r.accuracy for r in ab_recs if r.accuracy is not None]
                    rows_out.append(
                        asdict(
                            RunMetrics(
                                method=ab_name,
                                stream=s_key,
                                seed=seed,
                                mean_loss=float(np.mean(ab_l)),
                                mean_acc=float(np.mean(ab_a)) if ab_a else 0.0,
                                post_shift_loss=float(np.mean(ab_l[cp:])) if len(ab_l) > cp else float(np.mean(ab_l)),
                                recovery_batches=compute_post_shift_recovery(
                                    ab_l, stream.changepoint_steps, stream.oracle_losses
                                ),
                                mean_hot_ms=float(np.mean([r.hot_latency_ms for r in ab_recs])),
                            )
                        )
                    )

            for b_name in bl_names:
                if b_name not in bl_map:
                    continue
                extra = tuned_sup.get(b_name, {})
                bl = bl_map[b_name](stream.task_spec, seed=seed, **extra)
                t0 = time.perf_counter()
                probs, b_losses = bl.run_stream(stream.batches, label_delay_batches=stream.label_delay_batches)
                bl_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(stream.batches), 1)
                y_all = np.concatenate([b.y for b in stream.batches if b.y is not None])
                acc = float(np.mean(np.argmax(probs, axis=1) == y_all)) if stream.task_spec.is_classification else 0.0
                rows_out.append(
                    asdict(
                        RunMetrics(
                            method=b_name,
                            stream=s_key,
                            seed=seed,
                            mean_loss=float(np.mean(b_losses)),
                            mean_acc=acc,
                            post_shift_loss=float(np.mean(b_losses[cp:])) if len(b_losses) > cp else float(np.mean(b_losses)),
                            recovery_batches=compute_post_shift_recovery(
                                b_losses, stream.changepoint_steps, stream.oracle_losses
                            ),
                            mean_hot_ms=bl_ms,
                        )
                    )
                )
        results[s_key] = rows_out
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, indent=2))
    return results


def _eval_engine_bandit(
    bench: Any,
    cfg: AdaptiveConfig,
    method_name: str,
    stream_key: str,
    seed: int,
    eval_start: int = 0,
) -> BanditRunMetrics:
    eng = TheseusEngine(cfg)
    q: deque[tuple[int, Any, FloatArray]] = deque()
    regrets: list[float] = []
    rews_l: list[float] = []
    hot_ms: list[float] = []
    for step, batch in enumerate(bench.batches):
        pkt = eng.select_actions(batch.X, t_decision=step)
        idx = np.arange(batch.batch_size)
        exp_r = batch.expected_rewards[idx, pkt.actions]
        real_r = batch.realized_rewards[idx, pkt.actions]
        if step >= eval_start:
            regrets.append(float(np.mean(batch.optimal_rewards - exp_r)))
            rews_l.append(float(np.mean(real_r)))
            hot_ms.append(pkt.hot_ms)
        q.append((step, pkt, real_r))
        while q and (step - q[0][0]) >= bench.label_delay_batches:
            _, dp, dr = q.popleft()
            eng.observe_feedback(dp, dr)
    while q:
        _, dp, dr = q.popleft()
        eng.observe_feedback(dp, dr)
    r_arr = np.asarray(regrets, dtype=np.float64)
    cp = max(0, (bench.changepoint_steps[0] - eval_start)) if bench.changepoint_steps else len(r_arr) // 2
    return BanditRunMetrics(
        method=method_name,
        stream=stream_key,
        seed=seed,
        mean_regret=float(np.mean(r_arr)) if len(r_arr) else 0.0,
        cum_regret=float(np.sum(r_arr)),
        mean_reward=float(np.mean(rews_l)) if rews_l else 0.0,
        post_shift_regret=float(np.mean(r_arr[cp:])) if len(r_arr) > cp else float(np.mean(r_arr)),
        recovery_batches=compute_post_shift_recovery(r_arr, [c - eval_start for c in bench.changepoint_steps if c >= eval_start]),
        mean_hot_ms=float(np.mean(hot_ms)) if hot_ms else 0.0,
    )


def run_bandit_suite(
    streams: list[str],
    seeds: int = 20,
    workers: int = 1,
    ablations: bool = False,
    tune_baselines: bool = True,
    max_rows: int | None = 25000,
    base_cfg: TheseusConfig | None = None,
    baselines: list[str] | None = None,
    output: Path | None = None,
) -> dict[str, Any]:
    _ = workers
    bl_names = (
        baselines
        if baselines is not None
        else [
            "LinUCB",
            "DLinUCB",
            "SWLinUCB",
            "EXP3S",
            "CorralMW",
            "MASTER",
            "VWSquareCB",
            "DelayDLinUCB",
            "DiscountedLinTS",
            "NeuralLinearTS",
            "GuardedCatBoost",
            "RiverARF",
            "DRLearner",
        ]
    )
    bl_map: dict[str, type[Any]] = {
        "LinUCB": LinUCBBaseline,
        "DLinUCB": DLinUCBBaseline,
        "SWLinUCB": SWLinUCBBaseline,
        "EXP3S": EXP3SBaseline,
        "CorralMW": CorralMultiWindowBaseline,
        "MASTER": MASTERBaseline,
        "VWSquareCB": VWSquareCBBaseline,
        "DelayDLinUCB": DelayAdjustedDLinUCBBaseline,
        "DiscountedLinTS": DiscountedLinTSBaseline,
        "NeuralLinearTS": NeuralLinearTSBaseline,
        "GuardedCatBoost": GuardedCatBoostBanditBaseline,
        "RiverARF": RiverARFOnlineBaseline,
        "DRLearner": DRLearnerUpliftBaseline,
    }
    results: dict[str, list[dict[str, Any]]] = {}
    for s_key in streams:
        is_real = _is_real_stream_key(s_key)
        tuned, n_dev = tune_bandit_baselines_dev(s_key, max_rows=max_rows or 25000) if tune_baselines else ({}, 0)
        eval_start = n_dev if (is_real and tune_baselines) else 0
        n_seeds = 1 if is_real else max(1, int(seeds))
        rows_out: list[dict[str, Any]] = []
        for seed in range(n_seeds):
            bench = make_bandit_benchmark(s_key, seed=seed, max_rows=max_rows)
            d = bench.batches[0].X.shape[1]

            # Unified engine (v5 research defaults)
            rows_out.append(
                asdict(
                    _eval_engine_bandit(
                        bench,
                        AdaptiveConfig.for_research(bench.num_arms, seed=seed),
                        "TheseusEngine",
                        s_key,
                        seed,
                        eval_start=eval_start,
                    )
                )
            )
            if ablations:
                for ab_name, overrides in (
                    ("Theseus_Ridge", {"backbone_type": "ridge"}),
                    ("Theseus_NoPending", {"use_pending_hallucination": False}),
                    ("Theseus_NoDOF", {"use_dof_halflife": False}),
                    ("Theseus_NoOOS", {"use_oos_lev_ucb": False}),
                    ("Theseus_NoLogit", {"bandit_sparse_binary_logit": False}),
                ):
                    rows_out.append(
                        asdict(
                            _eval_engine_bandit(
                                bench,
                                AdaptiveConfig.for_research(bench.num_arms, seed=seed, **overrides),
                                ab_name,
                                s_key,
                                seed,
                                eval_start=eval_start,
                            )
                        )
                    )

            # Phase 1B BanditLoop
            cfg = base_cfg if base_cfg is not None else TheseusConfig(seed=seed)
            loop = TheseusBanditLoop(bench.num_arms, config=cfg)
            q: deque[tuple[int, BanditDecisionPacket, FloatArray]] = deque()
            regrets: list[float] = []
            rews_l: list[float] = []
            hot_ms: list[float] = []
            for step, batch in enumerate(bench.batches):
                pkt = loop.select_actions(batch.X, t_decision=step)
                idx = np.arange(batch.batch_size)
                exp_r = batch.expected_rewards[idx, pkt.actions]
                real_r = batch.realized_rewards[idx, pkt.actions]
                if step >= eval_start:
                    regrets.append(float(np.mean(batch.optimal_rewards - exp_r)))
                    rews_l.append(float(np.mean(real_r)))
                    hot_ms.append(pkt.hot_ms)
                q.append((step, pkt, real_r))
                while q and (step - q[0][0]) >= bench.label_delay_batches:
                    _, dp, dr = q.popleft()
                    loop.observe_feedback(dp, dr)
            loop.flush_pending()
            r_arr = np.asarray(regrets, dtype=np.float64)
            cp = max(0, (bench.changepoint_steps[0] - eval_start)) if bench.changepoint_steps else len(r_arr) // 2
            rows_out.append(
                asdict(
                    BanditRunMetrics(
                        method="TheseusBandit",
                        stream=s_key,
                        seed=seed,
                        mean_regret=float(np.mean(r_arr)) if len(r_arr) else 0.0,
                        cum_regret=float(np.sum(r_arr)),
                        mean_reward=float(np.mean(rews_l)) if rews_l else 0.0,
                        post_shift_regret=float(np.mean(r_arr[cp:])) if len(r_arr) > cp else float(np.mean(r_arr)),
                        recovery_batches=compute_post_shift_recovery(
                            r_arr, [c - eval_start for c in bench.changepoint_steps if c >= eval_start]
                        ),
                        mean_hot_ms=float(np.mean(hot_ms)) if hot_ms else 0.0,
                    )
                )
            )
            for b_name in bl_names:
                if b_name not in bl_map:
                    continue
                extra = tuned.get(b_name, {})
                bl = bl_map[b_name](bench.num_arms, d, seed=seed, **extra)
                t0 = time.perf_counter()
                b_reg, b_rew = bl.run_benchmark(bench.batches, label_delay_batches=bench.label_delay_batches)
                bl_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(bench.batches), 1)
                b_reg_ev = b_reg[eval_start:]
                b_rew_ev = b_rew[eval_start:]
                rows_out.append(
                    asdict(
                        BanditRunMetrics(
                            method=b_name,
                            stream=s_key,
                            seed=seed,
                            mean_regret=float(np.mean(b_reg_ev)) if len(b_reg_ev) else 0.0,
                            cum_regret=float(np.sum(b_reg_ev)),
                            mean_reward=float(np.mean(b_rew_ev)) if len(b_rew_ev) else 0.0,
                            post_shift_regret=float(np.mean(b_reg_ev[cp:])) if len(b_reg_ev) > cp else float(np.mean(b_reg_ev)),
                            recovery_batches=compute_post_shift_recovery(
                                b_reg_ev, [c - eval_start for c in bench.changepoint_steps if c >= eval_start]
                            ),
                            mean_hot_ms=bl_ms,
                        )
                    )
                )
        results[s_key] = rows_out
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, indent=2))
    return results


def _run_commerce_agent(
    agent: Any,
    batches: list[Any],
    delay: int,
    is_theseus: bool,
) -> tuple[float, list[float], int, float, float, list[Any], list[float], list[bool]]:
    q: deque[tuple[int, Any, FloatArray]] = deque()
    total_val = 0.0
    batch_vals: list[float] = []
    batch_regs: list[float] = []
    peak_flags: list[bool] = []
    violations = 0
    hot_ms_l: list[float] = []
    delay_confs: list[float] = []
    expls: list[Any] = []
    for step, batch in enumerate(batches):
        if is_theseus:
            pkt = agent.select_actions(
                batch.X, t_decision=step, explain=(step == len(batches) - 1), valid_mask=batch.valid_mask
            )
            acts = pkt.actions
            hot_ms_l.append(pkt.hot_ms)
            delay_confs.append(agent.delay_confidence)
            if pkt.explanations:
                expls.extend(pkt.explanations[:2])
            payload: Any = pkt
        else:
            acts, props = agent.select_actions(batch.X, valid_mask=batch.valid_mask)
            payload = (batch.X, acts, props)
        violations += int(np.sum(~batch.valid_mask[np.arange(batch.batch_size), acts]))
        idx = np.arange(batch.batch_size)
        rews = batch.realized_rewards[idx, acts]
        exp_r = batch.expected_rewards[idx, acts]
        b_tot = float(np.sum(rews))
        total_val += b_tot
        batch_vals.append(b_tot)
        batch_regs.append(float(np.mean(batch.optimal_valid_rewards - exp_r)))
        peak_flags.append(bool(batch.is_peak_event))
        q.append((step, payload, rews))
        while q and (step - q[0][0]) >= delay:
            _, p_d, r_d = q.popleft()
            if is_theseus:
                agent.observe_feedback(p_d, r_d)
            else:
                agent.update(p_d[0], p_d[1], r_d, p_d[2])
    while q:
        _, p_d, r_d = q.popleft()
        if is_theseus:
            agent.observe_feedback(p_d, r_d)
        else:
            agent.update(p_d[0], p_d[1], r_d, p_d[2])
    return (
        total_val,
        batch_vals,
        violations,
        float(np.mean(hot_ms_l)) if hot_ms_l else 0.0,
        float(np.mean(delay_confs)) if delay_confs else 1.0,
        expls,
        batch_regs,
        peak_flags,
    )


def run_prod_suite(
    benchmarks: list[str] | None = None,
    seeds: int = 3,
    include_ablations: bool = True,
    include_zozo: bool = True,
    full_zozo: bool = False,
    output_json: Path | None = None,
    output_md: Path | None = None,
) -> list[MerchantROISummary]:
    b_keys = (
        benchmarks
        if benchmarks is not None
        else [
            "shopify_offer",
            "stripe_payment",
            "uci_online_retail",
            "uci_online_shoppers",
            "uci_credit_default",
            "smb_low_volume",
            "ad_routing",
        ]
    )
    summaries: list[MerchantROISummary] = []
    for b_key in b_keys:
        tuned, _ = tune_prod_baselines_dev(b_key)
        method_vals: dict[str, list[float]] = {
            "theseus": [],
            "static_rules": [],
            "static_ml": [],
            "rolling_ml": [],
            "online_linear": [],
            "vw_cb": [],
        }
        if include_ablations:
            method_vals["theseus_no_firewall"] = []
            method_vals["theseus_no_residual"] = []
        all_deltas: list[FloatArray] = []
        tot_viol = 0
        hot_l: list[float] = []
        dconf_l: list[float] = []
        sample_expls: list[Any] = []
        peak_recs: dict[str, list[float]] = {"theseus": [], "static_ml": [], "online_linear": []}
        unit_label = "$"
        bench_name = b_key

        n_seeds = 1 if _is_real_stream_key(b_key) else max(1, int(seeds))
        for seed in range(n_seeds):
            bench = make_commerce_benchmark(b_key, seed=seed)
            unit_label = bench.unit_label
            bench_name = bench.name
            d = bench.batches[0].X.shape[1]
            cf = BusinessGuardrailFilter(bench.guardrail_mask_fn, reason=bench.guardrail_reason)
            cfg_fn = (
                AdaptiveConfig.for_sparse_ctr
                if b_key == "ad_routing"
                else AdaptiveConfig.for_bounded_margin
            )
            eng = TheseusEngine(
                cfg_fn(
                    num_arms=bench.num_arms,
                    feature_names=bench.feature_names,
                    arm_names=bench.arm_names,
                    seed=seed,
                ),
                constraint_filter=cf,
            )
            v_th, bv_th, viol, hm, dc, expls, regs_th, pflags = _run_commerce_agent(
                eng, bench.batches, bench.delay_batches, True
            )
            method_vals["theseus"].append(v_th)
            tot_viol += viol
            hot_l.append(hm)
            dconf_l.append(dc)
            pr_th = compute_peak_recovery(regs_th, pflags)
            if pr_th is not None:
                peak_recs["theseus"].append(pr_th)
            if not sample_expls and expls:
                sample_expls = expls

            rules_bv = [
                float(np.sum(b.realized_rewards[np.arange(b.batch_size), b.baseline_actions]))
                for b in bench.batches
            ]
            method_vals["static_rules"].append(float(sum(rules_bv)))
            all_deltas.append(np.asarray(bv_th, dtype=np.float64) - np.asarray(rules_bv, dtype=np.float64))

            if include_ablations:
                for ab_key, ab_over in (
                    ("theseus_no_firewall", {"use_firewall": False}),
                    ("theseus_no_residual", {"use_online_residual": False}),
                ):
                    eng_ab = TheseusEngine(
                        cfg_fn(
                            num_arms=bench.num_arms,
                            feature_names=bench.feature_names,
                            arm_names=bench.arm_names,
                            seed=seed,
                            **ab_over,
                        ),
                        constraint_filter=cf,
                    )
                    v_ab, _, _, _, _, _, _, _ = _run_commerce_agent(
                        eng_ab, bench.batches, bench.delay_batches, True
                    )
                    method_vals[ab_key].append(v_ab)

            for key, bl in (
                ("static_ml", GuardedOfflineLGBMBaseline(bench.num_arms, d, seed=seed, **tuned.get("GuardedOfflineLGBM", {}))),
                ("rolling_ml", GuardedDLinUCBBaseline(bench.num_arms, d, seed=seed, **tuned.get("GuardedDLinUCB", {}))),
                ("online_linear", DelayAdjustedDLinUCBBaseline(bench.num_arms, d, seed=seed, **tuned.get("DelayDLinUCB", {}))),
                ("vw_cb", VWSquareCBBaseline(bench.num_arms, d, seed=seed, **tuned.get("VWSquareCB", {}))),
            ):
                v_b, _, viol_b, _, _, _, regs_b, pf_b = _run_commerce_agent(
                    bl, bench.batches, bench.delay_batches, False
                )
                method_vals[key].append(v_b)
                tot_viol += viol_b
                if key in peak_recs:
                    pr_b = compute_peak_recovery(regs_b, pf_b)
                    if pr_b is not None:
                        peak_recs[key].append(pr_b)

        summaries.append(
            compute_merchant_roi_summary(
                benchmark_name=bench_name,
                unit_label=unit_label,
                method_seed_values=method_vals,
                peak_fdr_by_method={k: (float(np.mean(v)) if v else None) for k, v in peak_recs.items()},
                guardrail_violations=tot_viol,
                mean_hot_ms=float(np.mean(hot_l)) if hot_l else 0.0,
                mean_delay_confidence=float(np.mean(dconf_l)) if dconf_l else 1.0,
                batch_lift_vs_rules=np.vstack(all_deltas) if all_deltas else None,
                sample_explanations=sample_expls,
                sota_values={
                    k: float(np.mean(v))
                    for k, v in method_vals.items()
                    if k in ("vw_cb", "theseus_no_firewall", "theseus_no_residual") and v
                }
                or None,
            )
        )

    if include_zozo:
        z_res = run_zozo_ope_suite(full=full_zozo, seed=0)
        z_methods = z_res["methods"]
        z_vals = {
            "theseus": [float(z_methods["theseus"]["switch_dr"])],
            "static_rules": [float(z_res["logging_ctr"])],
            "static_ml": [float(z_methods["GuardedOfflineLGBM"]["switch_dr"])],
            "rolling_ml": [float(z_methods["DLinUCB"]["switch_dr"])],
            "online_linear": [float(z_methods["DelayDLinUCB"]["switch_dr"])],
            "vw_cb": [float(z_methods["VWSquareCB"]["switch_dr"])],
        }
        summaries.append(
            compute_merchant_roi_summary(
                benchmark_name=str(z_res["benchmark"]),
                unit_label="CTR ",
                method_seed_values=z_vals,
                peak_fdr_by_method={},
                guardrail_violations=0,
                mean_hot_ms=float(z_methods["theseus"]["mean_hot_ms"]),
                mean_delay_confidence=1.0,
                sota_values={"vw_cb": float(np.mean(z_vals["vw_cb"]))},
            )
        )

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps([asdict(s) for s in summaries], indent=2, default=str))
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(render_merchant_report_md(summaries))
    return summaries


def run_screen_d1(
    syn_seeds: int = 10,
    rw_seeds: int = 5,
    workers: int = 6,
) -> dict[str, Any]:
    _ = (rw_seeds, workers)
    streams = ["abrupt_recurring", "delayed_recurring", "elec2", "insects_abrupt_balanced", "bike_sharing"]
    variants: list[tuple[str, dict[str, Any]]] = [
        ("Base-Ridge", {"backbone_type": "ridge", "use_pending_hallucination": False, "use_dof_halflife": False, "use_oos_lev_ucb": False, "bandit_sparse_binary_logit": False}),
        ("+PendingGram", {"backbone_type": "ridge", "use_pending_hallucination": True, "use_dof_halflife": False, "use_oos_lev_ucb": False, "bandit_sparse_binary_logit": False}),
        ("+DOF", {"backbone_type": "ridge", "use_pending_hallucination": False, "use_dof_halflife": True, "use_oos_lev_ucb": False, "bandit_sparse_binary_logit": False}),
        ("+OOSLev", {"backbone_type": "ridge", "use_pending_hallucination": False, "use_dof_halflife": False, "use_oos_lev_ucb": True, "bandit_sparse_binary_logit": False}),
        ("+IRLSLogit", {"backbone_type": "ridge", "use_pending_hallucination": False, "use_dof_halflife": False, "use_oos_lev_ucb": False, "bandit_sparse_binary_logit": True}),
        ("+AutoCV(Leaf)", {"backbone_type": "auto", "auto_allow_leaf_embeddings": True}),
        ("+IMM", {"backbone_type": "auto", "use_imm_bank": True}),
        ("+Immune", {"backbone_type": "auto", "use_immune_memory": True}),
    ]
    out: dict[str, Any] = {}
    for s_key in streams:
        n_s = 1 if _is_real_stream_key(s_key) else max(1, int(syn_seeds))
        per_var: dict[str, list[float]] = {v[0]: [] for v in variants}
        per_ms: dict[str, list[float]] = {v[0]: [] for v in variants}
        for seed in range(n_s):
            bm = make_bandit_benchmark(s_key, seed=seed)
            for v_name, ov in variants:
                m = _eval_engine_bandit(bm, AdaptiveConfig.for_research(bm.num_arms, seed=seed, **ov), v_name, s_key, seed)
                per_var[v_name].append(m.mean_regret)
                per_ms[v_name].append(m.mean_hot_ms)
        base_r = np.asarray(per_var["Base-Ridge"], dtype=np.float64)
        out[s_key] = {
            v_name: {
                "mean_regret": float(np.mean(per_var[v_name])),
                "lift_pct": float(100.0 * (np.mean(base_r) - np.mean(per_var[v_name])) / max(float(np.mean(base_r)), 1e-9)),
                "p_vs_base": exact_sign_permutation_p(base_r - np.asarray(per_var[v_name], dtype=np.float64)),
                "mean_hot_ms": float(np.mean(per_ms[v_name])),
            }
            for v_name, _ in variants
        }
    return out


def run_sota_suite(
    syn_seeds: int = 10,
    rw_seeds: int = 5,
    workers: int = 6,
    max_rows: int = 25000,
) -> dict[str, Any]:
    _ = (rw_seeds, workers)
    streams = [
        "abrupt_recurring",
        "delayed_recurring",
        "elec2",
        "insects_abrupt_balanced",
        "insects_reoccurring",
        "bike_sharing",
    ]
    raw = run_bandit_suite(
        streams,
        seeds=syn_seeds,
        ablations=False,
        tune_baselines=True,
        max_rows=max_rows,
        baselines=[
            "DLinUCB",
            "MASTER",
            "VWSquareCB",
            "DelayDLinUCB",
            "DiscountedLinTS",
            "NeuralLinearTS",
            "GuardedCatBoost",
            "RiverARF",
            "DRLearner",
        ],
    )
    summary: dict[str, Any] = {}
    for s_key, rows in raw.items():
        by_m: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_m.setdefault(r["method"], []).append(r)
        th_regs = np.asarray([r["mean_regret"] for r in by_m["TheseusEngine"]], dtype=np.float64)
        summary[s_key] = {
            m: {
                "mean_regret": float(np.mean([r["mean_regret"] for r in m_rows])),
                "std_regret": float(np.std([r["mean_regret"] for r in m_rows])),
                "post_shift_regret": float(np.mean([r["post_shift_regret"] for r in m_rows])),
                "mean_hot_ms": float(np.mean([r["mean_hot_ms"] for r in m_rows])),
                "p_vs_theseus": exact_sign_permutation_p(
                    np.asarray([r["mean_regret"] for r in m_rows], dtype=np.float64) - th_regs
                )
                if len(m_rows) == len(th_regs) and m != "TheseusEngine"
                else None,
            }
            for m, m_rows in by_m.items()
        }
    return summary


def run_ablate_d2(
    syn_seeds: int = 10,
    rw_seeds: int = 5,
    workers: int = 6,
) -> dict[str, Any]:
    _ = (rw_seeds, workers)
    streams = ["abrupt_recurring", "delayed_recurring", "elec2", "insects_abrupt_balanced", "bike_sharing"]
    return run_bandit_suite(
        streams,
        seeds=syn_seeds,
        ablations=True,
        tune_baselines=False,
        baselines=["DLinUCB"],
    )


def run_mdp_suite(
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    horizon: int = 1600,
    theseus_configs: dict[str, AdaptiveConfig] | None = None,
) -> list[MDPBenchmarkResult]:
    results: list[MDPBenchmarkResult] = []
    for seed in seeds:
        env = SeasonalInventoryPricingMDP(seed=seed, horizon=horizon)
        cfgs = (
            theseus_configs
            if theseus_configs is not None
            else {"THESEUS-Q": AdaptiveConfig.for_research(env.num_arms, seed=seed)}
        )
        for m_name, cfg in cfgs.items():
            s = env.reset()
            agent = TheseusMDPQAgent(env.num_arms, config=cfg, seed=seed)
            rews: list[float] = []
            t_ms: list[float] = []
            for _ in range(horizon):
                t0 = time.perf_counter()
                a, _ = agent.select_action(s)
                t_ms.append((time.perf_counter() - t0) * 1000.0)
                res = env.step(a)
                agent.observe_transition(s, a, res.reward, res.next_state)
                rews.append(res.reward)
                s = res.next_state
            agent.flush()
            results.append(
                MDPBenchmarkResult(
                    method=m_name,
                    seed=seed,
                    mean_reward=float(np.mean(rews)),
                    post_shift_reward=float(np.mean(rews[horizon // 2 :])),
                    total_reward=float(np.sum(rews)),
                    mean_hot_ms=float(np.mean(t_ms)),
                )
            )
        for b_name, bl_cls in (
            ("FittedQ", FittedQBaseline),
            ("RollingQ", RollingQBaseline),
            ("DiscountedSARSA", DiscountedSARSABaseline),
        ):
            s = env.reset()
            bl = bl_cls(env.num_arms, env.state_dim, seed=seed)
            rews_b: list[float] = []
            t_b: list[float] = []
            for _ in range(horizon):
                t0 = time.perf_counter()
                a = bl.select_action(s)
                t_b.append((time.perf_counter() - t0) * 1000.0)
                res = env.step(a)
                if isinstance(bl, DiscountedSARSABaseline):
                    na = bl.select_action(res.next_state)
                    bl.observe_transition(s, a, res.reward, res.next_state, na)
                else:
                    bl.observe_transition(s, a, res.reward, res.next_state)
                rews_b.append(res.reward)
                s = res.next_state
            results.append(
                MDPBenchmarkResult(
                    method=b_name,
                    seed=seed,
                    mean_reward=float(np.mean(rews_b)),
                    post_shift_reward=float(np.mean(rews_b[horizon // 2 :])),
                    total_reward=float(np.sum(rews_b)),
                    mean_hot_ms=float(np.mean(t_b)),
                )
            )
    return results


def run_zozo_ope_suite(
    subcampaign: Literal["all", "men", "women"] = "all",
    feature_mode: Literal["compact", "onehot"] = "onehot",
    full: bool = False,
    delay_batches: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    bench = load_zozo_open_bandit_dataset(
        subcampaign=subcampaign, feature_mode=feature_mode, full=full
    )
    tuned, n_dev = tune_zozo_baselines_prefix(bench, seed=seed, delay_batches=delay_batches)
    d = bench.batches[0].X.shape[1]

    q_ref = TheseusEngine(
        AdaptiveConfig(
            num_arms=bench.num_arms,
            backbone_type="ridge",
            use_online_residual=False,
            seed=seed,
        )
    )
    q_ref_list: list[FloatArray] = []
    q_eval_q: deque[tuple[int, Any, IntArray, FloatArray]] = deque()
    for step, batch in enumerate(bench.batches):
        pkt_q = q_ref.select_actions(batch.X, t_decision=step, valid_mask=batch.valid_mask)
        if step >= n_dev:
            q_ref_list.append(pkt_q.pred_base)
        q_eval_q.append((step, pkt_q, batch.actions, batch.rewards))
        while q_eval_q and (step - q_eval_q[0][0]) >= delay_batches:
            _, pq, aq, rq = q_eval_q.popleft()
            q_ref.observe_logged_feedback(pq, aq, rq)
    while q_eval_q:
        _, pq, aq, rq = q_eval_q.popleft()
        q_ref.observe_logged_feedback(pq, aq, rq)
    q_shared = np.vstack(q_ref_list)
    a_shared = np.concatenate([b.actions for b in bench.batches[n_dev:]])
    r_shared = np.concatenate([b.rewards for b in bench.batches[n_dev:]])
    p_shared = np.concatenate([b.propensities for b in bench.batches[n_dev:]])

    def _eval_logged_policy(name: str, agent: Any, is_theseus: bool) -> dict[str, Any]:
        q: deque[tuple[int, Any]] = deque()
        pi_list: list[FloatArray] = []
        lat: list[float] = []
        for step, batch in enumerate(bench.batches):
            t0 = time.perf_counter()
            if agent is None:
                pi_uni = np.full((batch.batch_size, bench.num_arms), 1.0 / float(bench.num_arms), dtype=np.float64)
                if step >= n_dev:
                    pi_list.append(pi_uni)
                lat.append(0.0)
                continue
            if is_theseus:
                pkt = agent.select_actions(batch.X, t_decision=step, valid_mask=batch.valid_mask)
                acts = pkt.actions
                lat.append(pkt.hot_ms)
                payload: Any = (pkt, batch.actions, batch.rewards)
            else:
                acts, _ = agent.select_actions(batch.X, valid_mask=batch.valid_mask)
                lat.append((time.perf_counter() - t0) * 1000.0)
                payload = (batch.X, batch.actions, batch.rewards, batch.propensities)

            if step >= n_dev:
                pi = np.zeros((batch.batch_size, bench.num_arms), dtype=np.float64)
                pi[np.arange(batch.batch_size), acts] = 1.0
                pi_list.append(pi)
            if agent is not None:
                q.append((step, payload))
            while q and (step - q[0][0]) >= delay_batches:
                _, pl = q.popleft()
                assert agent is not None
                if is_theseus:
                    agent.observe_logged_feedback(pl[0], pl[1], pl[2])
                else:
                    agent.update(pl[0], pl[1], pl[2], pl[3])
        while q:
            _, pl = q.popleft()
            assert agent is not None
            if is_theseus:
                agent.observe_logged_feedback(pl[0], pl[1], pl[2])
            else:
                agent.update(pl[0], pl[1], pl[2], pl[3])

        pi_all = np.vstack(pi_list)
        sdr = switch_dr_estimate(pi_all, q_shared, a_shared, r_shared, p_shared)
        dr = dr_estimate(pi_all, q_shared, a_shared, r_shared, p_shared)
        ips = ips_estimate(pi_all, a_shared, r_shared, p_shared)
        return {
            "method": name,
            "switch_dr": sdr.value,
            "switch_dr_se": sdr.se,
            "dr": dr.value,
            "ips": ips.value,
            "ess": sdr.ess,
            "mean_hot_ms": float(np.mean(lat)) if lat else 0.0,
        }

    methods_res: dict[str, Any] = {}
    methods_res["theseus"] = _eval_logged_policy(
        "theseus", TheseusEngine(AdaptiveConfig.for_sparse_ctr(bench.num_arms, seed=seed)), True
    )
    for name, cls in (
        ("DLinUCB", DLinUCBBaseline),
        ("DelayDLinUCB", DelayAdjustedDLinUCBBaseline),
        ("VWSquareCB", VWSquareCBBaseline),
        ("DiscountedLinTS", DiscountedLinTSBaseline),
        ("GuardedOfflineLGBM", GuardedOfflineLGBMBaseline),
    ):
        methods_res[name] = _eval_logged_policy(
            name, cls(bench.num_arms, d, seed=seed, **tuned.get(name, {})), False
        )
    methods_res["UniformLogging"] = _eval_logged_policy("UniformLogging", None, False)
    return {
        "benchmark": bench.name,
        "total_rows": bench.total_rows,
        "logging_ctr": bench.logging_ctr,
        "n_dev_prefix": n_dev,
        "eval_batches": len(bench.batches) - n_dev,
        "tuned": tuned,
        "theseus_switch_dr": methods_res["theseus"]["switch_dr"],
        "theseus_ips": methods_res["theseus"]["ips"],
        "methods": methods_res,
    }


def run_timing_suite(seeds: int = 3) -> dict[str, Any]:
    latencies: dict[str, list[float]] = {
        "TheseusEngine(Auto)": [],
        "TheseusEngine(Ridge)": [],
        "VWSquareCB": [],
        "DelayDLinUCB": [],
        "DiscountedLinTS": [],
        "NeuralLinearTS": [],
        "GuardedCatBoost": [],
        "RiverARF": [],
        "DRLearner": [],
    }
    for seed in range(max(1, int(seeds))):
        bench = make_commerce_benchmark("shopify_offer", seed=seed)
        d = bench.batches[0].X.shape[1]
        for label, cfg in (
            ("TheseusEngine(Auto)", AdaptiveConfig.for_bounded_margin(bench.num_arms, seed=seed)),
            ("TheseusEngine(Ridge)", AdaptiveConfig.for_bounded_margin(bench.num_arms, seed=seed, backbone_type="ridge")),
        ):
            eng = TheseusEngine(cfg)
            for step, b in enumerate(bench.batches[:40]):
                pkt = eng.select_actions(b.X, t_decision=step, valid_mask=b.valid_mask)
                latencies[label].append(pkt.hot_ms)
                eng.observe_feedback(pkt, b.realized_rewards[np.arange(b.batch_size), pkt.actions])
        for label, bl in (
            ("VWSquareCB", VWSquareCBBaseline(bench.num_arms, d, seed=seed)),
            ("DelayDLinUCB", DelayAdjustedDLinUCBBaseline(bench.num_arms, d, seed=seed)),
            ("DiscountedLinTS", DiscountedLinTSBaseline(bench.num_arms, d, seed=seed)),
            ("NeuralLinearTS", NeuralLinearTSBaseline(bench.num_arms, d, seed=seed)),
            ("GuardedCatBoost", GuardedCatBoostBanditBaseline(bench.num_arms, d, seed=seed)),
            ("RiverARF", RiverARFOnlineBaseline(bench.num_arms, d, seed=seed)),
            ("DRLearner", DRLearnerUpliftBaseline(bench.num_arms, d, seed=seed)),
        ):
            for b in bench.batches[:40]:
                t0 = time.perf_counter()
                acts, props = bl.select_actions(b.X, valid_mask=b.valid_mask)
                latencies[label].append((time.perf_counter() - t0) * 1000.0)
                bl.update(b.X, acts, b.realized_rewards[np.arange(b.batch_size), acts], props)
    return {
        k: {
            "mean_hot_ms": float(np.mean(v)),
            "p95_hot_ms": float(np.percentile(v, 95)),
        }
        for k, v in latencies.items()
    }


def run_elec2_delay_sweep(
    delays: list[int] | None = None,
    seeds: int = 3,
    max_rows: int = 25000,
) -> dict[str, Any]:
    _ = seeds
    ds = delays if delays is not None else [0, 1, 4, 12, 24]
    base_bm = make_bandit_benchmark("elec2", seed=0, max_rows=max_rows)
    out: dict[str, Any] = {}
    for d_delay in ds:
        bm = type(base_bm)(
            name=base_bm.name,
            num_arms=base_bm.num_arms,
            batches=base_bm.batches,
            changepoint_steps=base_bm.changepoint_steps,
            label_delay_batches=int(d_delay),
        )
        d = bm.batches[0].X.shape[1]
        m_auto = _eval_engine_bandit(bm, AdaptiveConfig.for_research(bm.num_arms, seed=0), "TheseusEngine", "elec2", 0)
        m_nogate = _eval_engine_bandit(
            bm, AdaptiveConfig.for_research(bm.num_arms, seed=0, use_lag_gate=False), "Theseus_NoDelayGate", "elec2", 0
        )
        r_dl, _ = DelayAdjustedDLinUCBBaseline(bm.num_arms, d, seed=0).run_benchmark(bm.batches, label_delay_batches=int(d_delay))
        r_d, _ = DLinUCBBaseline(bm.num_arms, d, seed=0).run_benchmark(bm.batches, label_delay_batches=int(d_delay))
        r_vw, _ = VWSquareCBBaseline(bm.num_arms, d, seed=0).run_benchmark(bm.batches, label_delay_batches=int(d_delay))
        out[str(d_delay)] = {
            "TheseusEngine": m_auto.mean_regret,
            "Theseus_NoDelayGate": m_nogate.mean_regret,
            "DelayDLinUCB": float(np.mean(r_dl)),
            "DLinUCB": float(np.mean(r_d)),
            "VWSquareCB": float(np.mean(r_vw)),
        }
    return out


def run_supervised_crosscheck(max_rows: int = 25000) -> dict[str, Any]:
    return run_supervised_suite(["abrupt_recurring", "elec2", "insects_abrupt_balanced"], seeds=3, max_rows=max_rows, ablations=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Theseus Unified Evaluation Runner")
    parser.add_argument(
        "--suite",
        default="prod",
        choices=[
            "supervised",
            "bandit",
            "prod",
            "screen_d1",
            "sota",
            "ablate_d2",
            "mdp",
            "zozo",
            "timing",
            "delay_sweep",
        ],
    )
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--full-zozo", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.suite == "supervised":
        res: Any = run_supervised_suite(["abrupt_recurring", "gradual", "elec2", "insects_abrupt_balanced"], seeds=args.seeds, tune_baselines=True)
    elif args.suite == "bandit":
        res = run_bandit_suite(["abrupt_recurring", "delayed_recurring", "elec2", "bike_sharing"], seeds=args.seeds)
    elif args.suite == "prod":
        res = [asdict(s) for s in run_prod_suite(seeds=args.seeds, full_zozo=args.full_zozo)]
    elif args.suite == "screen_d1":
        res = run_screen_d1(syn_seeds=args.seeds)
    elif args.suite == "sota":
        res = run_sota_suite(syn_seeds=args.seeds)
    elif args.suite == "ablate_d2":
        res = run_ablate_d2(syn_seeds=args.seeds)
    elif args.suite == "mdp":
        res = [asdict(r) for r in run_mdp_suite(seeds=tuple(range(args.seeds)))]
    elif args.suite == "zozo":
        res = run_zozo_ope_suite(full=args.full_zozo)
    elif args.suite == "delay_sweep":
        res = run_elec2_delay_sweep(seeds=args.seeds)
    else:
        res = run_timing_suite(seeds=args.seeds)
    text = json.dumps(res, indent=2, default=str)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    else:
        print(text)
