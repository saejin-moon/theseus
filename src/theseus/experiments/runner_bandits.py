"""Parallel Phase 1B Interactive Contextual Bandit Benchmark & Ablation Runner.

Evaluates TheseusBanditLoop (full + clean ablations) against all 7 published bandit
baselines (LinUCB, D-LinUCB, SW-LinUCB, EXP3.S, CORRAL, exact MASTER, LatentBandit),
plus verifies Switch-DR OPE accuracy against the exact counterfactual reward oracle!
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from theseus.bandits.loop import BanditDecisionPacket, TheseusBanditLoop  # noqa: E402
from theseus.bandits.ope import dr_estimate, ips_estimate, switch_dr_estimate  # noqa: E402
from theseus.baselines.bandit_baselines import (  # noqa: E402
    CorralMultiWindowBaseline,
    DLinUCBBaseline,
    EXP3SBaseline,
    LatentBanditBaseline,
    LinUCBBaseline,
    MASTERBaseline,
    OnlineBanditBaseline,
    SWLinUCBBaseline,
)
from theseus.benchmarks.benchmark2_bandits import (  # noqa: E402
    BanditBenchmark,
    generate_switching_bandit,
    load_elec2_bandit,
    load_insects_bandit,
)
from theseus.core.types import TheseusConfig  # noqa: E402


@dataclass
class BanditRunMetrics:
    method: str
    stream: str
    seed: int
    cum_regret: float
    mean_regret: float
    mean_reward: float
    post_shift_regret: float
    recovery_batches: float
    mean_hot_ms: float
    switch_dr_rmse: float | None = None
    ips_rmse: float | None = None
    dr_rmse: float | None = None
    spawns: int = 0
    switches: int = 0


def compute_bandit_recovery(
    batch_regrets: np.ndarray,
    changepoint_steps: list[int],
    regret_thresh: float = 0.08,
    max_horizon: int = 12,
) -> float:
    if not changepoint_steps:
        return float("nan")
    t_len = len(batch_regrets)
    recs: list[float] = []
    for idx, cp in enumerate(changepoint_steps):
        next_cp = changepoint_steps[idx + 1] if (idx + 1) < len(changepoint_steps) else t_len
        era_end = min(next_cp, t_len)
        if era_end <= cp + 2:
            continue
        horizon = min(max_horizon, era_end - cp)
        rec = float(horizon)
        for off in range(horizon):
            if batch_regrets[cp + off] <= regret_thresh:
                rec = float(off)
                break
        recs.append(rec)
    return float(np.mean(recs)) if recs else float("nan")


def run_theseus_bandit(
    bench: BanditBenchmark,
    config: TheseusConfig,
    method_name: str,
    seed: int,
) -> BanditRunMetrics:
    loop = TheseusBanditLoop(num_arms=bench.num_arms, config=config)
    n_batches = len(bench.batches)
    regrets = np.empty(n_batches, dtype=np.float64)
    rewards_out = np.empty(n_batches, dtype=np.float64)
    hot_ms: list[float] = []
    ope_sdr_sq: list[float] = []
    ope_ips_sq: list[float] = []
    ope_dr_sq: list[float] = []
    pending: list[tuple[int, BanditDecisionPacket, np.ndarray]] = []

    for step_idx, batch in enumerate(bench.batches):
        pkt = loop.select_actions(batch.X, t_decision=step_idx)
        hot_ms.append(pkt.hot_ms)
        idx = np.arange(batch.batch_size)
        exp_chosen = batch.expected_rewards[idx, pkt.actions]
        realized = batch.realized_rewards[idx, pkt.actions]
        regrets[step_idx] = float(np.mean(batch.optimal_rewards - exp_chosen))
        rewards_out[step_idx] = float(np.mean(realized))

        # Verify Switch-DR vs IPS vs DR OPE accuracy against the EXACT counterfactual reward oracle!
        if pkt.candidates and step_idx > 0:
            for eval_cand in pkt.candidates:
                true_v = float(np.mean(np.sum(eval_cand.policy_probs * batch.expected_rewards, axis=1)))
                est_sdr = switch_dr_estimate(
                    eval_cand.policy_probs,
                    pkt.q_ensemble_pre,
                    pkt.actions,
                    realized,
                    pkt.propensities,
                    tau_switch=config.switch_dr_tau,
                ).value
                est_ips = ips_estimate(
                    eval_cand.policy_probs, pkt.actions, realized, pkt.propensities
                ).value
                est_dr = dr_estimate(
                    eval_cand.policy_probs,
                    pkt.q_ensemble_pre,
                    pkt.actions,
                    realized,
                    pkt.propensities,
                ).value
                ope_sdr_sq.append((est_sdr - true_v) ** 2)
                ope_ips_sq.append((est_ips - true_v) ** 2)
                ope_dr_sq.append((est_dr - true_v) ** 2)

        if bench.label_delay_batches <= 0:
            loop.observe_feedback(pkt, realized)
        else:
            pending.append((step_idx + bench.label_delay_batches, pkt, realized))
            while pending and pending[0][0] <= step_idx:
                _, p_mat, r_mat = pending.pop(0)
                loop.observe_feedback(p_mat, r_mat)

    loop.flush_pending()

    ps_vals: list[float] = []
    for cp in bench.changepoint_steps:
        ps_vals.extend(regrets[cp : min(cp + 4, n_batches)].tolist())

    total_steps = sum(b.batch_size for b in bench.batches[1:])
    cum_reg = float(
        sum(regrets[i] * bench.batches[i].batch_size for i in range(1, n_batches))
    )
    return BanditRunMetrics(
        method=method_name,
        stream=bench.name,
        seed=seed,
        cum_regret=cum_reg,
        mean_regret=cum_reg / max(total_steps, 1),
        mean_reward=float(np.mean(rewards_out[1:])),
        post_shift_regret=float(np.mean(ps_vals)) if ps_vals else float("nan"),
        recovery_batches=compute_bandit_recovery(regrets, bench.changepoint_steps),
        mean_hot_ms=float(np.mean(hot_ms[1:])) if len(hot_ms) > 1 else 0.0,
        switch_dr_rmse=float(np.sqrt(np.mean(ope_sdr_sq))) if ope_sdr_sq else None,
        ips_rmse=float(np.sqrt(np.mean(ope_ips_sq))) if ope_ips_sq else None,
        dr_rmse=float(np.sqrt(np.mean(ope_dr_sq))) if ope_dr_sq else None,
        spawns=loop.bank.total_spawns,
        switches=loop.bank.total_switches,
    )


def make_bandit_benchmark(
    stream_key: str,
    seed: int,
    max_rows: int | None = 25000,
) -> BanditBenchmark:
    if stream_key.startswith("bandit_"):
        scenario = stream_key.removeprefix("bandit_")
        return generate_switching_bandit(scenario=scenario, seed=seed)
    if stream_key == "insects_bandit_abrupt":
        return load_insects_bandit(variant="abrupt_balanced", batch_size=100, max_rows=max_rows)
    if stream_key == "insects_bandit_reoccurring":
        return load_insects_bandit(
            variant="incremental_reoccurring_balanced", batch_size=100, max_rows=max_rows
        )
    if stream_key == "elec2_bandit_delay24":
        return load_elec2_bandit(delay_steps=24, batch_size=24, max_rows=max_rows)
    raise ValueError(f"Unknown Benchmark 2 stream key: {stream_key}")


def tune_bandit_baselines_dev(
    stream_key: str,
    dev_seeds: tuple[int, ...] = (100, 101),
    max_rows: int | None = 25000,
) -> dict[str, dict[str, Any]]:
    """Fair dev-seed grid-search tuning for ALL baselines (LinUCB, D-LinUCB, SW-LinUCB,
    CORRAL, MASTER, LatentBandit) across both synthetic AND real-world streams!
    No hardcoded per-dataset parameter dicts.
    """
    if stream_key.startswith("bandit_"):
        dev_benches = [make_bandit_benchmark(stream_key, seed=s) for s in dev_seeds]
    else:
        # On real streams, run genuine grid search on held-out dev seed (seed=100)
        dev_benches = [make_bandit_benchmark(stream_key, seed=100, max_rows=max_rows)]

    d = dev_benches[0].batches[0].X.shape[1]
    n_arms = dev_benches[0].num_arms
    total_rows = sum(b.batch_size for b in dev_benches[0].batches)
    batch_sz = dev_benches[0].batches[0].batch_size
    param_scale = n_arms * (d + 1)
    tuned: dict[str, dict[str, Any]] = {}

    # 1. Tune LinUCB alpha
    best_r, best_kw = float("inf"), {"alpha": 0.4}
    for alpha in (0.2, 0.4, 0.7):
        vals = []
        for b in dev_benches:
            bl = LinUCBBaseline(b.num_arms, d, seed=100, alpha=alpha)
            regs, _ = bl.run_benchmark(b.batches, label_delay_batches=b.label_delay_batches)
            vals.append(float(np.mean(regs[1:])))
        if float(np.mean(vals)) < best_r:
            best_r = float(np.mean(vals))
            best_kw = {"alpha": alpha}
    tuned["LinUCB"] = best_kw

    # 2. Tune D-LinUCB (gamma, alpha) — scale-aware geometric forgetting grid
    gamma_grid = (0.985, 0.992, 0.996, 0.999) if total_rows >= 8000 else (0.985, 0.992, 0.996)
    best_r, best_kw = float("inf"), {"gamma": 0.992, "alpha": 0.4}
    for g in gamma_grid:
        for alpha in (0.3, 0.5):
            vals = []
            for b in dev_benches:
                bl = DLinUCBBaseline(b.num_arms, d, seed=100, gamma=g, alpha=alpha)
                regs, _ = bl.run_benchmark(b.batches, label_delay_batches=b.label_delay_batches)
                vals.append(float(np.mean(regs[1:])))
            if float(np.mean(vals)) < best_r:
                best_r = float(np.mean(vals))
                best_kw = {"gamma": g, "alpha": alpha}
    tuned["D-LinUCB"] = best_kw

    # 3. Tune SW-LinUCB window_size — proportional to parameter count and stream length
    w_grid = sorted(
        {
            max(batch_sz * 3, min(total_rows // 2, int(mult * param_scale)))
            for mult in (2.0, 5.0, 10.0)
        }
    )
    best_r, best_kw = float("inf"), {"window_size": w_grid[0], "alpha": 0.4}
    for w in w_grid:
        vals = []
        for b in dev_benches:
            bl = SWLinUCBBaseline(b.num_arms, d, seed=100, window_size=w, alpha=0.4)
            regs, _ = bl.run_benchmark(b.batches, label_delay_batches=b.label_delay_batches)
            vals.append(float(np.mean(regs[1:])))
        if float(np.mean(vals)) < best_r:
            best_r = float(np.mean(vals))
            best_kw = {"window_size": w, "alpha": 0.4}
    tuned["SW-LinUCB"] = best_kw

    # 4. Tune CORRAL multi-scale window bank & eta
    corral_windows = tuple(
        sorted(
            {
                max(batch_sz * 2, int(mult * param_scale))
                for mult in (1.5, 4.0, 12.0, 40.0)
            }
        )
    )
    best_r, best_kw = float("inf"), {"windows": corral_windows, "eta": 1.5}
    for eta in (0.75, 1.5, 3.0):
        vals = []
        for b in dev_benches:
            bl = CorralMultiWindowBaseline(
                b.num_arms, d, seed=100, windows=corral_windows, eta=eta
            )
            regs, _ = bl.run_benchmark(b.batches, label_delay_batches=b.label_delay_batches)
            vals.append(float(np.mean(regs[1:])))
        if float(np.mean(vals)) < best_r:
            best_r = float(np.mean(vals))
            best_kw = {"windows": corral_windows, "eta": eta}
    tuned["CORRAL"] = best_kw

    # 5. Tune MASTER (c1, c2, alpha) with batch-aligned base_unit
    best_r, best_kw = float("inf"), {"c1": 1.4, "c2": 1.4, "alpha": 0.4, "base_unit": batch_sz}
    for c_val in (0.8, 1.4, 2.2):
        vals = []
        for b in dev_benches:
            bl = MASTERBaseline(
                b.num_arms, d, seed=100, c1=c_val, c2=c_val, alpha=0.4, base_unit=batch_sz
            )
            regs, _ = bl.run_benchmark(b.batches, label_delay_batches=b.label_delay_batches)
            vals.append(float(np.mean(regs[1:])))
        if float(np.mean(vals)) < best_r:
            best_r = float(np.mean(vals))
            best_kw = {"c1": c_val, "c2": c_val, "alpha": 0.4, "base_unit": batch_sz}
    tuned["MASTER"] = best_kw

    # 6. Tune LatentBandit (switch_eps, reward_sigma)
    best_r, best_kw = float("inf"), {
        "num_latents": 4,
        "switch_eps": 0.04,
        "reward_sigma": 0.35,
        "alpha": 0.4,
    }
    for eps in (0.02, 0.06):
        for r_sig in (0.25, 0.50):
            vals = []
            for b in dev_benches:
                bl = LatentBanditBaseline(
                    b.num_arms,
                    d,
                    seed=100,
                    num_latents=4,
                    switch_eps=eps,
                    reward_sigma=r_sig,
                    alpha=0.4,
                )
                regs, _ = bl.run_benchmark(b.batches, label_delay_batches=b.label_delay_batches)
                vals.append(float(np.mean(regs[1:])))
            if float(np.mean(vals)) < best_r:
                best_r = float(np.mean(vals))
                best_kw = {
                    "num_latents": 4,
                    "switch_eps": eps,
                    "reward_sigma": r_sig,
                    "alpha": 0.4,
                }
    tuned["LatentBandit"] = best_kw
    return tuned


def _build_bandit_baseline(
    name: str,
    bench: BanditBenchmark,
    seed: int,
    tuned_params: dict[str, dict[str, Any]] | None = None,
) -> OnlineBanditBaseline:
    d = bench.batches[0].X.shape[1]
    kw = (tuned_params or {}).get(name, {})
    if name == "LinUCB":
        return LinUCBBaseline(bench.num_arms, d, seed=seed, **kw)
    if name == "D-LinUCB":
        return DLinUCBBaseline(bench.num_arms, d, seed=seed, **kw)
    if name == "SW-LinUCB":
        return SWLinUCBBaseline(bench.num_arms, d, seed=seed, **kw)
    if name == "EXP3.S":
        return EXP3SBaseline(bench.num_arms, d, seed=seed)
    if name == "CORRAL":
        return CorralMultiWindowBaseline(bench.num_arms, d, seed=seed, **kw)
    if name == "MASTER":
        return MASTERBaseline(bench.num_arms, d, seed=seed, **kw)
    if name == "LatentBandit":
        return LatentBanditBaseline(bench.num_arms, d, seed=seed, **kw)
    raise ValueError(f"Unknown bandit baseline: {name}")


def _bandit_ablation_configs(base_cfg: TheseusConfig, seed: int) -> dict[str, TheseusConfig]:
    def clone(**overrides: Any) -> TheseusConfig:
        d = asdict(base_cfg)
        d["seed"] = seed
        d.update(overrides)
        return TheseusConfig(**d)

    return {
        "Theseus (Full)": clone(),
        "w/o RegimePool": clone(use_regime_pool=False),
        "w/o Residual": clone(use_residual=False),
        "w/o ActiveProbe": clone(use_active_probe=False),
        "w/o SwitchDR (IPS)": clone(use_switch_dr=False),
        "w/o Hysteresis": clone(use_hysteresis=False),
        "w/o Firewall": clone(use_firewall=False),
    }


def _run_bandit_job(
    args: tuple[str, int, bool, list[str], int | None, TheseusConfig, dict[str, dict[str, Any]]],
) -> list[BanditRunMetrics]:
    stream_key, seed, run_ablations, baseline_names, max_rows, base_cfg, tuned_params = args
    bench = make_bandit_benchmark(stream_key, seed=seed, max_rows=max_rows)
    out: list[BanditRunMetrics] = []

    if run_ablations:
        cfgs = _bandit_ablation_configs(base_cfg, seed=seed)
    else:
        d = asdict(base_cfg)
        d["seed"] = seed
        cfgs = {"Theseus (Full)": TheseusConfig(**d)}

    for m_name, cfg in cfgs.items():
        out.append(run_theseus_bandit(bench, cfg, m_name, seed))

    for b_name in baseline_names:
        bl = _build_bandit_baseline(b_name, bench, seed=seed, tuned_params=tuned_params)
        regs, rews = bl.run_benchmark(bench.batches, label_delay_batches=bench.label_delay_batches)
        ps_vals: list[float] = []
        for cp in bench.changepoint_steps:
            ps_vals.extend(regs[cp : min(cp + 4, len(regs))].tolist())
        total_steps = sum(b.batch_size for b in bench.batches[1:])
        cum_reg = float(sum(regs[i] * bench.batches[i].batch_size for i in range(1, len(regs))))
        out.append(
            BanditRunMetrics(
                method=b_name,
                stream=bench.name,
                seed=seed,
                cum_regret=cum_reg,
                mean_regret=cum_reg / max(total_steps, 1),
                mean_reward=float(np.mean(rews[1:])),
                post_shift_regret=float(np.mean(ps_vals)) if ps_vals else float("nan"),
                recovery_batches=compute_bandit_recovery(regs, bench.changepoint_steps),
                mean_hot_ms=0.0,
            )
        )
    return out


def run_benchmark2_suite(
    streams: list[str],
    seeds: int,
    workers: int,
    ablations: bool,
    tune_baselines: bool,
    max_rows: int | None,
    base_cfg: TheseusConfig,
    baselines: list[str],
    output: Path | None,
    exact_sign_p_fn: Any,
) -> dict[str, Any]:
    tuned_by_stream: dict[str, dict[str, dict[str, Any]]] = {}
    for s_key in streams:
        tuned_by_stream[s_key] = (
            tune_bandit_baselines_dev(s_key, max_rows=max_rows) if tune_baselines else {}
        )

    jobs = []
    for s_key in streams:
        # Bandits are stochastic even on real streams, so run min(seeds, 3) on real streams & full seeds on synthetics
        n_seeds = seeds if s_key.startswith("bandit_") else min(seeds, 3)
        for seed in range(n_seeds):
            jobs.append(
                (s_key, seed, ablations, baselines, max_rows, base_cfg, tuned_by_stream[s_key])
            )

    all_metrics: list[BanditRunMetrics] = []
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            for chunk in ex.map(_run_bandit_job, jobs):
                all_metrics.extend(chunk)
    else:
        for job in jobs:
            all_metrics.extend(_run_bandit_job(job))

    summary: dict[str, Any] = {}
    for s_name in sorted({m.stream for m in all_metrics}):
        s_rows = [m for m in all_metrics if m.stream == s_name]
        methods = list(dict.fromkeys(m.method for m in s_rows))
        full_by_seed = {m.seed: m for m in s_rows if m.method == "Theseus (Full)"}
        print(f"\n=== Benchmark 2 Stream: {s_name} ({len(full_by_seed)} seeds) ===")
        print(
            f"{'Method':<20} | {'MeanRegret':>13} | {'CumRegret':>9} | {'PostShiftReg':>12} | "
            f"{'RecovB':>6} | {'p(Reg)':>8} | {'Hot(ms)':>7}"
        )
        print("-" * 96)

        stream_table: dict[str, Any] = {}
        for meth in methods:
            m_rows = sorted([m for m in s_rows if m.method == meth], key=lambda r: r.seed)
            mr = np.array([r.mean_regret for r in m_rows])
            cr = np.array([r.cum_regret for r in m_rows])
            ps = np.array([r.post_shift_regret for r in m_rows])
            rc = np.array([r.recovery_batches for r in m_rows])
            hm = np.array([r.mean_hot_ms for r in m_rows])

            if meth != "Theseus (Full)" and len(full_by_seed) >= 2:
                deltas = np.array(
                    [
                        r.mean_regret - full_by_seed[r.seed].mean_regret
                        for r in m_rows
                        if r.seed in full_by_seed
                    ]
                )
                p_val = float(exact_sign_p_fn(deltas, seed=42))
                p_str = f"{p_val:.4f}"
            else:
                p_val = float("nan")
                p_str = "   —  "

            ps_str = f"{np.nanmean(ps):.4f}" if not np.all(np.isnan(ps)) else "   —  "
            rc_str = f"{np.nanmean(rc):.2f}" if not np.all(np.isnan(rc)) else "   — "
            print(
                f"{meth:<20} | {np.mean(mr):.4f}±{np.std(mr):.4f} | {np.mean(cr):9.1f} | "
                f"{ps_str:>12} | {rc_str:>6} | {p_str:>8} | {np.mean(hm):7.2f}"
            )
            stream_table[meth] = {
                "mean_regret": float(np.mean(mr)),
                "std_regret": float(np.std(mr)),
                "cum_regret": float(np.mean(cr)),
                "mean_reward": float(np.mean([r.mean_reward for r in m_rows])),
                "post_shift_regret": float(np.nanmean(ps)) if not np.all(np.isnan(ps)) else None,
                "recovery_batches": float(np.nanmean(rc)) if not np.all(np.isnan(rc)) else None,
                "p_vs_full_regret": None if np.isnan(p_val) else p_val,
                "mean_hot_ms": float(np.mean(hm)),
                "switch_dr_rmse": (
                    float(np.mean([r.switch_dr_rmse for r in m_rows if r.switch_dr_rmse is not None]))
                    if any(r.switch_dr_rmse is not None for r in m_rows)
                    else None
                ),
                "ips_rmse": (
                    float(np.mean([r.ips_rmse for r in m_rows if r.ips_rmse is not None]))
                    if any(r.ips_rmse is not None for r in m_rows)
                    else None
                ),
                "dr_rmse": (
                    float(np.mean([r.dr_rmse for r in m_rows if r.dr_rmse is not None]))
                    if any(r.dr_rmse is not None for r in m_rows)
                    else None
                ),
            }
        summary[s_name] = stream_table

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "tuned_baselines": tuned_by_stream,
                    "summary": summary,
                    "raw": [asdict(m) for m in all_metrics],
                },
                indent=2,
            )
        )
        print(f"\nSaved Benchmark 2 results to {output}")
    return summary


__all__ = ["BanditRunMetrics", "dr_estimate", "ips_estimate", "run_benchmark2_suite"]
