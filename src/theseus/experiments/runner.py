"""Parallel Phase 1A Benchmark & Ablation Runner.

Supports:
- All individual ablation CLI flags (--no-groupdro, --use-vrex, --no-regime-pool,
  --no-fisher-prior, --no-residual, --no-hysteresis, --no-firewall, --no-contextual-gate)
- Fair held-out dev-seed baseline hyperparameter tuning (--tune-baselines)
- Exact paired sign-permutation p-values across synthetic seeds
- Full-drift INSECTS (abrupt, incremental_reoccurring, gradual) + exact-delay Elec2 (delay0/24/48).
"""

from __future__ import annotations

import argparse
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

from theseus.baselines.baselines import (  # noqa: E402
    ARFBaseline,
    HATBaseline,
    LastLabelBaseline,
    LearnPPNSEBaseline,
    MultiTimescaleGBDTBaseline,
    OnlineBaseline,
    RCDBaseline,
    StationaryBaseline,
)
from theseus.benchmarks.benchmark1_streams import (  # noqa: E402
    BenchmarkStream,
    generate_controlled_chaos_stream,
    load_elec2_stream,
    load_insects_stream,
)
from theseus.core.loop import TheseusLoop  # noqa: E402
from theseus.core.math_utils import per_sample_loss  # noqa: E402
from theseus.core.types import TheseusConfig  # noqa: E402


def exact_sign_permutation_p(
    deltas: np.ndarray,
    seed: int = 0,
    n_perms: int = 4000,
) -> float:
    """One-sided paired sign-permutation p-value testing H1: mean(deltas) > 0.
    Uses exact 2^n enumeration for n <= 12 and deterministic MC for n > 12.
    """
    arr = np.asarray(deltas, dtype=np.float64)
    nz = arr[np.abs(arr) > 1e-12]
    n_z = len(nz)
    if n_z == 0:
        return 1.0
    obs = float(np.sum(nz))
    if n_z <= 12:
        bits = (
            np.arange(1 << n_z, dtype=np.uint32)[:, None]
            >> np.arange(n_z, dtype=np.uint32)
        ) & 1
        signs = bits.astype(np.float64) * 2.0 - 1.0
        perm_sums = signs @ nz
        return float(np.mean(perm_sums >= obs - 1e-12))
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    signs = rng.choice((-1.0, 1.0), size=(n_perms, n_z))
    perm_sums = signs @ nz
    ge_cnt = int(np.sum(perm_sums >= obs - 1e-12))
    return float((1 + ge_cnt) / (1 + n_perms))


def compute_post_shift_recovery(
    batch_losses: np.ndarray,
    changepoint_steps: list[int],
    oracle_losses: np.ndarray | None = None,
    margin: float = 0.12,
    max_horizon: int = 12,
) -> float:
    """Mean number of batches after each changepoint until prequential loss recovers
    within `margin` of the era's steady-state/oracle loss.
    """
    if not changepoint_steps:
        return float("nan")
    t_len = len(batch_losses)
    recovery_steps: list[float] = []
    for idx, cp in enumerate(changepoint_steps):
        next_cp = changepoint_steps[idx + 1] if (idx + 1) < len(changepoint_steps) else t_len
        era_end = min(next_cp, t_len)
        if era_end <= cp + 2:
            continue
        if oracle_losses is not None:
            target = float(np.mean(oracle_losses[cp:era_end])) + margin
        else:
            tail_start = max(cp, era_end - 4)
            target = float(np.mean(batch_losses[tail_start:era_end])) + margin

        horizon = min(max_horizon, era_end - cp)
        rec = float(horizon)
        for offset in range(horizon):
            if batch_losses[cp + offset] <= target:
                rec = float(offset)
                break
        recovery_steps.append(rec)
    return float(np.mean(recovery_steps)) if recovery_steps else float("nan")


@dataclass
class RunMetrics:
    method: str
    stream: str
    seed: int
    mean_loss: float
    mean_acc: float
    post_shift_loss: float
    recovery_batches: float
    mean_hot_ms: float
    mean_warm_ms: float
    spawns: int = 0
    switches: int = 0


def run_theseus_on_stream(
    stream: BenchmarkStream,
    config: TheseusConfig,
    method_name: str,
    seed: int,
) -> RunMetrics:
    loop = TheseusLoop(task_spec=stream.task_spec, config=config)
    losses = np.empty(len(stream.batches), dtype=np.float64)
    accs = np.empty(len(stream.batches), dtype=np.float64)
    hot_ms: list[float] = []
    warm_ms: list[float] = []
    pending: list[tuple[int, Any]] = []

    for step_idx, batch in enumerate(stream.batches):
        assert batch.y is not None
        ens_scores, ens_probs, candidates, selected = loop.predict_batch(batch.X)
        hot_ms.append(loop._last_hot_ms)
        losses[step_idx] = float(
            np.mean(per_sample_loss(ens_scores, batch.y, stream.task_spec, probs=ens_probs))
        )
        accs[step_idx] = (
            float(np.mean(np.argmax(ens_probs, axis=1) == batch.y))
            if ens_probs is not None
            else 0.0
        )

        if stream.label_delay_batches <= 0:
            rec = loop.update_batch(batch, ens_scores, ens_probs, candidates, selected)
            warm_ms.append(rec.warm_latency_ms)
        else:
            pending.append(
                (
                    step_idx + stream.label_delay_batches,
                    (batch, ens_scores, ens_probs, candidates, selected),
                )
            )
            while pending and pending[0][0] <= step_idx:
                _, payload = pending.pop(0)
                rec = loop.update_batch(*payload)
                warm_ms.append(rec.warm_latency_ms)

    post_shift_vals: list[float] = []
    for cp in stream.changepoint_steps:
        end = min(cp + 4, len(losses))
        post_shift_vals.extend(losses[cp:end].tolist())

    return RunMetrics(
        method=method_name,
        stream=stream.name,
        seed=seed,
        mean_loss=float(np.mean(losses[1:])),
        mean_acc=float(np.mean(accs[1:])),
        post_shift_loss=float(np.mean(post_shift_vals)) if post_shift_vals else float("nan"),
        recovery_batches=compute_post_shift_recovery(
            losses, stream.changepoint_steps, stream.oracle_losses
        ),
        mean_hot_ms=float(np.mean(hot_ms[1:])) if len(hot_ms) > 1 else 0.0,
        mean_warm_ms=float(np.mean(warm_ms)) if warm_ms else 0.0,
        spawns=loop.bank.total_spawns,
        switches=loop.bank.total_switches,
    )


def tune_baselines_on_dev_seeds(
    stream_key: str,
    dev_seeds: tuple[int, ...] = (100, 101),
) -> dict[str, dict[str, Any]]:
    """Fair held-out dev-seed grid tuning for MultiTimescaleGBDT, Learn++.NSE, and RCD."""
    tuned: dict[str, dict[str, Any]] = {}
    if not stream_key.startswith("synth_"):
        # For real streams, use clean well-balanced defaults without peeking at test labels
        return {
            "MultiTimescaleGBDT": {"window_size": 800, "decay_rate": 0.008, "refit_every": 3},
            "Learn++.NSE": {"a": 0.5, "b": 4.0},
            "RCD": {"adwin_delta": 0.005},
        }

    dev_streams = [_make_stream(stream_key, seed=s) for s in dev_seeds]

    # 1. Tune MultiTimescaleGBDT (window_size, decay_rate)
    best_gbdt_loss = float("inf")
    best_gbdt_kw: dict[str, Any] = {"window_size": 400, "decay_rate": 0.015}
    for ws in (300, 600, 1200):
        for dr in (0.004, 0.015, 0.03):
            ls = []
            for st in dev_streams:
                bl = MultiTimescaleGBDTBaseline(st.task_spec, seed=st.batches[0].X.shape[1], window_size=ws, decay_rate=dr)
                losses, _ = bl.run_stream(st.batches)
                ls.append(float(np.mean(losses[1:])))
            mean_l = float(np.mean(ls))
            if mean_l < best_gbdt_loss:
                best_gbdt_loss = mean_l
                best_gbdt_kw = {"window_size": ws, "decay_rate": dr}
    tuned["MultiTimescaleGBDT"] = best_gbdt_kw

    # 2. Tune Learn++.NSE (a, b)
    best_nse_loss = float("inf")
    best_nse_kw: dict[str, Any] = {"a": 0.5, "b": 5.0}
    for a in (0.5, 1.0):
        for b in (3.0, 5.0, 8.0):
            ls = []
            for st in dev_streams:
                bl = LearnPPNSEBaseline(st.task_spec, seed=0, a=a, b=b)
                losses, _ = bl.run_stream(st.batches)
                ls.append(float(np.mean(losses[1:])))
            mean_l = float(np.mean(ls))
            if mean_l < best_nse_loss:
                best_nse_loss = mean_l
                best_nse_kw = {"a": a, "b": b}
    tuned["Learn++.NSE"] = best_nse_kw

    # 3. Tune RCD (adwin_delta)
    best_rcd_loss = float("inf")
    best_rcd_kw: dict[str, Any] = {"adwin_delta": 0.005}
    for delta in (0.002, 0.01, 0.05):
        ls = []
        for st in dev_streams:
            bl = RCDBaseline(st.task_spec, seed=0, adwin_delta=delta)
            losses, _ = bl.run_stream(st.batches)
            ls.append(float(np.mean(losses[1:])))
        mean_l = float(np.mean(ls))
        if mean_l < best_rcd_loss:
            best_rcd_loss = mean_l
            best_rcd_kw = {"adwin_delta": delta}
    tuned["RCD"] = best_rcd_kw
    return tuned


def _build_baseline(
    name: str,
    stream: BenchmarkStream,
    seed: int,
    tuned_params: dict[str, dict[str, Any]] | None = None,
) -> OnlineBaseline:
    ts = stream.task_spec
    kw = (tuned_params or {}).get(name, {})
    if name == "Stationary":
        return StationaryBaseline(ts, seed=seed)
    if name == "LastLabel":
        return LastLabelBaseline(ts, seed=seed)
    if name == "ARF":
        return ARFBaseline(ts, seed=seed, n_models=10)
    if name == "HAT":
        return HATBaseline(ts, seed=seed)
    if name == "Learn++.NSE":
        return LearnPPNSEBaseline(ts, seed=seed, **kw)
    if name == "RCD":
        return RCDBaseline(ts, seed=seed, **kw)
    if name == "MultiTimescaleGBDT":
        return MultiTimescaleGBDTBaseline(ts, seed=seed, **kw)
    raise ValueError(f"Unknown baseline: {name}")


def _make_stream(stream_key: str, seed: int, max_rows: int | None = 25000) -> BenchmarkStream:
    if stream_key.startswith("synth_"):
        scenario = stream_key.removeprefix("synth_")
        return generate_controlled_chaos_stream(scenario=scenario, seed=seed)
    if stream_key.startswith("insects_"):
        variant = stream_key.removeprefix("insects_")
        return load_insects_stream(variant=variant, batch_size=100, max_rows=max_rows)
    if stream_key == "elec2_delay24":
        return load_elec2_stream(delay_steps=24, batch_size=24, max_rows=max_rows)
    if stream_key == "elec2_delay48":
        return load_elec2_stream(delay_steps=48, batch_size=24, max_rows=max_rows)
    if stream_key == "elec2_delay0":
        return load_elec2_stream(delay_steps=0, batch_size=24, max_rows=max_rows)
    raise ValueError(f"Unknown stream key: {stream_key}")


def _ablation_configs(base_cfg: TheseusConfig, seed: int) -> dict[str, TheseusConfig]:
    def clone(**overrides: Any) -> TheseusConfig:
        d = asdict(base_cfg)
        d["seed"] = seed
        d.update(overrides)
        return TheseusConfig(**d)

    return {
        "Theseus (Full)": clone(),
        "w/o GroupDRO": clone(use_groupdro=False, use_vrex=False),
        "V-REx Anchor": clone(use_groupdro=False, use_vrex=True),
        "w/o RegimePool": clone(use_regime_pool=False),
        "w/o FisherPrior": clone(use_fisher_prior=False),
        "w/o Residual": clone(use_residual=False),
        "w/o Hysteresis": clone(use_hysteresis=False),
        "w/o Firewall": clone(use_firewall=False),
        "w/o CtxGate": clone(use_contextual_gate=False),
    }


def _run_seed_job(
    args: tuple[str, int, bool, list[str], int | None, TheseusConfig, dict[str, dict[str, Any]]],
) -> list[RunMetrics]:
    stream_key, seed, run_ablations, baseline_names, max_rows, base_cfg, tuned_params = args
    stream = _make_stream(stream_key, seed=seed, max_rows=max_rows)
    results: list[RunMetrics] = []

    if run_ablations:
        cfgs = _ablation_configs(base_cfg, seed=seed)
    else:
        d = asdict(base_cfg)
        d["seed"] = seed
        cfgs = {"Theseus (Full)": TheseusConfig(**d)}

    for m_name, cfg in cfgs.items():
        results.append(run_theseus_on_stream(stream, cfg, m_name, seed))

    for b_name in baseline_names:
        bl = _build_baseline(b_name, stream, seed=seed, tuned_params=tuned_params)
        losses, accs = bl.run_stream(stream.batches, label_delay_batches=stream.label_delay_batches)
        ps_vals: list[float] = []
        for cp in stream.changepoint_steps:
            ps_vals.extend(losses[cp : min(cp + 4, len(losses))].tolist())
        results.append(
            RunMetrics(
                method=b_name,
                stream=stream.name,
                seed=seed,
                mean_loss=float(np.mean(losses[1:])),
                mean_acc=float(np.mean(accs[1:])),
                post_shift_loss=float(np.mean(ps_vals)) if ps_vals else float("nan"),
                recovery_batches=compute_post_shift_recovery(
                    losses, stream.changepoint_steps, stream.oracle_losses
                ),
                mean_hot_ms=0.0,
                mean_warm_ms=0.0,
            )
        )
    return results


def summarize_and_print(all_metrics: list[RunMetrics]) -> dict[str, Any]:
    """Aggregate per-stream & per-method statistics with honest paired p-values."""
    streams = sorted({m.stream for m in all_metrics})
    summary: dict[str, Any] = {}

    for s_name in streams:
        s_rows = [m for m in all_metrics if m.stream == s_name]
        methods = list(dict.fromkeys(m.method for m in s_rows))
        full_by_seed = {m.seed: m for m in s_rows if m.method == "Theseus (Full)"}
        is_synthetic = s_name.startswith("synth_")

        seed_note = f"{len(full_by_seed)} seeds" if is_synthetic else "deterministic real stream"
        print(f"\n=== Stream: {s_name} ({seed_note}) ===")
        print(
            f"{'Method':<22} | {'LogLoss':>13} | {'Acc (%)':>11} | {'PostShiftLoss':>13} | "
            f"{'RecovB':>7} | {'p(Loss)':>8} | {'Hot(ms)':>7}"
        )
        print("-" * 98)

        stream_table: dict[str, Any] = {}
        for meth in methods:
            m_rows = sorted([m for m in s_rows if m.method == meth], key=lambda r: r.seed)
            ll = np.array([r.mean_loss for r in m_rows])
            ac = np.array([r.mean_acc * 100.0 for r in m_rows])
            ps = np.array([r.post_shift_loss for r in m_rows])
            rc = np.array([r.recovery_batches for r in m_rows])
            hm = np.array([r.mean_hot_ms for r in m_rows])

            if is_synthetic and meth != "Theseus (Full)" and len(full_by_seed) >= 2:
                deltas = np.array(
                    [
                        r.mean_loss - full_by_seed[r.seed].mean_loss
                        for r in m_rows
                        if r.seed in full_by_seed
                    ]
                )
                p_val = exact_sign_permutation_p(deltas, seed=42)
                p_str = f"{p_val:.4f}"
            else:
                p_val = float("nan")
                p_str = "   —  "

            ps_str = f"{np.nanmean(ps):.4f}" if not np.all(np.isnan(ps)) else "   —  "
            rc_str = f"{np.nanmean(rc):.2f}" if not np.all(np.isnan(rc)) else "   — "
            print(
                f"{meth:<22} | {np.mean(ll):.4f}±{np.std(ll):.4f} | "
                f"{np.mean(ac):5.2f}±{np.std(ac):4.2f} | {ps_str:>13} | "
                f"{rc_str:>7} | {p_str:>8} | {np.mean(hm):7.2f}"
            )
            stream_table[meth] = {
                "mean_loss": float(np.mean(ll)),
                "std_loss": float(np.std(ll)),
                "mean_acc": float(np.mean(ac)),
                "post_shift_loss": float(np.nanmean(ps)) if not np.all(np.isnan(ps)) else None,
                "recovery_batches": float(np.nanmean(rc)) if not np.all(np.isnan(rc)) else None,
                "p_vs_full_loss": None if np.isnan(p_val) else float(p_val),
                "mean_hot_ms": float(np.mean(hm)),
            }
        summary[s_name] = stream_table
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Theseus Phase 1A/1B Benchmark & Ablation Runner")
    parser.add_argument("--benchmark", type=int, default=1, choices=[1, 2], help="Benchmark tier (1 or 2)")
    parser.add_argument(
        "--streams",
        nargs="+",
        default=None,
        help="Streams to evaluate (auto-defaults per --benchmark)",
    )
    parser.add_argument("--seeds", type=int, default=20, help="Random seeds for synthetic streams")
    parser.add_argument("--workers", type=int, default=10, help="Parallel worker processes")
    parser.add_argument("--ablations", action="store_true", help="Run full ablation suite")
    parser.add_argument("--tune-baselines", action="store_true", help="Tune baselines on held-out dev seeds")
    parser.add_argument("--rff-dim", type=int, default=0, help="Optional domain-agnostic RFF dim")
    parser.add_argument("--max-rows", type=int, default=25000, help="Row cap for real-world streams")

    # Individual Phase 1A/1B ablation & opt-in CLI flags
    parser.add_argument("--use-groupdro", action="store_true", help="Opt-in GroupDRO anchor")
    parser.add_argument("--no-groupdro", action="store_true")
    parser.add_argument("--use-vrex", action="store_true", help="Opt-in V-REx anchor")
    parser.add_argument("--no-regime-pool", action="store_true")
    parser.add_argument("--use-fisher-prior", action="store_true", help="Opt-in invariant prior")
    parser.add_argument("--no-fisher-prior", action="store_true")
    parser.add_argument("--no-residual", action="store_true")
    parser.add_argument("--no-hysteresis", action="store_true")
    parser.add_argument("--no-firewall", action="store_true")
    parser.add_argument("--no-contextual-gate", action="store_true")
    parser.add_argument("--no-probe", action="store_true")
    parser.add_argument("--no-switch-dr", action="store_true")

    parser.add_argument("--baselines", nargs="+", default=None)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    base_cfg = TheseusConfig(
        use_groupdro=args.use_groupdro and not args.no_groupdro and not args.use_vrex,
        use_vrex=args.use_vrex,
        use_regime_pool=not args.no_regime_pool,
        use_fisher_prior=args.use_fisher_prior and not args.no_fisher_prior,
        use_residual=not args.no_residual,
        use_hysteresis=not args.no_hysteresis,
        use_firewall=not args.no_firewall,
        use_contextual_gate=not args.no_contextual_gate,
        use_active_probe=not args.no_probe,
        use_switch_dr=not args.no_switch_dr,
        rff_dim=args.rff_dim,
    )

    if args.benchmark == 2:
        from theseus.experiments.runner_bandits import run_benchmark2_suite

        streams = args.streams or [
            "bandit_abrupt_recurring",
            "bandit_silent_recurring",
            "bandit_delayed_recurring",
        ]
        baselines = args.baselines or [
            "LinUCB",
            "D-LinUCB",
            "SW-LinUCB",
            "EXP3.S",
            "CORRAL",
            "MASTER",
            "LatentBandit",
        ]
        run_benchmark2_suite(
            streams=streams,
            seeds=args.seeds,
            workers=args.workers,
            ablations=args.ablations,
            tune_baselines=args.tune_baselines,
            max_rows=args.max_rows,
            base_cfg=base_cfg,
            baselines=baselines,
            output=args.output,
            exact_sign_p_fn=exact_sign_permutation_p,
        )
        return

    streams = args.streams or [
        "synth_abrupt_recurring",
        "synth_silent_recurring",
        "synth_gradual_mixed",
        "synth_nonlinear_recurring",
    ]
    baselines = args.baselines or [
        "Stationary",
        "LastLabel",
        "ARF",
        "HAT",
        "Learn++.NSE",
        "RCD",
        "MultiTimescaleGBDT",
    ]

    tuned_by_stream: dict[str, dict[str, dict[str, Any]]] = {}
    for s_key in streams:
        if args.tune_baselines:
            tuned_by_stream[s_key] = tune_baselines_on_dev_seeds(s_key)
        else:
            tuned_by_stream[s_key] = {}

    jobs: list[tuple[str, int, bool, list[str], int | None, TheseusConfig, dict[str, dict[str, Any]]]] = []
    for s_key in streams:
        n_seeds = args.seeds if s_key.startswith("synth_") else 1
        for seed in range(n_seeds):
            jobs.append(
                (
                    s_key,
                    seed,
                    args.ablations,
                    baselines,
                    args.max_rows,
                    base_cfg,
                    tuned_by_stream[s_key],
                )
            )

    all_metrics: list[RunMetrics] = []
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
            for chunk in ex.map(_run_seed_job, jobs):
                all_metrics.extend(chunk)
    else:
        for job in jobs:
            all_metrics.extend(_run_seed_job(job))

    summary = summarize_and_print(all_metrics)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "tuned_baselines": tuned_by_stream,
                    "summary": summary,
                    "raw": [asdict(m) for m in all_metrics],
                },
                indent=2,
            )
        )
        print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
