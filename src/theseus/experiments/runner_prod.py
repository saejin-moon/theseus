"""Stage 1 (`prod` branch) Commerce & Payments Benchmark Runner + Merchant Pitch Reporter.

Compares `TheseusProdEngine` (plus clean Occam's Razor ablations) against pragmatic SMB
baselines — all strictly enforcing the exact same `BusinessGuardrailFilter`:
  1. StaticRules (standard merchant heuristic)
  2. StaticOfflineLGBM (LightGBM trained once on warmup data, never adapted)
  3. RollingLGBM (periodically retrained sliding-window LightGBM)
  4. OnlineDLinUCB (pure online linear discounted UCB with hard guardrails)
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402

from theseus.baselines.bandit_baselines import DLinUCBBaseline  # noqa: E402
from theseus.benchmarks.prod_commerce import (  # noqa: E402
    CommerceBenchmark,
    generate_shopify_offer_benchmark,
    generate_stripe_payment_benchmark,
    load_uci_online_retail_benchmark,
)
from theseus.prod.engine import (  # noqa: E402
    DecisionExplanation,
    ProdConfig,
    ProdDecisionBatch,
    TheseusProdEngine,
)
from theseus.prod.reporting import (  # noqa: E402
    MerchantROISummary,
    compute_merchant_roi_summary,
    render_merchant_report_md,
)


@dataclass
class ProdRunResult:
    method: str
    benchmark: str
    seed: int
    total_value: float
    mean_regret: float
    peak_fdr: float | None
    guardrail_violations: int
    mean_hot_ms: float
    mean_delay_confidence: float


class _GuardedOfflineLGBM:
    """SMB baseline: either StaticOfflineLGBM (train once) or RollingLGBM (periodic sliding refit)."""

    def __init__(
        self,
        num_arms: int,
        seed: int = 0,
        rolling_window: int | None = None,
        refit_every: int = 12,
        warmup_rows: int = 400,
    ) -> None:
        self.num_arms = num_arms
        self.seed = seed
        self.rolling_window = rolling_window
        self.refit_every = refit_every
        self.warmup_rows = warmup_rows
        self._models: list[LGBMRegressor | None] = [None] * num_arms
        self._X: list[np.ndarray] = []
        self._a: list[np.ndarray] = []
        self._r: list[np.ndarray] = []
        self._rows = 0
        self._fitted_once = False
        self._steps_since_fit = 0
        self.rng = np.random.default_rng(seed)

    def select_actions(self, X: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        if not self._fitted_once:
            # Uniform over guardrail-permitted arms during initial data collection
            out = np.empty(n, dtype=np.int64)
            for i in range(n):
                allowed = np.flatnonzero(valid_mask[i])
                out[i] = int(self.rng.choice(allowed))
            return out
        preds = np.zeros((n, self.num_arms), dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for a, m in enumerate(self._models):
                if m is not None:
                    preds[:, a] = np.asarray(m.predict(X), dtype=np.float64)
                else:
                    preds[:, a] = -1e6
        masked = np.where(valid_mask, preds, -np.inf)
        return np.argmax(masked, axis=1).astype(np.int64)

    def update(self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray) -> None:
        self._X.append(X)
        self._a.append(actions)
        self._r.append(rewards)
        self._rows += X.shape[0]
        self._steps_since_fit += 1

        if self.rolling_window is None and self._fitted_once:
            return
        if self._rows < self.warmup_rows:
            return
        if self._fitted_once and self._steps_since_fit < self.refit_every:
            return

        X_all = np.vstack(self._X)
        a_all = np.concatenate(self._a)
        r_all = np.concatenate(self._r)
        if self.rolling_window is not None and X_all.shape[0] > self.rolling_window:
            X_all = X_all[-self.rolling_window :]
            a_all = a_all[-self.rolling_window :]
            r_all = r_all[-self.rolling_window :]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for a in range(self.num_arms):
                m = a_all == a
                n_a = int(np.sum(m))
                if n_a < 25:
                    self._models[a] = None
                    continue
                clf = LGBMRegressor(
                    n_estimators=60,
                    num_leaves=15,
                    learning_rate=0.08,
                    min_child_samples=max(5, min(20, n_a // 10)),
                    reg_lambda=1.0,
                    random_state=self.seed + a,
                    n_jobs=1,
                    verbose=-1,
                )
                clf.fit(X_all[m], r_all[m])
                self._models[a] = clf
        self._fitted_once = True
        self._steps_since_fit = 0


class _GuardedDLinUCB(DLinUCBBaseline):
    """Pure online linear D-LinUCB enforcing exact hard business guardrails with
    scale-invariant UCB dispersion (fair on USD/GBP/negative Stripe payoffs).
    """

    def __init__(self, num_arms: int, feature_dim: int, seed: int = 0, gamma: float = 0.992, alpha: float = 0.4) -> None:
        super().__init__(num_arms, feature_dim, seed=seed, gamma=gamma, alpha=alpha)
        self._pulls = np.zeros(num_arms, dtype=np.int64)
        self._r_count = 0
        self._r_mean = 0.0
        self._r_m2 = 0.0

    def _r_scale(self) -> float:
        if self._r_count < 10:
            return 1.0
        std = float(np.sqrt(max(self._r_m2 / max(self._r_count - 1, 1), 0.0)))
        return max(std, 1e-2 * abs(self._r_mean), 0.5)

    def select_guarded(self, X: np.ndarray, valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phi = self._standardize(X, update_stats=True)
        n = phi.shape[0]
        scale = self._r_scale()
        ucb = np.empty((n, self.num_arms), dtype=np.float64)
        for a in range(self.num_arms):
            V_inv = np.linalg.inv(self._V[a])
            theta = V_inv @ self._b[a]
            cov = V_inv @ self._V_tilde[a] @ V_inv
            width = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", phi, cov, phi), 1e-12))
            ucb[:, a] = phi @ theta + self.alpha * scale * width
        unpulled = self._pulls < 5
        if np.any(unpulled):
            ucb = ucb + np.where(unpulled, 1e6 * scale, 0.0)[None, :]
            rr = (np.arange(n)[:, None] + np.arange(self.num_arms)[None, :]) % self.num_arms
            ucb = ucb + np.where(unpulled[None, :], 1e-3 * scale * (rr == 0), 0.0)
        masked = np.where(valid_mask, ucb, -np.inf)
        actions = np.argmax(masked, axis=1).astype(np.int64)
        for a in range(self.num_arms):
            self._pulls[a] += int(np.sum(actions == a))
        return actions, np.ones(n, dtype=np.float64)

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        for val in np.asarray(rewards, dtype=np.float64):
            self._r_count += 1
            d1 = float(val) - self._r_mean
            self._r_mean += d1 / self._r_count
            self._r_m2 += d1 * (float(val) - self._r_mean)
        super().update(X, actions, rewards, propensities)


def _eval_theseus_prod(
    bench: CommerceBenchmark,
    cfg: ProdConfig,
    method_name: str,
    seed: int,
    collect_explanations: bool = False,
) -> tuple[ProdRunResult, list[DecisionExplanation]]:
    engine = TheseusProdEngine(cfg, constraint_filter=bench.guardrail_mask_fn)
    pending: list[tuple[int, ProdDecisionBatch, np.ndarray]] = []

    total_val = 0.0
    total_reg = 0.0
    total_rows = 0
    violations = 0
    hot_ms: list[float] = []
    g_vals: list[float] = []
    peak_legit = 0
    peak_false_declines = 0
    sample_exps: list[DecisionExplanation] = []

    for step_idx, b in enumerate(bench.batches):
        want_exp = collect_explanations and (step_idx in (len(bench.batches) // 2, len(bench.batches) - 5))
        pkt = engine.select_actions(b.X, t_decision=step_idx, explain=want_exp)
        if want_exp and pkt.explanations:
            sample_exps.extend(pkt.explanations[:2])

        idx = np.arange(b.batch_size)
        violations += int(np.sum(~b.valid_mask[idx, pkt.actions]))
        exp_chosen = b.expected_rewards[idx, pkt.actions]
        realized = b.realized_rewards[idx, pkt.actions]

        if step_idx > 0:
            total_val += float(np.sum(exp_chosen))
            total_reg += float(np.sum(b.optimal_rewards - exp_chosen))
            total_rows += b.batch_size
            hot_ms.append(pkt.hot_ms)
            g_vals.append(pkt.delay_confidence)
            if b.is_peak_event and b.is_legitimate is not None and b.decline_arm_idx is not None:
                peak_legit += int(np.sum(b.is_legitimate))
                peak_false_declines += int(
                    np.sum(b.is_legitimate & (pkt.actions == b.decline_arm_idx))
                )

        if bench.delay_batches <= 0:
            engine.observe_feedback(pkt, realized)
        else:
            pending.append((step_idx + bench.delay_batches, pkt, realized))
            while pending and pending[0][0] <= step_idx:
                _, pm, rm = pending.pop(0)
                engine.observe_feedback(pm, rm)

    engine.flush_pending()
    peak_fdr = (peak_false_declines / peak_legit) if peak_legit > 0 else None
    return (
        ProdRunResult(
            method=method_name,
            benchmark=bench.name,
            seed=seed,
            total_value=total_val,
            mean_regret=total_reg / max(total_rows, 1),
            peak_fdr=peak_fdr,
            guardrail_violations=violations,
            mean_hot_ms=float(np.mean(hot_ms)) if hot_ms else 0.0,
            mean_delay_confidence=float(np.mean(g_vals)) if g_vals else 0.0,
        ),
        sample_exps,
    )


def _eval_smb_baseline(bench: CommerceBenchmark, method: str, seed: int) -> ProdRunResult:
    d = bench.batches[0].X.shape[1]
    lgbm_bl: _GuardedOfflineLGBM | None = None
    dlin_bl: _GuardedDLinUCB | None = None
    if method == "StaticOfflineLGBM":
        lgbm_bl = _GuardedOfflineLGBM(bench.num_arms, seed=seed, rolling_window=None)
    elif method == "RollingLGBM":
        lgbm_bl = _GuardedOfflineLGBM(bench.num_arms, seed=seed, rolling_window=2000, refit_every=10)
    elif method == "OnlineDLinUCB":
        dlin_bl = _GuardedDLinUCB(bench.num_arms, d, seed=seed, gamma=0.992, alpha=0.4)

    pending: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    total_val = 0.0
    total_reg = 0.0
    total_rows = 0
    violations = 0
    peak_legit = 0
    peak_false_declines = 0

    for step_idx, b in enumerate(bench.batches):
        if method == "StaticRules":
            actions = b.static_rule_actions
            props = np.ones(b.batch_size, dtype=np.float64)
        elif lgbm_bl is not None:
            actions = lgbm_bl.select_actions(b.X, b.valid_mask)
            props = np.ones(b.batch_size, dtype=np.float64)
        else:
            assert dlin_bl is not None
            actions, props = dlin_bl.select_guarded(b.X, b.valid_mask)

        idx = np.arange(b.batch_size)
        violations += int(np.sum(~b.valid_mask[idx, actions]))
        exp_chosen = b.expected_rewards[idx, actions]
        realized = b.realized_rewards[idx, actions]

        if step_idx > 0:
            total_val += float(np.sum(exp_chosen))
            total_reg += float(np.sum(b.optimal_rewards - exp_chosen))
            total_rows += b.batch_size
            if b.is_peak_event and b.is_legitimate is not None and b.decline_arm_idx is not None:
                peak_legit += int(np.sum(b.is_legitimate))
                peak_false_declines += int(
                    np.sum(b.is_legitimate & (actions == b.decline_arm_idx))
                )

        if method != "StaticRules":
            if bench.delay_batches <= 0:
                if lgbm_bl is not None:
                    lgbm_bl.update(b.X, actions, realized)
                elif dlin_bl is not None:
                    dlin_bl.update(b.X, actions, realized, props)
            else:
                pending.append((step_idx + bench.delay_batches, b.X, actions, realized, props))
                while pending and pending[0][0] <= step_idx:
                    _, xm, am, rm, pm = pending.pop(0)
                    if lgbm_bl is not None:
                        lgbm_bl.update(xm, am, rm)
                    elif dlin_bl is not None:
                        dlin_bl.update(xm, am, rm, pm)

    peak_fdr = (peak_false_declines / peak_legit) if peak_legit > 0 else None
    return ProdRunResult(
        method=method,
        benchmark=bench.name,
        seed=seed,
        total_value=total_val,
        mean_regret=total_reg / max(total_rows, 1),
        peak_fdr=peak_fdr,
        guardrail_violations=violations,
        mean_hot_ms=0.0,
        mean_delay_confidence=0.0,
    )


def run_prod_suite(
    benchmarks: list[str],
    seeds: int = 5,
    include_ablations: bool = True,
    output_json: Path | None = None,
    output_md: Path | None = None,
) -> list[MerchantROISummary]:
    """Execute the full `prod` commerce benchmark suite and emit JSON + pitch Markdown."""
    summaries: list[MerchantROISummary] = []
    all_raw: list[dict[str, Any]] = []

    for b_key in benchmarks:
        n_seeds = seeds if b_key != "uci_online_retail_ii" else min(seeds, 3)
        by_method: dict[str, list[ProdRunResult]] = {}
        sample_exps: list[DecisionExplanation] = []
        unit_label = "USD"
        b_name = b_key

        for seed in range(n_seeds):
            if b_key == "shopify_margin_offers":
                bench = generate_shopify_offer_benchmark(seed=seed)
            elif b_key == "stripe_payment_risk_retry":
                bench = generate_stripe_payment_benchmark(seed=seed)
            elif b_key == "uci_online_retail_ii":
                bench = load_uci_online_retail_benchmark(seed=seed)
            else:
                raise ValueError(f"Unknown prod benchmark: {b_key}")
            unit_label = bench.unit_label
            b_name = bench.name

            base_cfg = ProdConfig(
                num_arms=bench.num_arms,
                feature_names=bench.feature_names,
                arm_names=bench.arm_names,
                seed=seed,
            )
            prod_variants: dict[str, ProdConfig] = {"TheseusProd": base_cfg}
            if include_ablations:
                prod_variants.update(
                    {
                        "w/o OfflineBackbone": ProdConfig(
                            **{**asdict(base_cfg), "use_offline_backbone": False}
                        ),
                        "w/o OnlineResidual": ProdConfig(
                            **{**asdict(base_cfg), "use_online_residual": False}
                        ),
                        "w/o DelayGate": ProdConfig(
                            **{**asdict(base_cfg), "use_delay_gate": False}
                        ),
                        "w/o WoLF": ProdConfig(**{**asdict(base_cfg), "use_wolf": False}),
                        "w/o Firewall": ProdConfig(**{**asdict(base_cfg), "use_firewall": False}),
                    }
                )

            for m_name, cfg in prod_variants.items():
                res, exps = _eval_theseus_prod(
                    bench, cfg, m_name, seed=seed, collect_explanations=(seed == 0 and m_name == "TheseusProd")
                )
                by_method.setdefault(m_name, []).append(res)
                all_raw.append(asdict(res))
                if exps:
                    sample_exps.extend(exps)

            for bl_name in ("StaticRules", "StaticOfflineLGBM", "RollingLGBM", "OnlineDLinUCB"):
                res = _eval_smb_baseline(bench, bl_name, seed=seed)
                by_method.setdefault(bl_name, []).append(res)
                all_raw.append(asdict(res))

        print(f"\n=== Prod Benchmark: {b_name} ({n_seeds} seeds, {unit_label}) ===")
        print(
            f"{'Method':<22} | {'TotalValue':>13} | {'MeanRegret':>10} | "
            f"{'PeakFDR':>8} | {'Viol':>4} | {'Hot(ms)':>7} | {'g_lag':>5}"
        )
        print("-" * 86)
        for meth, rows in by_method.items():
            tv = float(np.mean([r.total_value for r in rows]))
            mr = float(np.mean([r.mean_regret for r in rows]))
            fdrs = [r.peak_fdr for r in rows if r.peak_fdr is not None]
            fdr_str = f"{100 * float(np.mean(fdrs)):7.2f}%" if fdrs else "     —  "
            viol = sum(r.guardrail_violations for r in rows)
            hm = float(np.mean([r.mean_hot_ms for r in rows]))
            gl = float(np.mean([r.mean_delay_confidence for r in rows]))
            print(
                f"{meth:<22} | {tv:13,.1f} | {mr:10.3f} | {fdr_str:>8} | {viol:4d} | {hm:7.2f} | {gl:5.2f}"
            )

        seed_vals = {
            k: [r.total_value for r in by_method[k]]
            for k in (
                "TheseusProd",
                "StaticRules",
                "StaticOfflineLGBM",
                "RollingLGBM",
                "OnlineDLinUCB",
            )
        }
        fdr_map = {
            k: (
                float(np.mean([r.peak_fdr for r in by_method[k] if r.peak_fdr is not None]))
                if any(r.peak_fdr is not None for r in by_method[k])
                else None
            )
            for k in ("TheseusProd", "StaticOfflineLGBM", "OnlineDLinUCB")
        }
        th_rows = by_method["TheseusProd"]
        summaries.append(
            compute_merchant_roi_summary(
                benchmark_name=b_name,
                unit_label=unit_label,
                method_seed_values=seed_vals,
                peak_fdr_by_method=fdr_map,
                guardrail_violations=sum(r.guardrail_violations for r in th_rows),
                mean_hot_ms=float(np.mean([r.mean_hot_ms for r in th_rows])),
                mean_delay_confidence=float(np.mean([r.mean_delay_confidence for r in th_rows])),
                sample_explanations=sample_exps,
            )
        )

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(
                {
                    "summaries": [asdict(s) for s in summaries],
                    "raw": all_raw,
                },
                indent=2,
            )
        )
        print(f"\nSaved prod results JSON to {output_json}")

    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(render_merchant_report_md(summaries))
        print(f"Saved merchant executive report to {output_md}")

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Theseus `prod` Commerce Benchmark Suite")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["shopify_margin_offers", "stripe_payment_risk_retry", "uci_online_retail_ii"],
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--no-ablations", action="store_true")
    parser.add_argument("--output-json", type=Path, default=Path("results/prod_commerce_results.json"))
    parser.add_argument("--output-md", type=Path, default=Path("results/prod_merchant_report.md"))
    args = parser.parse_args()
    run_prod_suite(
        benchmarks=args.benchmarks,
        seeds=args.seeds,
        include_ablations=not args.no_ablations,
        output_json=args.output_json,
        output_md=args.output_md,
    )


if __name__ == "__main__":
    main()
