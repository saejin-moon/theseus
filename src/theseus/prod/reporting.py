"""Merchant Pitch & ROI Reporting for Theseus `prod` branch.

Produces verifiable dollar-lift summaries, statistically valid batch-level paired bootstrap
95% CIs, Black Friday / peak-event False Decline Rate (FDR), Chargeback Rate, Peak Recovery
horizon, guardrail compliance verification, Switch-DR OPE diagnostics, and plain-English
Markdown executive reports for Shopify / Stripe merchants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from theseus.bandits.ope import switch_dr_estimate
from theseus.prod.engine import DecisionExplanation


@dataclass(frozen=True)
class MerchantROISummary:
    """Merchant-facing quantitative ROI summary for a single commerce benchmark."""

    benchmark_name: str
    unit_label: str
    theseus_total_value: float
    static_rules_total_value: float
    static_ml_total_value: float
    rolling_ml_total_value: float
    online_linear_total_value: float
    lift_vs_rules_abs: float
    lift_vs_rules_pct: float
    lift_vs_rules_ci95: tuple[float, float]
    lift_vs_static_ml_abs: float
    lift_vs_static_ml_pct: float
    peak_fdr_theseus: float | None
    peak_fdr_static_ml: float | None
    peak_fdr_online: float | None
    chargeback_rate_theseus: float | None
    chargeback_rate_rules: float | None
    peak_recovery_batches: float | None
    guardrail_violations: int
    mean_hot_ms: float
    mean_delay_confidence: float
    switch_dr_check: float | None = None
    sample_explanations: tuple[dict[str, Any], ...] = ()
    sota_values: dict[str, float] | None = None
    incrementality_proof: dict[str, Any] | None = None
    data_provenance: str = "Benchmark Evaluation"


def paired_bootstrap_total_ci(
    batch_deltas: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    agg: Literal["sum", "mean"] = "sum",
    block_len: int | None = None,
) -> tuple[float, float]:
    """Circular moving-block bootstrap 95% confidence interval (`agg='sum'`) preserving
    temporal/regime autocorrelation, or i.i.d. seed-level bootstrap (`agg='mean'`).
    Also accepts 2D `(n_seeds, n_batches)` arrays for hierarchical seed+block bootstrap!
    """
    raw = np.asarray(batch_deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if raw.ndim == 2 and agg == "sum":
        n_seeds, t = raw.shape
        if t == 0 or n_seeds == 0:
            return (0.0, 0.0)
        b_len = (
            max(1, min(t, int(block_len)))
            if block_len is not None
            else max(2, min(t, int(round(t ** (1.0 / 3.0)))))
        )
        n_blocks = max(1, int(np.ceil(t / b_len)))
        offsets = np.arange(b_len)
        boot_vals = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            seed_idx = rng.integers(0, n_seeds, size=n_seeds)
            starts = rng.integers(0, t, size=(n_seeds, n_blocks))
            cols = (starts[:, :, None] + offsets[None, None, :]) % t
            sampled = raw[seed_idx[:, None, None], cols].reshape(n_seeds, n_blocks * b_len)[:, :t]
            boot_vals[bi] = float(np.mean(np.sum(sampled, axis=1)))
        lo, hi = np.percentile(boot_vals, [2.5, 97.5])
        return (float(lo), float(hi))

    arr = raw.reshape(-1)
    if arr.size == 0:
        return (0.0, 0.0)
    if arr.size == 1:
        v = float(arr[0])
        return (v, v)
    if agg == "mean":
        idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
        stats = np.mean(arr[idx], axis=1)
    else:
        t = arr.size
        b_len = (
            max(1, min(t, int(block_len)))
            if block_len is not None
            else max(2, min(t, int(round(t ** (1.0 / 3.0)))))
        )
        n_blocks = max(1, int(np.ceil(t / b_len)))
        starts = rng.integers(0, t, size=(n_boot, n_blocks))
        cols = (starts[:, :, None] + np.arange(b_len)[None, None, :]) % t
        sampled = arr[cols].reshape(n_boot, n_blocks * b_len)[:, :t]
        stats = np.sum(sampled, axis=1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return (float(lo), float(hi))


def compute_merchant_roi_summary(
    benchmark_name: str,
    unit_label: str,
    method_seed_values: dict[str, list[float]],
    peak_fdr_by_method: dict[str, float | None],
    guardrail_violations: int,
    mean_hot_ms: float,
    mean_delay_confidence: float,
    batch_lift_vs_rules: np.ndarray | None = None,
    chargeback_rate_theseus: float | None = None,
    chargeback_rate_rules: float | None = None,
    peak_recovery_batches: float | None = None,
    sample_explanations: list[DecisionExplanation] | None = None,
    ope_eval_payload: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    sota_values: dict[str, float] | None = None,
    incrementality_proof: dict[str, Any] | None = None,
    data_provenance: str | None = None,
) -> MerchantROISummary:
    """Aggregate multi-seed commerce results into a pitch-ready `MerchantROISummary`."""
    th_vals = np.asarray(method_seed_values["TheseusProd"], dtype=np.float64)
    rules_vals = np.asarray(method_seed_values["StaticRules"], dtype=np.float64)
    sml_vals = np.asarray(method_seed_values["StaticOfflineLGBM"], dtype=np.float64)
    rml_vals = np.asarray(method_seed_values["RollingLGBM"], dtype=np.float64)
    onl_vals = np.asarray(method_seed_values["OnlineDLinUCB"], dtype=np.float64)

    th_mean = float(np.mean(th_vals))
    rules_mean = float(np.mean(rules_vals))
    sml_mean = float(np.mean(sml_vals))
    rml_mean = float(np.mean(rml_vals))
    onl_mean = float(np.mean(onl_vals))

    diff_rules = th_vals - rules_vals
    lift_rules_abs = float(np.mean(diff_rules))
    lift_rules_pct = 100.0 * lift_rules_abs / max(abs(rules_mean), 1e-6)
    if batch_lift_vs_rules is not None and (
        batch_lift_vs_rules.ndim == 2 or batch_lift_vs_rules.size >= 10
    ):
        ci95 = paired_bootstrap_total_ci(batch_lift_vs_rules, agg="sum")
    else:
        ci95 = paired_bootstrap_total_ci(diff_rules, agg="mean")

    lift_sml_abs = th_mean - sml_mean
    lift_sml_pct = 100.0 * lift_sml_abs / max(abs(sml_mean), 1e-6)

    sdr_val: float | None = None
    if ope_eval_payload is not None:
        pi_eval, q_hat, actions, rewards, props = ope_eval_payload
        sdr_val = switch_dr_estimate(pi_eval, q_hat, actions, rewards, props).value

    prov = data_provenance
    if prov is None:
        if benchmark_name.startswith("uci_"):
            prov = "Semi-Synthetic (Real Covariates/Outcomes + Counterfactual Overlay)"
        elif benchmark_name == "zozo_open_bandit":
            prov = "100% Real Logged Impressions & Clicks (OPE)"
        else:
            prov = "Synthetic Simulation"

    exps = tuple(e.to_dict() for e in (sample_explanations or [])[:5])
    return MerchantROISummary(
        benchmark_name=benchmark_name,
        unit_label=unit_label,
        theseus_total_value=th_mean,
        static_rules_total_value=rules_mean,
        static_ml_total_value=sml_mean,
        rolling_ml_total_value=rml_mean,
        online_linear_total_value=onl_mean,
        lift_vs_rules_abs=lift_rules_abs,
        lift_vs_rules_pct=lift_rules_pct,
        lift_vs_rules_ci95=ci95,
        lift_vs_static_ml_abs=lift_sml_abs,
        lift_vs_static_ml_pct=lift_sml_pct,
        peak_fdr_theseus=peak_fdr_by_method.get("TheseusProd"),
        peak_fdr_static_ml=peak_fdr_by_method.get("StaticOfflineLGBM"),
        peak_fdr_online=peak_fdr_by_method.get("OnlineDLinUCB"),
        chargeback_rate_theseus=chargeback_rate_theseus,
        chargeback_rate_rules=chargeback_rate_rules,
        peak_recovery_batches=peak_recovery_batches,
        guardrail_violations=int(guardrail_violations),
        mean_hot_ms=float(mean_hot_ms),
        mean_delay_confidence=float(mean_delay_confidence),
        switch_dr_check=sdr_val,
        sample_explanations=exps,
        sota_values=sota_values,
        incrementality_proof=incrementality_proof,
        data_provenance=prov,
    )


def render_merchant_report_md(summaries: list[MerchantROISummary]) -> str:
    """Render a plain-English Markdown executive report suitable for Shopify/Stripe merchant pitches."""
    lines: list[str] = [
        "# Theseus `prod` — Merchant ROI & Reliability Executive Report",
        "",
        "## Headline Performance Across Commerce & Payment Benchmarks",
        "",
        "| Benchmark | Data Type | Theseus `prod` | Static Rules | Static Offline LGBM | Rolling LGBM | Pure Online D-LinUCB | Incremental Lift vs. Rules (95% Block-Boot CI) | Guardrail Violations | Hot Path |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        ci_lo, ci_hi = s.lift_vs_rules_ci95
        short_type = (
            "Semi-Real"
            if "Semi-Synthetic" in s.data_provenance
            else ("Real Logged" if "100% Real" in s.data_provenance else "Synthetic")
        )
        lines.append(
            f"| **{s.benchmark_name}** | {short_type} | {s.theseus_total_value:,.1f} {s.unit_label} "
            f"| {s.static_rules_total_value:,.1f} | {s.static_ml_total_value:,.1f} "
            f"| {s.rolling_ml_total_value:,.1f} | {s.online_linear_total_value:,.1f} "
            f"| **{s.lift_vs_rules_abs:+,.1f} ({s.lift_vs_rules_pct:+.1f}%)** [{ci_lo:+,.1f}, {ci_hi:+,.1f}] "
            f"| `{s.guardrail_violations}` | {s.mean_hot_ms:.2f} ms |"
        )

    lines.extend(["", "## Surge / Stress-Window & Delay Resilience", ""])
    for s in summaries:
        lines.append(f"### {s.benchmark_name}")
        lines.append(f"- **Data Provenance:** {s.data_provenance}")
        lines.append(
            f"- **Lift vs. Static Offline ML:** `{s.lift_vs_static_ml_abs:+,.1f} {s.unit_label}` "
            f"(`{s.lift_vs_static_ml_pct:+.2f}%`)"
        )
        lines.append(
            f"- **Mean Delay-Gate Confidence (`g_lag`):** `{s.mean_delay_confidence:.3f}` "
            "(auto-collapses toward safe offline backbone when long delays alias short-term noise)"
        )
        if s.switch_dr_check is not None:
            lines.append(
                f"- **Offline Counterfactual `Switch-DR` Audit (Estimated Per-Decision Value on 90/10 Log):** "
                f"`{s.switch_dr_check:+.2f} {s.unit_label}`"
            )
        if s.peak_fdr_theseus is not None:
            fdr_sml = f"{100 * s.peak_fdr_static_ml:.2f}%" if s.peak_fdr_static_ml is not None else "n/a"
            fdr_onl = f"{100 * s.peak_fdr_online:.2f}%" if s.peak_fdr_online is not None else "n/a"
            lines.append(
                f"- **Stress-Window False Decline Rate (Peak/Shock):** "
                f"Theseus `{100 * s.peak_fdr_theseus:.2f}%` vs. Static ML `{fdr_sml}` vs. Online D-LinUCB `{fdr_onl}`"
            )
        if s.chargeback_rate_theseus is not None:
            cb_rules = (
                f"{100 * s.chargeback_rate_rules:.2f}%"
                if s.chargeback_rate_rules is not None
                else "n/a"
            )
            lines.append(
                f"- **Expected Fraud Slip-Through Rate (Arm-Risk Weighted):** "
                f"Theseus `{100 * s.chargeback_rate_theseus:.2f}%` vs. Static Rules `{cb_rules}`"
            )
        if s.peak_recovery_batches is not None:
            lines.append(
                f"- **Peak-Event Regret Recovery Horizon:** `{s.peak_recovery_batches:.1f}` batches"
            )
        if s.sota_values:
            sota_str = ", ".join(
                f"{k}: `{v:,.1f} {s.unit_label}`" for k, v in s.sota_values.items()
            )
            lines.append(f"- **Modern SOTA Commerce Baselines:** {sota_str}")
        if s.incrementality_proof is not None:
            ip = s.incrementality_proof
            lines.append(
                f"- **Built-In Live {100.0 * float(ip['holdout_frac']):.0f}% Ghost-Holdout Incrementality Proof:** "
                f"Treatment `{ip['treat_mean']:+.2f}` (n={ip['treat_n']}) vs. Holdout `{ip['holdout_mean']:+.2f}` "
                f"(n={ip['holdout_n']}) -> **`{ip['lift_abs']:+.2f} {s.unit_label}/tx ({ip['lift_pct']:+.1f}%)`**, "
                f"95% CI `[{ip['ci95_lo']:+.2f}, {ip['ci95_hi']:+.2f}]`, $p={ip['p_value']:.4g}$"
            )
        if s.sample_explanations:
            lines.append("- **Sample Plain-English Decision Explanations:**")
            for ex in s.sample_explanations[:3]:
                drivers = ex["top_shift_drivers"]
                if drivers:
                    drivers_str = ", ".join(
                        f"`{d['feature']}` ({d['contribution']:+.3f})" for d in drivers
                    )
                elif float(ex["delay_confidence"]) <= 1e-9:
                    drivers_str = "none (offline backbone only)"
                else:
                    drivers_str = "none (residual warmup)"
                guard_str = f" [Guardrail: {ex['guardrail_reason']}]" if ex["guardrail_applied"] else ""
                lines.append(
                    f"  - Step {ex['t_decision']} -> **{ex['chosen_arm_name']}**{guard_str}: "
                    f"Base `{ex['base_score']:+.2f}` + Recent Shift `{ex['recent_shift_delta']:+.2f}` "
                    f"= `{ex['predicted_value']:+.2f}` (Delay Trust `{ex['delay_confidence']:.2f}`; "
                    f"Top Drivers: {drivers_str})"
                )
        lines.append("")
    return "\n".join(lines)
