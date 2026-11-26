"""Merchant Pitch & ROI Reporting for Theseus `prod` branch.

Produces verifiable dollar-lift summaries, paired bootstrap 95% CIs, Black Friday / peak-event
False Decline Rate (FDR) tracking, guardrail compliance verification, optional Switch-DR OPE
diagnostics, and plain-English Markdown executive reports for Shopify / Stripe merchants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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
    guardrail_violations: int
    mean_hot_ms: float
    mean_delay_confidence: float
    switch_dr_check: float | None = None
    sample_explanations: tuple[dict[str, Any], ...] = ()


def paired_bootstrap_ci(
    deltas: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Paired bootstrap 95% confidence interval for total incremental value across seeds or batches."""
    arr = np.asarray(deltas, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return (0.0, 0.0)
    if arr.size == 1:
        v = float(arr[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def compute_merchant_roi_summary(
    benchmark_name: str,
    unit_label: str,
    method_seed_values: dict[str, list[float]],
    peak_fdr_by_method: dict[str, float | None],
    guardrail_violations: int,
    mean_hot_ms: float,
    mean_delay_confidence: float,
    sample_explanations: list[DecisionExplanation] | None = None,
    ope_eval_payload: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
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
    ci95 = paired_bootstrap_ci(diff_rules)

    lift_sml_abs = th_mean - sml_mean
    lift_sml_pct = 100.0 * lift_sml_abs / max(abs(sml_mean), 1e-6)

    sdr_val: float | None = None
    if ope_eval_payload is not None:
        pi_eval, q_hat, actions, rewards, props = ope_eval_payload
        sdr_val = switch_dr_estimate(pi_eval, q_hat, actions, rewards, props).value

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
        guardrail_violations=int(guardrail_violations),
        mean_hot_ms=float(mean_hot_ms),
        mean_delay_confidence=float(mean_delay_confidence),
        switch_dr_check=sdr_val,
        sample_explanations=exps,
    )


def render_merchant_report_md(summaries: list[MerchantROISummary]) -> str:
    """Render a plain-English Markdown executive report suitable for Shopify/Stripe merchant pitches."""
    lines: list[str] = [
        "# Theseus `prod` — Merchant ROI & Reliability Executive Report",
        "",
        "## Headline Performance Across Commerce & Payment Benchmarks",
        "",
        "| Benchmark | Theseus `prod` | Static Rules | Static Offline LGBM | Rolling LGBM | Pure Online D-LinUCB | Incremental Lift vs. Rules (95% CI) | Guardrail Violations | Hot Path |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        ci_lo, ci_hi = s.lift_vs_rules_ci95
        lines.append(
            f"| **{s.benchmark_name}** | {s.theseus_total_value:,.1f} {s.unit_label} "
            f"| {s.static_rules_total_value:,.1f} | {s.static_ml_total_value:,.1f} "
            f"| {s.rolling_ml_total_value:,.1f} | {s.online_linear_total_value:,.1f} "
            f"| **+{s.lift_vs_rules_abs:,.1f} ({s.lift_vs_rules_pct:+.1f}%)** [{ci_lo:,.1f}, {ci_hi:,.1f}] "
            f"| `{s.guardrail_violations}` | {s.mean_hot_ms:.2f} ms |"
        )

    lines.extend(["", "## Peak-Event (Black Friday / Surge) & Delay Resilience", ""])
    for s in summaries:
        lines.append(f"### {s.benchmark_name}")
        lines.append(
            f"- **Lift vs. Static Offline ML:** `{s.lift_vs_static_ml_abs:+,.1f} {s.unit_label}` "
            f"(`{s.lift_vs_static_ml_pct:+.2f}%`)"
        )
        lines.append(
            f"- **Mean Delay-Gate Confidence (`g_lag`):** `{s.mean_delay_confidence:.3f}` "
            "(auto-collapses toward safe offline backbone when long delays alias short-term noise)"
        )
        if s.peak_fdr_theseus is not None:
            fdr_sml = f"{100 * s.peak_fdr_static_ml:.2f}%" if s.peak_fdr_static_ml is not None else "n/a"
            fdr_onl = f"{100 * s.peak_fdr_online:.2f}%" if s.peak_fdr_online is not None else "n/a"
            lines.append(
                f"- **Peak-Event False Decline Rate (BFCM Surge):** "
                f"Theseus `{100 * s.peak_fdr_theseus:.2f}%` vs. Static ML `{fdr_sml}` vs. Online D-LinUCB `{fdr_onl}`"
            )
        if s.sample_explanations:
            lines.append("- **Sample Plain-English Decision Explanations:**")
            for ex in s.sample_explanations[:3]:
                drivers_str = ", ".join(
                    f"`{d['feature']}` ({d['contribution']:+.3f})" for d in ex["top_shift_drivers"]
                )
                guard_str = f" [Guardrail: {ex['guardrail_reason']}]" if ex["guardrail_applied"] else ""
                lines.append(
                    f"  - Step {ex['t_decision']} -> **{ex['chosen_arm_name']}**{guard_str}: "
                    f"Base `{ex['base_score']:+.2f}` + Recent Shift `{ex['recent_shift_delta']:+.2f}` "
                    f"= `{ex['predicted_value']:+.2f}` (Delay Trust `{ex['delay_confidence']:.2f}`; "
                    f"Top Drivers: {drivers_str or 'warmup'})"
                )
        lines.append("")
    return "\n".join(lines)
