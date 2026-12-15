"""Guardrails, ghost-holdout incrementality proof, bootstrap CIs, and ROI reporting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from theseus.core.ope import switch_dr_estimate
from theseus.core.types import (
    BoolArray,
    FloatArray,
    IntArray,
    MaskPredicateFn,
    ensure_finite_array,
    validate_2d_float,
)
from theseus.engine.config import DecisionExplanation


@dataclass(frozen=True)
class IncrementalityProof:
    """Live ghost-holdout Welch two-sample incrementality proof."""

    holdout_frac: float
    treat_n: int
    holdout_n: int
    treat_mean: float
    holdout_mean: float
    lift_abs: float
    lift_pct: float
    ci95_lo: float
    ci95_hi: float
    p_value: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "holdout_frac": float(self.holdout_frac),
            "treat_n": int(self.treat_n),
            "holdout_n": int(self.holdout_n),
            "treat_mean": float(self.treat_mean),
            "holdout_mean": float(self.holdout_mean),
            "lift_abs": float(self.lift_abs),
            "lift_pct": float(self.lift_pct),
            "ci95_lo": float(self.ci95_lo),
            "ci95_hi": float(self.ci95_hi),
            "p_value": float(self.p_value),
        }


class BusinessGuardrailFilter:
    """Domain-agnostic external `ConstraintFilter` wrapping user-defined predicate rules."""

    reason: str

    def __init__(
        self, mask_fn: MaskPredicateFn, reason: str = "business_guardrail"
    ) -> None:
        self._mask_fn = mask_fn
        self.reason = str(reason)

    def get_mask(self, X: FloatArray, num_outputs: int) -> BoolArray:
        X_arr = validate_2d_float(X, name="X", allow_1d=False)
        n = X_arr.shape[0]
        if num_outputs < 1:
            raise ValueError(f"num_outputs must be >= 1, got {num_outputs}")
        raw = np.asarray(self._mask_fn(X_arr, num_outputs), dtype=np.bool_)
        if raw.shape != (n, num_outputs):
            raise ValueError(f"Guardrail mask shape {raw.shape} != ({n}, {num_outputs})")
        if n > 0 and not np.all(np.any(raw, axis=1)):
            raise ValueError("Guardrail mask must leave at least one valid arm per row")
        return raw


@dataclass(frozen=True)
class MerchantROISummary:
    """Quantitative ROI and reliability summary for a single commerce/payment benchmark."""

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
    batch_deltas: FloatArray,
    n_boot: int = 2000,
    seed: int = 42,
    agg: Literal["sum", "mean"] = "sum",
    block_len: int | None = None,
) -> tuple[float, float]:
    """Circular moving-block (1D) or hierarchical seed+block (2D) bootstrap 95% CI."""
    arr = ensure_finite_array(batch_deltas, name="batch_deltas", dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0)
    if arr.ndim == 1:
        t_len = arr.shape[0]
        if t_len == 1:
            v = float(arr[0])
            return (v, v)
        b_len = max(1, min(t_len, int(round(t_len ** (1.0 / 3.0))))) if block_len is None else max(1, min(t_len, int(block_len)))
        n_blocks = math.ceil(t_len / b_len)
        rng = np.random.default_rng(int(seed))
        starts = rng.integers(0, t_len, size=(max(1, int(n_boot)), n_blocks))
        offsets = np.arange(b_len, dtype=np.int64)[None, None, :]
        idx = ((starts[:, :, None] + offsets) % t_len).reshape(starts.shape[0], -1)[:, :t_len]
        samples = arr[idx]
        stats = np.sum(samples, axis=1) if agg == "sum" else np.mean(samples, axis=1)
        return (float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)))
    if arr.ndim == 2:
        n_seeds, t_len = arr.shape
        if t_len == 0 or n_seeds == 0:
            return (0.0, 0.0)
        if t_len == 1:
            if n_seeds == 1:
                v = float(arr[0, 0])
                return (v, v)
            rng = np.random.default_rng(int(seed))
            s_idx = rng.integers(0, n_seeds, size=(max(1, int(n_boot)), n_seeds))
            stats = np.mean(arr[s_idx, 0], axis=1)
            return (float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)))
        b_len = max(1, min(t_len, int(round(t_len ** (1.0 / 3.0))))) if block_len is None else max(1, min(t_len, int(block_len)))
        n_blocks = math.ceil(t_len / b_len)
        n_b = max(1, int(n_boot))
        rng = np.random.default_rng(int(seed))
        seed_idx = rng.integers(0, n_seeds, size=(n_b, n_seeds))
        starts = rng.integers(0, t_len, size=(n_b, n_blocks))
        offsets = np.arange(b_len, dtype=np.int64)[None, None, :]
        time_idx = ((starts[:, :, None] + offsets) % t_len).reshape(n_b, -1)[:, :t_len]
        boot_vals = arr[seed_idx[:, :, None], time_idx[:, None, :]]
        seed_means = np.mean(boot_vals, axis=1)
        stats = np.sum(seed_means, axis=1) if agg == "sum" else np.mean(seed_means, axis=1)
        return (float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)))
    raise ValueError(f"batch_deltas must be 1D or 2D, got {arr.ndim}D")


def _safe_mean(vals: list[float] | None) -> float:
    if not vals:
        return 0.0
    return float(np.mean(np.asarray(vals, dtype=np.float64)))


def compute_merchant_roi_summary(
    benchmark_name: str,
    unit_label: str,
    method_seed_values: dict[str, list[float]],
    peak_fdr_by_method: dict[str, float | None],
    guardrail_violations: int,
    mean_hot_ms: float,
    mean_delay_confidence: float,
    batch_lift_vs_rules: FloatArray | None = None,
    chargeback_rate_theseus: float | None = None,
    chargeback_rate_rules: float | None = None,
    peak_recovery_batches: float | None = None,
    sample_explanations: list[DecisionExplanation] | None = None,
    ope_eval_payload: tuple[FloatArray, FloatArray, IntArray, FloatArray, FloatArray] | None = None,
    sota_values: dict[str, float] | None = None,
    incrementality_proof: dict[str, Any] | None = None,
    data_provenance: str | None = None,
) -> MerchantROISummary:
    """Aggregate per-seed totals, bootstrap CIs, OPE Switch-DR check, and ROI metrics."""
    val_th = _safe_mean(method_seed_values.get("theseus"))
    val_rules = _safe_mean(method_seed_values.get("static_rules"))
    val_sml = _safe_mean(method_seed_values.get("static_ml"))
    val_rml = _safe_mean(method_seed_values.get("rolling_ml"))
    val_ol = _safe_mean(method_seed_values.get("online_linear"))

    lift_rules_abs = val_th - val_rules
    lift_rules_pct = 100.0 * lift_rules_abs / max(abs(val_rules), 1e-9)
    lift_sml_abs = val_th - val_sml
    lift_sml_pct = 100.0 * lift_sml_abs / max(abs(val_sml), 1e-9)

    if batch_lift_vs_rules is not None and np.asarray(batch_lift_vs_rules).size > 0:
        ci95 = paired_bootstrap_total_ci(batch_lift_vs_rules, agg="sum")
    else:
        ci95 = (lift_rules_abs, lift_rules_abs)

    sdr_val: float | None = None
    if ope_eval_payload is not None:
        pi_eval, q_hat, acts, rews, props = ope_eval_payload
        sdr_val = switch_dr_estimate(pi_eval, q_hat, acts, rews, props).value

    expl_dicts = tuple(e.to_dict() for e in (sample_explanations or []))
    return MerchantROISummary(
        benchmark_name=str(benchmark_name),
        unit_label=str(unit_label),
        theseus_total_value=val_th,
        static_rules_total_value=val_rules,
        static_ml_total_value=val_sml,
        rolling_ml_total_value=val_rml,
        online_linear_total_value=val_ol,
        lift_vs_rules_abs=lift_rules_abs,
        lift_vs_rules_pct=lift_rules_pct,
        lift_vs_rules_ci95=ci95,
        lift_vs_static_ml_abs=lift_sml_abs,
        lift_vs_static_ml_pct=lift_sml_pct,
        peak_fdr_theseus=peak_fdr_by_method.get("theseus"),
        peak_fdr_static_ml=peak_fdr_by_method.get("static_ml"),
        peak_fdr_online=peak_fdr_by_method.get("online_linear"),
        chargeback_rate_theseus=chargeback_rate_theseus,
        chargeback_rate_rules=chargeback_rate_rules,
        peak_recovery_batches=peak_recovery_batches,
        guardrail_violations=int(guardrail_violations),
        mean_hot_ms=float(mean_hot_ms),
        mean_delay_confidence=float(mean_delay_confidence),
        switch_dr_check=sdr_val,
        sample_explanations=expl_dicts,
        sota_values=dict(sota_values) if sota_values is not None else None,
        incrementality_proof=dict(incrementality_proof) if incrementality_proof is not None else None,
        data_provenance=data_provenance or "Benchmark Evaluation",
    )


def render_merchant_report_md(summaries: list[MerchantROISummary]) -> str:
    """Render a concise Markdown ROI report across commerce benchmarks."""
    lines = [
        "# Theseus Commerce & Payment ROI Summary",
        "",
        "| Benchmark | Theseus | Static Rules | Static ML | Lift vs Rules | 95% CI | Violations | Hot (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        ci_str = f"[{s.lift_vs_rules_ci95[0]:.2f}, {s.lift_vs_rules_ci95[1]:.2f}]"
        lines.append(
            f"| {s.benchmark_name} | {s.unit_label}{s.theseus_total_value:.2f} | "
            f"{s.unit_label}{s.static_rules_total_value:.2f} | {s.unit_label}{s.static_ml_total_value:.2f} | "
            f"{s.lift_vs_rules_abs:+.2f} ({s.lift_vs_rules_pct:+.1f}%) | {ci_str} | "
            f"{s.guardrail_violations} | {s.mean_hot_ms:.3f} |"
        )
    return "\n".join(lines)
