"""Guardrails, ghost-holdout incrementality proof, bootstrap CIs, and ROI reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from theseus.core.types import BoolArray, FloatArray, IntArray, MaskPredicateFn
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

    def to_dict(self) -> dict[str, Any]: ...

class BusinessGuardrailFilter:
    """Domain-agnostic external `ConstraintFilter` wrapping user-defined predicate rules."""

    reason: str

    def __init__(
        self, mask_fn: MaskPredicateFn, reason: str = "business_guardrail"
    ) -> None: ...
    def get_mask(self, X: FloatArray, num_outputs: int) -> BoolArray: ...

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
) -> tuple[float, float]: ...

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
) -> MerchantROISummary: ...

def render_merchant_report_md(summaries: list[MerchantROISummary]) -> str: ...
