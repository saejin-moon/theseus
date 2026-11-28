"""Theseus `prod` branch: Occam's Razor explainable decision engine for SMB / mid-market
commerce and payment workflows (Shopify / Stripe plugins).
"""

from theseus.prod.engine import (
    BusinessGuardrailFilter,
    CrossMerchantPrior,
    DecisionExplanation,
    DelayCalibratedLinearResidual,
    IncrementalityProof,
    OfflineLightGBMBackbone,
    ProdConfig,
    ProdDecisionBatch,
    TheseusProdEngine,
)
from theseus.prod.leaf import ProdGBDTLeafProjector
from theseus.prod.reporting import (
    MerchantROISummary,
    compute_merchant_roi_summary,
    render_merchant_report_md,
)

__all__ = [
    "BusinessGuardrailFilter",
    "CrossMerchantPrior",
    "DecisionExplanation",
    "DelayCalibratedLinearResidual",
    "IncrementalityProof",
    "MerchantROISummary",
    "OfflineLightGBMBackbone",
    "ProdConfig",
    "ProdDecisionBatch",
    "ProdGBDTLeafProjector",
    "TheseusProdEngine",
    "compute_merchant_roi_summary",
    "render_merchant_report_md",
]
