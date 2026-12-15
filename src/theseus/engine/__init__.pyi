"""Unified adaptive engine package (`theseus.engine`)."""

from __future__ import annotations

from theseus.engine.adaptive import TheseusEngine
from theseus.engine.backbone import (
    AutoCVController,
    GBDTLeafProjector,
    PluggableSlowBackbone,
)
from theseus.engine.config import (
    AdaptiveConfig,
    CrossMerchantPrior,
    DecisionExplanation,
    DecisionPacket,
    SupervisedPacket,
)
from theseus.engine.explain import (
    BusinessGuardrailFilter,
    IncrementalityProof,
    MerchantROISummary,
    compute_merchant_roi_summary,
    paired_bootstrap_total_ci,
    render_merchant_report_md,
)
from theseus.engine.residual import (
    DormantImmuneMemory,
    IMMBankConfig,
    IMMMultiTimescaleBank,
    ImmuneBCell,
    ImmuneMemoryConfig,
    LagCalibrationGate,
    LagGateConfig,
    OnlineResidualConfig,
    OnlineResidualModel,
    PendingGramTracker,
)

__all__ = [
    "AdaptiveConfig",
    "AutoCVController",
    "BusinessGuardrailFilter",
    "CrossMerchantPrior",
    "DecisionExplanation",
    "DecisionPacket",
    "DormantImmuneMemory",
    "GBDTLeafProjector",
    "IMMBankConfig",
    "IMMMultiTimescaleBank",
    "ImmuneBCell",
    "ImmuneMemoryConfig",
    "IncrementalityProof",
    "LagCalibrationGate",
    "LagGateConfig",
    "MerchantROISummary",
    "OnlineResidualConfig",
    "OnlineResidualModel",
    "PendingGramTracker",
    "PluggableSlowBackbone",
    "SupervisedPacket",
    "TheseusEngine",
    "compute_merchant_roi_summary",
    "paired_bootstrap_total_ci",
    "render_merchant_report_md",
]
