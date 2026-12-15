"""Streaming non-stationarity monitors: BOCPD, Covariate Shift, and Transfer Conflict."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from theseus.core.math import ContextualArmModel, LinearGLMModel
from theseus.core.types import FloatArray, IntArray, TaskSpec

@dataclass(frozen=True)
class BOCPDState:
    """Output summary from a single BOCPD observation update."""

    changepoint_prob: float
    p_r0: float
    expected_run_length: float
    map_run_length: int

class BOCPDMonitor:
    """Truncated O(R_max) Adams & MacKay (2007) Student-t Normal-Inverse-Gamma BOCPD."""

    hazard: float
    max_run_length: int
    short_horizon: int

    def __init__(
        self,
        hazard: float = ...,
        max_run_length: int = 250,
        short_horizon: int = 3,
        mu0: float = 0.0,
        kappa0: float = 0.5,
        alpha0: float = 2.0,
        beta0: float = 0.5,
        ema_window: int = 100,
    ) -> None: ...
    def reset(self) -> None: ...
    @property
    def active_length(self) -> int: ...
    @property
    def run_length_posterior(self) -> FloatArray: ...
    @property
    def estimated_std(self) -> float: ...
    def update(self, raw_value: float) -> BOCPDState: ...

class CovariateShiftDetector:
    """Streaming covariate shift detector (standardized RMS KL divergence proxy)."""

    ref_alpha: float

    def __init__(self, ref_alpha: float = 0.02) -> None: ...
    def reset(self) -> None: ...
    def score_and_update(self, X_batch: FloatArray) -> float: ...

@dataclass(frozen=True)
class TransferConflictResult:
    """Outcome of Model-Agnostic Cross-Fitted Bidirectional Transfer Conflict test."""

    triggered: bool
    old_degradation: float
    new_improvement: float
    conflict_score: float
    new_oos_loss: float = ...

class BidirectionalTransferConflict:
    """Model-agnostic structural contradiction detector with 2-fold OOS cross-fitting."""

    tau: float
    z_threshold: float
    l2: float

    def __init__(
        self, tau: float = 0.08, z_threshold: float = 1.645, l2: float = 1.0
    ) -> None: ...
    def evaluate(
        self,
        old_X: FloatArray,
        old_y: np.ndarray,
        new_X: FloatArray,
        new_y: np.ndarray,
        old_model: LinearGLMModel,
        new_model: LinearGLMModel,
        task_spec: TaskSpec,
    ) -> TransferConflictResult: ...

def bandit_bidirectional_transfer_conflict(
    old_X: FloatArray,
    old_a: IntArray,
    old_r: FloatArray,
    new_X: FloatArray,
    new_a: IntArray,
    new_r: FloatArray,
    old_model: ContextualArmModel,
    new_model: ContextualArmModel,
    num_arms: int,
    tau: float = 0.012,
    z_threshold: float = 1.645,
    l2: float = 1.2,
) -> TransferConflictResult: ...
