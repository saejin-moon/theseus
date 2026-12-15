"""Phase 1A prequential supervised rapid-adaptation specialists, arbiter, critic, and loop."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from theseus.core.drift import (
    BidirectionalTransferConflict,
    BOCPDMonitor,
    BOCPDState,
    CovariateShiftDetector,
    TransferConflictResult,
)
from theseus.core.math import LinearGLMModel
from theseus.core.memory import HistoricalStore, RegimeBank, RegimeEntry
from theseus.core.types import (
    ActionMask,
    ConstraintFilter,
    DataBatch,
    FloatArray,
    GlobalCritiquePacket,
    HybridCandidate,
    LoopStepRecord,
    ReactiveCritiquePacket,
    SpecialistOutput,
    TaskSpec,
    TheseusConfig,
)

class InvariantAnchorAgent:
    """Agent 1: Strictly stateless cross-regime invariant learner over finalized coarse eras."""

    task_spec: TaskSpec
    config: TheseusConfig

    def __init__(self, task_spec: TaskSpec, config: TheseusConfig) -> None: ...
    def fit(
        self,
        eras: list[tuple[int, FloatArray, np.ndarray]],
        critique: GlobalCritiquePacket,
    ) -> LinearGLMModel: ...
    def predict(self, model: LinearGLMModel, X: FloatArray) -> SpecialistOutput: ...

class RegimePoolAgent:
    """Agent 2: Stateless predictor delegating to the active `RegimeBank` specialist."""

    task_spec: TaskSpec

    def __init__(self, task_spec: TaskSpec) -> None: ...
    def predict(
        self,
        active_entry: RegimeEntry | None,
        X: FloatArray,
        fallback_output: SpecialistOutput,
    ) -> SpecialistOutput: ...

class FastResidualScoutAgent:
    """Agent 3: Strictly stateless dynamic-base logit/score residual specialist."""

    task_spec: TaskSpec
    config: TheseusConfig

    def __init__(self, task_spec: TaskSpec, config: TheseusConfig) -> None: ...
    def fit_residual(
        self,
        X_recent: FloatArray,
        y_recent: np.ndarray,
        base_scores_recent: FloatArray,
        reactive: ReactiveCritiquePacket,
        batch_size_hint: int = 20,
    ) -> LinearGLMModel: ...
    def fit_standalone(
        self,
        X_recent: FloatArray,
        y_recent: np.ndarray,
        reactive: ReactiveCritiquePacket,
        batch_size_hint: int = 20,
    ) -> LinearGLMModel: ...
    def predict_delta(
        self,
        residual_model: LinearGLMModel,
        X: FloatArray,
        name: str = "scout_delta",
    ) -> SpecialistOutput: ...
    def predict_standalone(
        self,
        standalone_model: LinearGLMModel,
        X: FloatArray,
    ) -> SpecialistOutput: ...

class MetaArbiter:
    """Builds isolated + structural hybrid candidates and combines via Fixed-Share + KL inertia."""

    task_spec: TaskSpec
    config: TheseusConfig

    def __init__(self, task_spec: TaskSpec, config: TheseusConfig) -> None: ...
    @property
    def weights(self) -> dict[str, float]: ...
    def reset_gate(self) -> None: ...
    def build_candidates(
        self,
        X_feat: FloatArray,
        anchor_out: SpecialistOutput,
        regime_out: SpecialistOutput | None,
        anchor_delta: SpecialistOutput | None,
        regime_delta: SpecialistOutput | None,
        scout_standalone: SpecialistOutput | None,
        mask: ActionMask | None = None,
    ) -> list[HybridCandidate]: ...
    def combine(
        self,
        candidates: list[HybridCandidate],
        mask: ActionMask | None = None,
    ) -> tuple[FloatArray, FloatArray | None, str]: ...
    def update(
        self,
        X_feat: FloatArray,
        y: np.ndarray,
        candidates: list[HybridCandidate],
    ) -> dict[str, float]: ...

class DecomposedCritic:
    """Evaluates candidates in paired fashion and routes strictly firewalled critiques."""

    task_spec: TaskSpec
    config: TheseusConfig

    def __init__(self, task_spec: TaskSpec, config: TheseusConfig) -> None: ...
    def compute_loo_attributions(
        self,
        y: np.ndarray,
        candidates: list[HybridCandidate],
        weights: dict[str, float],
        ensemble_loss: float,
    ) -> dict[str, float]: ...
    def build_global_critique(
        self,
        finalized_eras: list[tuple[int, FloatArray, np.ndarray]],
        anchor_model: LinearGLMModel | None,
        reactive_recency_decay: float | None = None,
    ) -> GlobalCritiquePacket: ...
    def has_era_baseline(self, era_id: int) -> bool: ...
    def register_era_baseline(self, era_id: int, baseline_loss: float) -> None: ...
    def clear_era_baselines(self) -> None: ...
    def evaluate_and_build_reactive_critique(
        self,
        ensemble_scores: FloatArray,
        ensemble_probs: FloatArray | None,
        y: np.ndarray,
        candidates: list[HybridCandidate],
        weights: dict[str, float],
        bocpd_state: BOCPDState,
        covariate_shift: float,
        conflict_result: TransferConflictResult,
        active_regime_id: int | None,
    ) -> tuple[float, float | None, ReactiveCritiquePacket]: ...

class TheseusLoop:
    """Domain-agnostic prequential rapid-adaptation supervised loop (Phase 1A)."""

    task_spec: TaskSpec
    config: TheseusConfig
    constraint_filter: ConstraintFilter | None
    store: HistoricalStore
    bank: RegimeBank
    bocpd: BOCPDMonitor
    cov_shift: CovariateShiftDetector
    conflict_detector: BidirectionalTransferConflict
    anchor_agent: InvariantAnchorAgent
    regime_agent: RegimePoolAgent
    scout_agent: FastResidualScoutAgent
    arbiter: MetaArbiter
    critic: DecomposedCritic

    def __init__(
        self,
        task_spec: TaskSpec,
        config: TheseusConfig | None = None,
        constraint_filter: ConstraintFilter | None = None,
        feature_fn: Callable[[FloatArray], FloatArray] | None = None,
    ) -> None: ...
    def transform_features(self, X_raw: FloatArray) -> FloatArray: ...
    def set_feature_fn(self, feature_fn: Callable[[FloatArray], FloatArray]) -> None: ...
    def predict_batch(
        self, X_raw: FloatArray
    ) -> tuple[FloatArray, FloatArray | None, list[HybridCandidate], str]: ...
    def update_batch(
        self,
        batch: DataBatch,
        ens_scores: FloatArray,
        ens_probs: FloatArray | None,
        candidates: list[HybridCandidate],
        selected_candidate: str,
    ) -> LoopStepRecord: ...
    def run_stream(
        self, batches: Iterable[DataBatch], label_delay_batches: int = 0
    ) -> list[LoopStepRecord]: ...
