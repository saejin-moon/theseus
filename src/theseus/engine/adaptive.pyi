"""Unified adaptive production & research engine (`TheseusEngine`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from theseus.core.drift import BOCPDMonitor
from theseus.core.memory import NonDeadlockingDelayQueue
from theseus.core.types import (
    BoolArray,
    ConstraintFilter,
    DecisionSnapshot,
    FloatArray,
    IntArray,
)
from theseus.engine.config import (
    AdaptiveConfig,
    DecisionPacket,
    SupervisedPacket,
)
from theseus.engine.explain import IncrementalityProof

class TheseusEngine:
    """Unified adaptive non-stationary bandit, candidate-slate, and supervised engine."""

    config: AdaptiveConfig
    num_arms: int
    constraint_filter: ConstraintFilter | None
    bocpd: BOCPDMonitor
    delay_queue: NonDeadlockingDelayQueue[DecisionSnapshot]
    total_guardrail_interventions: int

    def __init__(
        self,
        config: AdaptiveConfig,
        constraint_filter: ConstraintFilter | None = None,
    ) -> None: ...
    def select_actions(
        self,
        X: FloatArray,
        t_decision: int | None = None,
        explain: bool = False,
        valid_mask: BoolArray | None = None,
        entity_ids: Sequence[str] | None = None,
        baseline_actions: IntArray | None = None,
    ) -> DecisionPacket: ...
    def select_candidate_actions(
        self,
        X_shared: FloatArray | None,
        Z_candidates: FloatArray,
        t_decision: int | None = None,
        explain: bool = False,
        valid_mask: BoolArray | None = None,
        entity_ids: Sequence[str] | None = None,
        baseline_actions: IntArray | None = None,
        candidate_names: Sequence[str] | None = None,
    ) -> DecisionPacket: ...
    def predict_supervised(
        self,
        X: FloatArray,
        t_decision: int | None = None,
        task_type: Literal["regression", "classification"] = "classification",
    ) -> SupervisedPacket: ...
    def observe_supervised(
        self,
        packet: SupervisedPacket,
        y: Any,
        task_type: Literal["regression", "classification"] = "classification",
    ) -> None: ...
    def queue_feedback(self, packet: DecisionPacket, rewards: FloatArray) -> None: ...
    def queue_logged_feedback(
        self,
        packet: DecisionPacket,
        logged_actions: IntArray,
        logged_rewards: FloatArray,
    ) -> None: ...
    def ingest_ready(self, max_t: int | None = None) -> int: ...
    def observe_feedback(self, packet: DecisionPacket, rewards: FloatArray) -> int: ...
    def observe_feedback_batch(
        self, items: Sequence[tuple[DecisionPacket, FloatArray]]
    ) -> int: ...
    def observe_logged_feedback(
        self,
        packet: DecisionPacket,
        logged_actions: IntArray,
        logged_rewards: FloatArray,
    ) -> int: ...
    def flush_pending(self) -> int: ...
    @property
    def active_expert(self) -> str: ...
    @property
    def leaf_active(self) -> bool: ...
    @property
    def delay_confidence(self) -> float: ...
    @property
    def g_lag(self) -> float: ...
    @property
    def backbone_refits(self) -> int: ...
    @property
    def backbone_generation(self) -> int: ...
    @property
    def immune_germinations(self) -> int: ...
    @property
    def last_changepoint_prob(self) -> float: ...
    def incrementality_proof(self) -> IncrementalityProof: ...
    def to_state_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        constraint_filter: ConstraintFilter | None = None,
    ) -> TheseusEngine: ...
