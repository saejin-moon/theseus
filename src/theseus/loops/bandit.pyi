"""Phase 1B interactive contextual bandit loop, CORRAL arbiter, and Active Probe agent."""

from __future__ import annotations

from dataclasses import dataclass

from theseus.core.drift import BOCPDMonitor, CovariateShiftDetector
from theseus.core.memory import (
    BanditHistoricalStore,
    BanditRegimeBank,
    NonDeadlockingDelayQueue,
)
from theseus.core.types import (
    ActionMask,
    ConstraintFilter,
    FloatArray,
    IntArray,
    SpecialistOutput,
    TheseusConfig,
)

@dataclass(frozen=True)
class BanditCandidate:
    """Single isolated or residual-hybrid contextual bandit candidate policy."""

    name: str
    scores: FloatArray
    epistemic_var: FloatArray
    policy_probs: FloatArray
    components: tuple[str, ...]

def log_barrier_omd_update(
    p_prev: FloatArray,
    losses: FloatArray,
    eta: float,
) -> FloatArray: ...

class CorralArbiter:
    """Builds bandit candidates, composes unified mixture propensity, and updates via CORRAL."""

    num_arms: int
    config: TheseusConfig

    def __init__(self, num_arms: int, config: TheseusConfig) -> None: ...
    @property
    def weights(self) -> dict[str, float]: ...
    def build_candidates(
        self,
        anchor_out: SpecialistOutput,
        regime_out: SpecialistOutput | None,
        anchor_delta: SpecialistOutput | None,
        regime_delta: SpecialistOutput | None,
        scout_standalone: SpecialistOutput | None,
        mask: ActionMask | None = None,
    ) -> list[BanditCandidate]: ...
    def compose_unified_policy(
        self,
        candidates: list[BanditCandidate],
        p_probe: FloatArray | None,
        gamma: FloatArray | None,
        mask: ActionMask | None = None,
    ) -> tuple[FloatArray, FloatArray, str]: ...
    def on_regime_switch(self) -> None: ...
    def evaluate_candidate_ope(
        self,
        candidate: BanditCandidate,
        q_hat_pre: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> dict[str, float]: ...
    def update(
        self,
        candidates: list[BanditCandidate],
        q_hat_pre: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> dict[str, float]: ...

class ActiveProbeAgent:
    """Agent 4: Context-Space Epistemic Active Probe with adaptive bounded budget."""

    num_arms: int
    min_budget: float
    max_budget: float
    probe_temp: float

    def __init__(
        self,
        num_arms: int,
        min_budget: float = 0.015,
        max_budget: float = 0.08,
        probe_temp: float = 0.25,
    ) -> None: ...
    def propose(
        self,
        specialist_outputs: list[SpecialistOutput],
        reactive: object,
        mask: ActionMask | None = None,
    ) -> tuple[FloatArray, FloatArray]: ...

@dataclass(frozen=True)
class BanditDecisionPacket:
    """Immutable decision snapshot recorded at `t_decision` for delayed-feedback maturation."""

    t_decision: int
    X: FloatArray
    actions: IntArray
    propensities: FloatArray
    q_ensemble_pre: FloatArray
    candidates: list[BanditCandidate]
    selected_candidate: str
    hot_ms: float
    cov_shift_t: float = 0.0

class TheseusBanditLoop:
    """Domain-agnostic 3+1 rapid-adaptation contextual bandit loop (Phase 1B)."""

    num_arms: int
    config: TheseusConfig
    constraint_filter: ConstraintFilter | None
    store: BanditHistoricalStore
    bank: BanditRegimeBank
    bocpd: BOCPDMonitor
    cov_shift: CovariateShiftDetector
    probe_agent: ActiveProbeAgent
    arbiter: CorralArbiter
    delay_queue: NonDeadlockingDelayQueue[BanditDecisionPacket]

    def __init__(
        self,
        num_arms: int,
        config: TheseusConfig | None = None,
        constraint_filter: ConstraintFilter | None = None,
    ) -> None: ...
    def select_actions(
        self, X: FloatArray, t_decision: int | None = None
    ) -> BanditDecisionPacket: ...
    def queue_feedback(
        self, packet: BanditDecisionPacket, rewards: FloatArray
    ) -> None: ...
    def ingest_ready(self, max_t: int | None = None) -> int: ...
    def observe_feedback(
        self, packet: BanditDecisionPacket, rewards: FloatArray
    ) -> int: ...
    def flush_pending(self) -> int: ...
