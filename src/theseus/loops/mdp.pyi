"""Stabilized multi-step non-stationary RL agent (`TheseusMDPQAgent`)."""

from __future__ import annotations

from dataclasses import dataclass

from theseus.core.types import FloatArray
from theseus.engine.adaptive import TheseusEngine
from theseus.engine.config import AdaptiveConfig

@dataclass(frozen=True)
class MDPBenchmarkResult:
    """Evaluation metrics for an RL agent on multi-step MDP benchmarks."""

    method: str
    seed: int
    mean_reward: float
    post_shift_reward: float
    total_reward: float
    mean_hot_ms: float

class TheseusMDPQAgent:
    """Stabilized Double-Q + Polyak Target + BOCPD-Synced Multi-Step RL Agent."""

    num_actions: int
    gamma: float
    batch_size: int
    target_tau: float
    bocpd_sync_thresh: float
    reward_clip: float
    engine: TheseusEngine

    def __init__(
        self,
        num_actions: int,
        gamma: float = 0.90,
        batch_size: int = 16,
        target_tau: float = 0.35,
        bocpd_sync_thresh: float = 0.35,
        reward_clip: float = 5.0,
        config: AdaptiveConfig | None = None,
        seed: int = 0,
    ) -> None: ...
    @property
    def hard_sync_count(self) -> int: ...
    def select_action(self, state: FloatArray) -> tuple[int, float]: ...
    def observe_transition(
        self,
        state: FloatArray,
        action: int,
        reward: float,
        next_state: FloatArray,
    ) -> None: ...
    def flush(self) -> None: ...
