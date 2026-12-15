"""Multi-specialist supervised, bandit, and RL loops (`theseus.loops`)."""

from __future__ import annotations

from theseus.loops.bandit import (
    ActiveProbeAgent,
    BanditCandidate,
    BanditDecisionPacket,
    CorralArbiter,
    TheseusBanditLoop,
    log_barrier_omd_update,
)
from theseus.loops.mdp import MDPBenchmarkResult, TheseusMDPQAgent
from theseus.loops.supervised import (
    DecomposedCritic,
    FastResidualScoutAgent,
    InvariantAnchorAgent,
    MetaArbiter,
    RegimePoolAgent,
    TheseusLoop,
)

__all__ = [
    "ActiveProbeAgent",
    "BanditCandidate",
    "BanditDecisionPacket",
    "CorralArbiter",
    "DecomposedCritic",
    "FastResidualScoutAgent",
    "InvariantAnchorAgent",
    "MDPBenchmarkResult",
    "MetaArbiter",
    "RegimePoolAgent",
    "TheseusBanditLoop",
    "TheseusLoop",
    "TheseusMDPQAgent",
    "log_barrier_omd_update",
]
