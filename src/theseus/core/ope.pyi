"""Counterfactual Off-Policy Evaluation (OPE) estimators: IPS, SNIPS, DM, DR, Switch-DR."""

from __future__ import annotations

from dataclasses import dataclass

from theseus.core.types import FloatArray, IntArray

@dataclass(frozen=True)
class OPEResult:
    """Counterfactual policy value estimate and effective-sample-size diagnostics."""

    value: float
    se: float
    ess: float
    switch_fraction: float

def effective_sample_size(weights: FloatArray) -> float: ...
def ips_estimate(
    pi_eval: FloatArray,
    actions: IntArray,
    rewards: FloatArray,
    propensities: FloatArray,
) -> OPEResult: ...
def snips_estimate(
    pi_eval: FloatArray,
    actions: IntArray,
    rewards: FloatArray,
    propensities: FloatArray,
) -> OPEResult: ...
def dm_estimate(pi_eval: FloatArray, q_hat: FloatArray) -> OPEResult: ...
def dr_estimate(
    pi_eval: FloatArray,
    q_hat: FloatArray,
    actions: IntArray,
    rewards: FloatArray,
    propensities: FloatArray,
) -> OPEResult: ...
def switch_dr_estimate(
    pi_eval: FloatArray,
    q_hat: FloatArray,
    actions: IntArray,
    rewards: FloatArray,
    propensities: FloatArray,
    tau_switch: float = 10.0,
) -> OPEResult: ...
