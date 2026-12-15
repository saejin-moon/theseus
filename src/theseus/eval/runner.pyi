"""Unified evaluation, fair dev tuning, statistical tests, benchmark suites, and CLI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from theseus.core.types import FloatArray, TheseusConfig
from theseus.engine.config import AdaptiveConfig
from theseus.engine.explain import MerchantROISummary
from theseus.eval.benchmarks import LoggedBanditOPEBenchmark
from theseus.loops.mdp import MDPBenchmarkResult

@dataclass(frozen=True)
class RunMetrics:
    """Aggregate metrics for a single supervised benchmark run."""

    method: str
    stream: str
    seed: int
    mean_loss: float
    mean_acc: float
    post_shift_loss: float
    recovery_batches: float
    mean_hot_ms: float

@dataclass(frozen=True)
class BanditRunMetrics:
    """Aggregate metrics for a single contextual bandit benchmark run."""

    method: str
    stream: str
    seed: int
    mean_regret: float
    cum_regret: float
    mean_reward: float
    post_shift_regret: float
    recovery_batches: float
    mean_hot_ms: float
    switch_dr_rmse: float | None = None
    ips_rmse: float | None = None
    dr_rmse: float | None = None

@dataclass(frozen=True)
class ProdRunResult:
    """Aggregate metrics for a single commerce benchmark evaluation."""

    method: str
    benchmark: str
    seed: int
    total_value: float
    mean_value_per_tx: float
    mean_regret: float
    guardrail_violations: int
    peak_fdr: float | None
    chargeback_rate: float | None
    peak_recovery_batches: float | None
    mean_hot_ms: float
    mean_delay_confidence: float

# Statistical testing & recovery metrics
def exact_sign_permutation_p(
    deltas: FloatArray,
    seed: int = 0,
    n_perms: int = 4000,
) -> float: ...

def compute_post_shift_recovery(
    batch_losses: FloatArray,
    changepoint_steps: list[int],
    oracle_losses: FloatArray | None = None,
    margin: float = 0.12,
    max_horizon: int = 12,
) -> float: ...

def compute_peak_recovery(
    batch_regrets: list[float], peak_flags: list[bool]
) -> float | None: ...

# Strict causal dev-prefix hyperparameter tuning (Zero-Leakage Fairness Protocol)
def tune_bandit_baselines_dev(
    stream_key: str, max_rows: int = 25000
) -> tuple[dict[str, dict[str, Any]], int]: ...

def tune_prod_baselines_dev(
    b_key: str,
) -> tuple[dict[str, dict[str, Any]], int]: ...

def tune_zozo_baselines_prefix(
    bench: LoggedBanditOPEBenchmark,
    seed: int = 0,
    delay_batches: int = 0,
) -> tuple[dict[str, dict[str, Any]], int]: ...

# Suites
def run_supervised_suite(
    streams: list[str],
    seeds: int = 20,
    workers: int = 1,
    ablations: bool = False,
    tune_baselines: bool = False,
    max_rows: int | None = 25000,
    base_cfg: TheseusConfig | None = None,
    baselines: list[str] | None = None,
    output: Path | None = None,
) -> dict[str, Any]: ...

def run_bandit_suite(
    streams: list[str],
    seeds: int = 20,
    workers: int = 1,
    ablations: bool = False,
    tune_baselines: bool = True,
    max_rows: int | None = 25000,
    base_cfg: TheseusConfig | None = None,
    baselines: list[str] | None = None,
    output: Path | None = None,
) -> dict[str, Any]: ...

def run_prod_suite(
    benchmarks: list[str] | None = None,
    seeds: int = 3,
    include_ablations: bool = True,
    include_zozo: bool = True,
    full_zozo: bool = False,
    output_json: Path | None = None,
    output_md: Path | None = None,
) -> list[MerchantROISummary]: ...

def run_screen_d1(
    syn_seeds: int = 10,
    rw_seeds: int = 5,
    workers: int = 6,
) -> dict[str, Any]: ...

def run_sota_suite(
    syn_seeds: int = 10,
    rw_seeds: int = 5,
    workers: int = 6,
    max_rows: int = 25000,
) -> dict[str, Any]: ...

def run_ablate_d2(
    syn_seeds: int = 10,
    rw_seeds: int = 5,
    workers: int = 6,
) -> dict[str, Any]: ...

def run_mdp_suite(
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    horizon: int = 1600,
    theseus_configs: dict[str, AdaptiveConfig] | None = None,
) -> list[MDPBenchmarkResult]: ...

def run_zozo_ope_suite(
    subcampaign: Literal["all", "men", "women"] = "all",
    feature_mode: Literal["compact", "onehot"] = "onehot",
    full: bool = False,
    delay_batches: int = 0,
    seed: int = 0,
) -> dict[str, Any]: ...

def run_timing_suite(
    seeds: int = 3,
) -> dict[str, Any]: ...

def run_elec2_delay_sweep(
    delays: list[int] | None = None,
    seeds: int = 3,
    max_rows: int = 25000,
) -> dict[str, Any]: ...

def run_supervised_crosscheck(max_rows: int = 25000) -> dict[str, Any]: ...

def main() -> None: ...
