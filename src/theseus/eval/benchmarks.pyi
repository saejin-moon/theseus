"""Unified supervised, contextual bandit, RL MDP, commerce (P1-P8), and OPE benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from theseus.core.types import (
    BoolArray,
    ConstraintFilter,
    DataBatch,
    FloatArray,
    IntArray,
    MaskPredicateFn,
    TaskSpec,
)
from theseus.engine.config import CrossMerchantPrior

@dataclass(frozen=True)
class BenchmarkStream:
    """Supervised non-stationary benchmark stream."""

    name: str
    task_spec: TaskSpec
    batches: list[DataBatch]
    changepoint_steps: list[int]
    label_delay_batches: int = 0
    oracle_losses: FloatArray | None = None
    regime_ids: IntArray | None = None

@dataclass(frozen=True)
class BanditBatch:
    """Single batch of a simulated or semi-synthetic contextual bandit benchmark."""

    X: FloatArray
    expected_rewards: FloatArray
    realized_rewards: FloatArray
    optimal_actions: IntArray
    optimal_rewards: FloatArray
    regime_id: int = 0
    timestamps: FloatArray | None = None

    @property
    def batch_size(self) -> int: ...

@dataclass(frozen=True)
class BanditBenchmark:
    """Contextual bandit benchmark stream with counterfactual rewards."""

    name: str
    num_arms: int
    batches: list[BanditBatch]
    changepoint_steps: list[int]
    label_delay_batches: int = 0

@dataclass(frozen=True)
class CommerceBatch:
    """Single batch of a commerce/payment decision benchmark."""

    X: FloatArray
    expected_rewards: FloatArray
    realized_rewards: FloatArray
    valid_mask: BoolArray
    baseline_actions: IntArray
    optimal_valid_rewards: FloatArray
    is_peak_event: bool = False
    is_legitimate: BoolArray | None = None
    decline_arm_idx: int | None = None
    fraud_slip_probs: tuple[float, ...] | None = None

    @property
    def batch_size(self) -> int: ...

@dataclass(frozen=True)
class CommerceBenchmark:
    """End-to-end commerce/payment benchmark specification."""

    name: str
    unit_label: str
    num_arms: int
    feature_names: tuple[str, ...]
    arm_names: tuple[str, ...]
    batches: list[CommerceBatch]
    delay_batches: int
    guardrail_mask_fn: MaskPredicateFn
    guardrail_reason: str = "margin_or_risk_guardrail"

@dataclass(frozen=True)
class LoggedBanditBatch:
    """Logged contextual bandit batch for counterfactual OPE evaluation."""

    X: FloatArray
    actions: IntArray
    rewards: FloatArray
    propensities: FloatArray
    valid_mask: BoolArray

    @property
    def batch_size(self) -> int: ...

@dataclass(frozen=True)
class LoggedBanditOPEBenchmark:
    """Real logged-bandit OPE benchmark (e.g., ZOZOTOWN Open Bandit Dataset)."""

    name: str
    num_arms: int
    feature_names: tuple[str, ...]
    arm_names: tuple[str, ...]
    batches: list[LoggedBanditBatch]
    delay_batches: int = 0
    total_rows: int = 0
    n_dev_prefix_batches: int = 0
    logging_ctr: float = 0.0
    guardrail_filter: ConstraintFilter | None = None

@dataclass(frozen=True)
class MDPStepResult:
    """Single environment transition for multi-step MDP benchmarks."""

    next_state: FloatArray
    reward: float
    regime_id: int

class SeasonalInventoryPricingMDP:
    """Multi-step non-stationary RL environment (seasonal inventory & dynamic pricing)."""

    num_arms: int
    state_dim: int

    def __init__(self, seed: int = 0, horizon: int = 480) -> None: ...
    def reset(self) -> FloatArray: ...
    def step(self, action: int) -> MDPStepResult: ...

# Supervised streams
def generate_controlled_chaos_stream(
    scenario: str = "abrupt_recurring",
    seed: int = 0,
    batch_size: int = 25,
    era_batches: int = 16,
    noise_rate: float = 0.12,
    n_features: int = 12,
    n_invariant: int = 4,
) -> BenchmarkStream: ...

def load_insects_stream(
    variant: str = "abrupt_balanced",
    batch_size: int = 100,
    max_rows: int | None = 25000,
) -> BenchmarkStream: ...

def load_elec2_stream(
    delay_steps: int = 24,
    batch_size: int = 24,
    max_rows: int | None = 12000,
) -> BenchmarkStream: ...

# Bandit streams
def generate_switching_bandit(
    scenario: str = "abrupt_recurring",
    seed: int = 0,
    num_arms: int = 5,
    n_features: int = 10,
    n_invariant: int = 3,
    batch_size: int = 30,
    era_batches: int = 16,
    reward_noise_std: float = 0.12,
    delay_batches: int = 0,
) -> BanditBenchmark: ...

def load_insects_bandit(
    variant: str = "abrupt_balanced",
    batch_size: int = 100,
    max_rows: int | None = 25000,
) -> BanditBenchmark: ...

def load_elec2_bandit(
    delay_steps: int = 24,
    batch_size: int = 24,
    max_rows: int | None = 25000,
) -> BanditBenchmark: ...

def make_bandit_benchmark(
    stream_key: str,
    seed: int = 0,
    max_rows: int | None = 25000,
) -> BanditBenchmark: ...

def load_bike_sharing_bandit(
    batch_size: int = 48,
    delay_batches: int = 1,
    seed: int = 0,
    cache_dir: Path | None = None,
) -> BanditBenchmark: ...

# Commerce benchmarks (P1-P8) & ZOZOTOWN OPE
def load_uci_online_retail_benchmark(
    batch_size: int = 160,
    max_invoices: int | None = None,
    seed: int = 0,
    cache_dir: Path | None = None,
) -> CommerceBenchmark: ...

def generate_shopify_offer_benchmark(
    seed: int = 0,
    n_days: int = 180,
    batch_size: int = 32,
    delay_days: int = 3,
) -> CommerceBenchmark: ...

def generate_stripe_payment_benchmark(
    seed: int = 0,
    n_days: int = 180,
    batch_size: int = 36,
    delay_days: int = 14,
) -> CommerceBenchmark: ...

def load_zozo_open_bandit_dataset(
    max_rows: int = 30_000,
    full: bool = False,
    batch_size: int = 250,
    local_full_dir: Path | None = None,
    cache_dir: Path | None = None,
    subcampaign: Literal["all", "men", "women"] = "all",
    feature_mode: Literal["compact", "onehot"] = "compact",
    local_zip_path: Path | None = None,
) -> LoggedBanditOPEBenchmark: ...

def load_uci_online_shoppers_benchmark(
    batch_size: int = 96,
    seed: int = 0,
    cache_dir: Path | None = None,
) -> CommerceBenchmark: ...

def load_uci_credit_default_benchmark(
    batch_size: int = 120,
    seed: int = 0,
    cache_dir: Path | None = None,
) -> CommerceBenchmark: ...

def generate_smb_low_volume_stress_benchmark(
    seed: int = 0,
    n_days: int = 180,
    batch_size: int = 15,
    delay_days: int = 14,
) -> CommerceBenchmark: ...

def build_smb_peer_cohort_prior(
    exclude_seed: int,
    n_peers: int = 4,
    n_days: int = 120,
    batch_size: int = 15,
    delay_days: int = 14,
    ridge_l2: float = 1.0,
    effective_obs_per_arm: float = 45.0,
    peer_base_seed: int = 9100,
) -> CrossMerchantPrior: ...

def generate_ad_creative_landing_routing_benchmark(
    seed: int = 0,
    n_days: int = 180,
    batch_size: int = 36,
    delay_days: int = 7,
) -> CommerceBenchmark: ...

def make_commerce_benchmark(b_key: str, seed: int = 0) -> CommerceBenchmark: ...
