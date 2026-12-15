"""Online residual learners, IMM bank, dormant immune memory, lag gate, and pending grams."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from theseus.core.types import FloatArray, IntArray
from theseus.engine.config import CrossMerchantPrior

@dataclass
class OnlineResidualConfig:
    """Configuration for `OnlineResidualModel` (all half-lives in rows for batch invariance)."""

    residual_l2: float = 1.0
    halflife_rows: float = 80.0
    shift_halflife_rows: float = 20.0
    use_wolf: bool = True
    wolf_c: float = 3.5
    clamp_sigma_mult: float = 4.0
    use_dof_halflife: bool = True
    dof_ref: float = 64.0

class OnlineResidualModel:
    """Per-arm prior-anchored discounted linear residual with BOCPD-gated WoLF."""

    num_arms: int
    feature_dim: int
    config: OnlineResidualConfig

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        config: OnlineResidualConfig | None = None,
        prior: CrossMerchantPrior | None = None,
        prior_strength: float = 1.0,
    ) -> None: ...
    @property
    def delta_weights(self) -> FloatArray: ...
    @property
    def precision_matrices(self) -> FloatArray: ...
    @property
    def prior_precision(self) -> FloatArray: ...
    @property
    def innovation_var(self) -> float: ...
    @property
    def innovation_std(self) -> float: ...
    @property
    def sigma_initialized(self) -> bool: ...
    def reset_arms(self, arms: Sequence[int]) -> None: ...
    def warm_start_prior(
        self,
        delta_prior: FloatArray,
        strength: float = 1.0,
        precision_prior: FloatArray | None = None,
    ) -> None: ...
    def init_from_cohort_prior(
        self, prior: CrossMerchantPrior, prior_strength: float = 1.0
    ) -> None: ...
    def predict(
        self, phi: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...
    def predict_with_pending(
        self, phi: FloatArray, pend_gram: FloatArray | None
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...
    def predict_chosen_mean(self, phi: FloatArray, actions: IntArray) -> FloatArray: ...
    def effective_halflife_rows(self) -> float: ...
    def compute_robust_bocpd_signal(
        self,
        phi: FloatArray,
        actions: IntArray | None,
        e_targets: FloatArray,
        disable_wolf: bool = False,
    ) -> float: ...
    def update(
        self,
        phi: FloatArray,
        actions: IntArray,
        e_targets: FloatArray,
        shift_prob: float = 0.0,
        only_arms: Sequence[int] | None = None,
        update_sigma: bool = True,
        extra_weights: FloatArray | None = None,
        disable_wolf: bool = False,
        halflife_mult: float = 1.0,
    ) -> tuple[float, FloatArray]: ...
    def update_supervised_multioutput(
        self,
        phi: FloatArray,
        e_targets_2d: FloatArray,
        shift_prob: float = 0.0,
        only_arms: Sequence[int] | None = None,
        update_sigma: bool = True,
        extra_weights_2d: FloatArray | None = None,
        disable_wolf: bool = False,
        halflife_mult: float = 1.0,
    ) -> tuple[float, FloatArray]: ...

@dataclass
class IMMBankConfig:
    """Configuration for `IMMMultiTimescaleBank`."""

    halflives_rows: tuple[float, ...] = (320.0, 80.0, 15.0)
    stay_prob: float = 0.94
    mode_floor: float = 0.02
    residual_l2: float = 1.0
    use_wolf: bool = True
    wolf_c: float = 3.5
    clamp_sigma_mult: float = 4.0
    use_dof_halflife: bool = True
    dof_ref: float = 64.0

class IMMMultiTimescaleBank:
    """Deterministic K-mode Interacting Multiple Model residual filter bank."""

    num_arms: int
    feature_dim: int
    config: IMMBankConfig

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        config: IMMBankConfig | None = None,
    ) -> None: ...
    @property
    def mode_probs(self) -> FloatArray: ...
    @property
    def delta_weights(self) -> FloatArray: ...
    @property
    def innovation_var(self) -> float: ...
    @property
    def innovation_std(self) -> float: ...
    @property
    def sigma_initialized(self) -> bool: ...
    def reset_arms(self, arms: Sequence[int]) -> None: ...
    def warm_start_prior(
        self,
        delta_prior: FloatArray,
        strength: float = 1.0,
        precision_prior: FloatArray | None = None,
    ) -> None: ...
    def predict(
        self, phi: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...
    def predict_with_pending(
        self, phi: FloatArray, pend_gram: FloatArray | None
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...
    def predict_chosen_mean(self, phi: FloatArray, actions: IntArray) -> FloatArray: ...
    def effective_halflife_rows(self) -> float: ...
    def compute_robust_bocpd_signal(
        self,
        phi: FloatArray,
        actions: IntArray | None,
        e_targets: FloatArray,
        disable_wolf: bool = False,
    ) -> float: ...
    def update(
        self,
        phi: FloatArray,
        actions: IntArray,
        e_targets: FloatArray,
        shift_prob: float = 0.0,
        only_arms: Sequence[int] | None = None,
        update_sigma: bool = True,
        extra_weights: FloatArray | None = None,
        disable_wolf: bool = False,
        halflife_mult: float = 1.0,
    ) -> tuple[float, FloatArray]: ...
    def update_supervised_multioutput(
        self,
        phi: FloatArray,
        e_targets_2d: FloatArray,
        shift_prob: float = 0.0,
        only_arms: Sequence[int] | None = None,
        update_sigma: bool = True,
        extra_weights_2d: FloatArray | None = None,
        disable_wolf: bool = False,
        halflife_mult: float = 1.0,
    ) -> tuple[float, FloatArray]: ...

@dataclass
class ImmuneMemoryConfig:
    """Configuration for `DormantImmuneMemory`."""

    max_cells: int = 12
    bf_threshold: float = 20.0
    min_regime_batches: int = 4
    min_delta_norm: float = 0.08
    bet_lambda: float = 0.35
    cfar_margin: float = 0.06
    merge_cosine_thresh: float = 0.90

@dataclass
class ImmuneBCell:
    """Dormant historical regime snapshot (zero inference weight until E-value germinates)."""

    cell_id: int
    delta: FloatArray
    context_mean: FloatArray
    created_step: int
    last_used_step: int
    log_e: float = 0.0
    germinations: int = 0

class DormantImmuneMemory:
    """Zero-leakage dormant regime memory with anytime-valid SPRT/E-value germination."""

    num_arms: int
    param_dim: int
    config: ImmuneMemoryConfig
    total_germinations: int

    def __init__(
        self,
        num_arms: int,
        param_dim: int,
        config: ImmuneMemoryConfig | None = None,
    ) -> None: ...
    @property
    def num_cells(self) -> int: ...
    @property
    def max_e_value(self) -> float: ...
    def maybe_snapshot(
        self,
        delta: FloatArray,
        context_mean: FloatArray,
        regime_batches: int,
        step: int,
    ) -> bool: ...
    def evaluate_and_germinate(
        self,
        phi: FloatArray,
        actions: IntArray | None,
        e_targets: FloatArray,
        live_pred: FloatArray,
        noise_var: float,
        step: int,
        shift_hint: float = 0.0,
    ) -> FloatArray | None: ...

@dataclass
class LagGateConfig:
    """Configuration for `LagCalibrationGate`."""

    use_lag_gate: bool = True
    gate_halflife_rows: float = 120.0
    gate_prior_weight: float = 10.0
    gate_init: float = 0.7

class LagCalibrationGate:
    """Row-count-normalized dimensionless Lag-tau James-Stein shrinkage gate `g_lag in [0, 1]`."""

    config: LagGateConfig

    def __init__(self, config: LagGateConfig | None = None) -> None: ...
    @property
    def g_lag(self) -> float: ...
    def update(
        self,
        pred_base: FloatArray,
        pred_fast: FloatArray,
        rewards: FloatArray,
        innovation_std: float,
    ) -> float: ...

class PendingGramTracker:
    """OrderedDict-backed bounded in-flight pending Gram tracker (zero silent gram drift)."""

    def __init__(self, internal_arms: int, max_queue: int = 64) -> None: ...
    def __len__(self) -> int: ...
    def initialize(self, p_base: int, p_res: int, p_res_nl: int | None) -> None: ...
    def push(
        self,
        pend_id: int,
        g_b: FloatArray,
        g_r: FloatArray,
        g_r_nl: FloatArray | None,
    ) -> None: ...
    def pop(self, pend_id: int | None) -> None: ...
    def reset_nl(self) -> None: ...
    def realign_logged(
        self,
        pend_id: Any,
        X_raw: FloatArray,
        logged_actions: IntArray,
        meta: dict[str, Any],
        leaf_gen: int,
        compute_fn: Callable[
            [FloatArray, IntArray, bool],
            tuple[FloatArray, FloatArray, FloatArray | None],
        ],
    ) -> None: ...
    def active_grams(
        self, enabled: bool
    ) -> tuple[FloatArray | None, FloatArray | None]: ...
    def active_nl_gram(self, enabled: bool) -> FloatArray | None: ...
