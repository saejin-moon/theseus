"""Pluggable slow backbone (Ridge/RFF/LGBM), GBDT leaf co-activation projector, and Auto-CV."""

from __future__ import annotations

from typing import Any

from theseus.core.types import ExpertType, FloatArray, IntArray
from theseus.engine.config import AdaptiveConfig

class GBDTLeafProjector:
    """Fast GBDT leaf-index co-activation embedding via randomized SVD lookup table."""

    embed_dim: int
    seed: int

    def __init__(self, embed_dim: int = 8, seed: int = 0) -> None: ...
    @property
    def is_fitted(self) -> bool: ...
    def fit_from_boosters(
        self,
        boosters: list[Any | None],
        X_raw: FloatArray,
        num_leaves_bound: int | None = None,
    ) -> bool: ...
    def transform(
        self,
        boosters: list[Any | None],
        X_raw: FloatArray,
        precomputed_leaves: dict[int, IntArray] | None = None,
    ) -> FloatArray: ...

class AutoCVController:
    """Tracks outlier-clamped MSE or sparse-binary Bernoulli deviance across experts."""

    def __init__(
        self,
        initial_expert: ExpertType = "ridge",
        leaf_active: bool = False,
    ) -> None: ...
    @property
    def active_expert(self) -> ExpertType: ...
    @property
    def leaf_active(self) -> bool: ...
    @property
    def cv_rows(self) -> int: ...
    @property
    def using_deviance(self) -> bool | None: ...
    def reset_leaf(self) -> None: ...
    def update(
        self,
        err_ridge: FloatArray,
        err_lgbm: FloatArray,
        err_leaf: FloatArray | None,
        scale: float,
        n_obs: int,
        has_any_lgbm: bool,
        leaf_fitted: bool,
        cv_halflife_rows: float,
        cv_min_rows: int,
        cv_hysteresis: float,
        use_fast_auto: bool,
        auto_min_dwell_batches: int,
        auto_binary_cv_deviance: bool,
        is_sparse_binary_rewards: bool,
        rewards: FloatArray | None = None,
        valid_mask: Any = None,
    ) -> None: ...
    def record_refit(self, switched_recently: bool, max_shift_prob: float) -> None: ...
    def recommended_refit_interval(
        self,
        base_every: int,
        max_shift_prob: float,
        conf_rows: int,
        has_any_lgbm: bool,
        use_fast_auto: bool,
        adaptive_backoff: bool,
        high_dim: bool = False,
    ) -> int: ...
    def should_throttle_nl_shadow(self, use_fast_auto: bool) -> bool: ...

class PluggableSlowBackbone:
    """Slow backbone supporting `ridge`, `lgbm`, `rff`, and `auto` OOS/deviance-gated promotion."""

    num_arms: int
    feature_dim: int
    config: AdaptiveConfig
    refit_count: int

    def __init__(
        self, num_arms: int, feature_dim: int, config: AdaptiveConfig
    ) -> None: ...
    @property
    def param_dim(self) -> int: ...
    @property
    def theta(self) -> FloatArray: ...
    @property
    def lgbm_boosters(self) -> list[Any | None]: ...
    def has_any_lgbm(self) -> bool: ...
    def has_any_res_booster(self) -> bool: ...
    def backbone_phi(self, X_std: FloatArray) -> FloatArray: ...
    def update_ridge(
        self,
        X_std: FloatArray,
        actions: IntArray | None,
        targets: FloatArray,
        sample_weights: FloatArray | None = None,
        gamma: float = 1.0,
    ) -> None: ...
    def rebuild_ridge(
        self,
        X_std_all: FloatArray,
        actions: IntArray | None,
        targets: FloatArray,
        sample_weights: FloatArray | None = None,
    ) -> None: ...
    def refit_tree_residuals(
        self,
        X_raw: FloatArray,
        X_std: FloatArray,
        actions: IntArray | None,
        targets: FloatArray,
    ) -> None: ...
    def predict_tree_residual(self, X_raw: FloatArray) -> FloatArray | None: ...
    def refit_nonlinear(
        self,
        X_raw: FloatArray,
        X_std: FloatArray,
        actions: IntArray | None,
        targets: FloatArray,
        update_live_ridge: bool = True,
        sample_weights: FloatArray | None = None,
        is_sparse_binary: bool = False,
        force_cv: bool = True,
    ) -> list[int]: ...
    def predict_ridge_only(
        self, X_std: FloatArray
    ) -> tuple[FloatArray, FloatArray]: ...
    def predict_ridge_with_pending(
        self, X_std: FloatArray, pend_gram: FloatArray | None
    ) -> tuple[FloatArray, FloatArray]: ...
    def predict_ridge_chosen(
        self, X_std: FloatArray, actions: IntArray
    ) -> FloatArray: ...
    def predict_chosen_lgbm(
        self,
        X_raw: FloatArray,
        actions: IntArray,
        ridge_chosen: FloatArray,
        precomputed_leaves: dict[int, IntArray] | None = None,
    ) -> FloatArray: ...
    def predict(
        self,
        X_raw: FloatArray,
        X_std: FloatArray,
        pend_gram: FloatArray | None = None,
        precomputed_leaves: dict[int, IntArray] | None = None,
    ) -> tuple[FloatArray, FloatArray]: ...
