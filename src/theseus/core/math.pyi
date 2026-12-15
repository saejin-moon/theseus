"""Stateless differentiable math primitives, proper scoring rules, and MAP/Ridge solvers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from theseus.core.types import ActionMask, FloatArray, IntArray, TaskSpec

def softmax(logits: FloatArray) -> FloatArray: ...
def log_softmax(logits: FloatArray) -> FloatArray: ...
def probs_to_logits(probs: FloatArray, eps: float = 1e-7) -> FloatArray: ...
def sigmoid(z: FloatArray) -> FloatArray: ...
def logit(p: FloatArray, eps: float = 1e-4) -> FloatArray: ...
def weighted_logloss(y: FloatArray, p: FloatArray, weights: FloatArray) -> float: ...
def per_sample_loss(
    scores: FloatArray,
    y: np.ndarray,
    task_spec: TaskSpec,
    probs: FloatArray | None = None,
) -> FloatArray: ...
def classification_accuracy(probs: FloatArray, y: np.ndarray) -> float: ...
def brier_score(probs: FloatArray, y: np.ndarray) -> float: ...
def murphy_brier_decomposition(
    probs: FloatArray,
    y: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float, float, float]: ...
def compute_feature_stats(
    X: FloatArray,
    sample_weights: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]: ...

@dataclass(frozen=True)
class LinearGLMModel:
    """Immutable stateless fitted MAP GLM model with diagonal Hessian and MacKay tempering."""

    weights: FloatArray
    bias: FloatArray
    diag_hessian_w: FloatArray
    diag_hessian_b: FloatArray
    prior_precision_w: FloatArray
    prior_precision_b: FloatArray
    n_effective: float
    task_spec: TaskSpec
    feature_mean: FloatArray
    feature_scale: FloatArray
    std_clip: float = 8.0

    def transform_to_frame(
        self,
        target_mean: FloatArray,
        target_scale: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray]: ...
    def predict(
        self,
        X: FloatArray,
        offset: FloatArray | None = None,
        temper: bool = True,
    ) -> tuple[FloatArray, FloatArray]: ...
    def predict_probs(
        self,
        X: FloatArray,
        offset: FloatArray | None = None,
        temper: bool = True,
    ) -> FloatArray: ...

def fit_glm_map(
    X: FloatArray,
    y: np.ndarray,
    task_spec: TaskSpec,
    l2: float = 1.0,
    sample_weights: FloatArray | None = None,
    offset: FloatArray | None = None,
    prior_mean_w: FloatArray | None = None,
    prior_mean_b: FloatArray | None = None,
    prior_precision_w: FloatArray | None = None,
    prior_precision_b: FloatArray | None = None,
    feature_mean: FloatArray | None = None,
    feature_scale: FloatArray | None = None,
    max_iter: int = 50,
    std_clip: float = 8.0,
) -> LinearGLMModel: ...

class RandomFourierProjection:
    """Domain-agnostic Random Fourier Feature map with automatic input standardization."""

    input_dim: int
    rff_dim: int
    gamma: float

    def __init__(
        self, input_dim: int, rff_dim: int, gamma: float = 0.5, seed: int = 0
    ) -> None: ...
    def transform(self, X: FloatArray) -> FloatArray: ...

@dataclass(frozen=True)
class ContextualArmModel:
    """Immutable stateless disjoint per-arm Ridge reward model with inverse Gram matrices."""

    thetas: FloatArray
    inv_grams: FloatArray
    arm_counts: FloatArray
    feature_mean: FloatArray
    feature_scale: FloatArray
    num_arms: int
    std_clip: float = 8.0

    def predict(
        self,
        X: FloatArray,
        offset: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray]: ...

def fit_contextual_arm_model(
    X: FloatArray,
    actions: IntArray,
    rewards: FloatArray,
    num_arms: int,
    l2: float = 1.0,
    sample_weights: FloatArray | None = None,
    offset_for_chosen: FloatArray | None = None,
    feature_mean: FloatArray | None = None,
    feature_scale: FloatArray | None = None,
    prior_thetas: FloatArray | None = None,
    std_clip: float = 8.0,
) -> ContextualArmModel: ...

def reward_scores_to_policy(
    scores: FloatArray,
    epistemic_var: FloatArray,
    ucb_beta: float = 0.6,
    temperature: float = 0.15,
    mask: ActionMask | None = None,
) -> FloatArray: ...
