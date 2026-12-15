"""Stateless differentiable math primitives, proper scoring rules, and MAP/Ridge solvers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize as sp_optimize
from scipy import special as sp_special

from theseus.core.types import (
    ActionMask,
    FloatArray,
    IntArray,
    TaskSpec,
    apply_action_mask,
    ensure_finite_array,
    ensure_finite_scalar,
    ensure_positive_scalar,
    validate_1d_float,
    validate_2d_float,
    validate_actions,
    validate_weights,
)


def softmax(logits: FloatArray) -> FloatArray:
    """Overflow-immune row-wise softmax."""
    arr = validate_2d_float(logits, name="logits", allow_1d=False)
    if arr.shape[0] == 0:
        return np.empty_like(arr)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def log_softmax(logits: FloatArray) -> FloatArray:
    """Overflow-immune row-wise log-softmax."""
    arr = validate_2d_float(logits, name="logits", allow_1d=False)
    if arr.shape[0] == 0:
        return np.empty_like(arr)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    log_sum = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - log_sum


def probs_to_logits(probs: FloatArray, eps: float = 1e-7) -> FloatArray:
    """Convert probability simplex rows to zero-centered log-odds logits."""
    arr = validate_2d_float(probs, name="probs", allow_1d=False)
    if arr.shape[0] == 0:
        return np.empty_like(arr)
    eps_f = ensure_positive_scalar(eps, name="eps")
    log_p = np.log(np.clip(arr, eps_f, 1.0))
    return log_p - np.mean(log_p, axis=1, keepdims=True)


def sigmoid(z: FloatArray) -> FloatArray:
    """Numerically stable elementwise logistic sigmoid."""
    arr = ensure_finite_array(z, name="z", dtype=np.float64)
    return np.asarray(sp_special.expit(arr), dtype=np.float64)


def logit(p: FloatArray, eps: float = 1e-4) -> FloatArray:
    """Clipped elementwise logit transform."""
    arr = ensure_finite_array(p, name="p", dtype=np.float64)
    eps_f = ensure_positive_scalar(eps, name="eps")
    clipped = np.clip(arr, eps_f, 1.0 - eps_f)
    return np.log(clipped / (1.0 - clipped))


def weighted_logloss(y: FloatArray, p: FloatArray, weights: FloatArray) -> float:
    """Weighted binary cross-entropy loss."""
    y_arr = validate_1d_float(y, name="y")
    n = y_arr.shape[0]
    p_arr = validate_1d_float(p, expected_len=n, name="p")
    w_arr = validate_weights(weights, n, name="weights")
    if n == 0 or w_arr is None:
        return 0.0
    w_sum = float(np.sum(w_arr))
    if w_sum <= 1e-15:
        return 0.0
    p_c = np.clip(p_arr, 1e-12, 1.0 - 1e-12)
    losses = -(y_arr * np.log(p_c) + (1.0 - y_arr) * np.log(1.0 - p_c))
    return float(np.sum(w_arr * losses) / w_sum)


def per_sample_loss(
    scores: FloatArray,
    y: np.ndarray,
    task_spec: TaskSpec,
    probs: FloatArray | None = None,
) -> FloatArray:
    """Per-sample proper loss: cross-entropy for classification, squared error for regression."""
    sc = validate_2d_float(scores, name="scores", allow_1d=False, expected_cols=task_spec.num_outputs)
    n = sc.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if task_spec.is_classification:
        y_int = validate_actions(y, n, task_spec.num_outputs, name="y")
        if probs is not None:
            pr = validate_2d_float(
                probs, name="probs", allow_1d=False, expected_cols=task_spec.num_outputs
            )
            if pr.shape[0] != n:
                raise ValueError(f"probs row count {pr.shape[0]} != {n}")
            chosen = np.clip(pr[np.arange(n), y_int], 1e-12, 1.0)
            return -np.log(chosen)
        lsm = log_softmax(sc)
        return -lsm[np.arange(n), y_int]
    y_f = validate_1d_float(y, expected_len=n, name="y")
    return (sc[:, 0] - y_f) ** 2


def classification_accuracy(probs: FloatArray, y: np.ndarray) -> float:
    """Top-1 classification accuracy."""
    pr = validate_2d_float(probs, name="probs", allow_1d=False)
    n = pr.shape[0]
    if n == 0:
        return 0.0
    y_int = validate_actions(y, n, pr.shape[1], name="y")
    return float(np.mean(np.argmax(pr, axis=1) == y_int))


def brier_score(probs: FloatArray, y: np.ndarray) -> float:
    """Multi-class Brier score `mean(sum_c (p_c - y_c)^2)`."""
    pr = validate_2d_float(probs, name="probs", allow_1d=False)
    n, c_dim = pr.shape
    if n == 0:
        return 0.0
    y_int = validate_actions(y, n, c_dim, name="y")
    one_hot = np.eye(c_dim, dtype=np.float64)[y_int]
    return float(np.mean(np.sum((pr - one_hot) ** 2, axis=1)))


def murphy_brier_decomposition(
    probs: FloatArray,
    y: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float, float, float]:
    """Murphy (1973) Brier decomposition: `(brier, reliability, resolution, uncertainty)`."""
    pr = validate_2d_float(probs, name="probs", allow_1d=False)
    n, c_dim = pr.shape
    if n == 0:
        return (0.0, 0.0, 0.0, 0.0)
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    y_int = validate_actions(y, n, c_dim, name="y")
    one_hot = np.eye(c_dim, dtype=np.float64)[y_int]
    brier = float(np.mean(np.sum((pr - one_hot) ** 2, axis=1)))

    rel = 0.0
    res = 0.0
    unc = 0.0
    inv_n = 1.0 / float(n)
    for c in range(c_dim):
        p_c = pr[:, c]
        y_c = one_hot[:, c]
        o_bar = float(np.mean(y_c))
        unc += o_bar * (1.0 - o_bar)
        bin_idx = np.clip((p_c * float(n_bins)).astype(np.int64), 0, n_bins - 1)
        counts = np.bincount(bin_idx, minlength=n_bins)
        sum_p = np.bincount(bin_idx, weights=p_c, minlength=n_bins)
        sum_y = np.bincount(bin_idx, weights=y_c, minlength=n_bins)
        active = counts > 0
        if np.any(active):
            cnt_a = counts[active].astype(np.float64)
            f_k = sum_p[active] / cnt_a
            o_k = sum_y[active] / cnt_a
            w_k = cnt_a * inv_n
            rel += float(np.sum(w_k * ((f_k - o_k) ** 2)))
            res += float(np.sum(w_k * ((o_k - o_bar) ** 2)))

    return (brier, rel, res, unc)


def compute_feature_stats(
    X: FloatArray,
    sample_weights: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Compute weighted feature mean and scale with `1.0` constant-feature fallback."""
    X_arr = validate_2d_float(X, name="X", allow_1d=False)
    n, d = X_arr.shape
    if n == 0:
        return np.zeros(d, dtype=np.float64), np.ones(d, dtype=np.float64)
    w = validate_weights(sample_weights, n, name="sample_weights")
    if w is None:
        mean = np.mean(X_arr, axis=0)
        var = np.mean((X_arr - mean[None, :]) ** 2, axis=0)
    else:
        w_sum = float(np.sum(w))
        if w_sum <= 1e-15:
            return np.zeros(d, dtype=np.float64), np.ones(d, dtype=np.float64)
        w_norm = w / w_sum
        mean = np.sum(X_arr * w_norm[:, None], axis=0)
        var = np.sum(((X_arr - mean[None, :]) ** 2) * w_norm[:, None], axis=0)
    scale = np.where(
        np.sqrt(np.maximum(var, 0.0)) < 1e-6,
        1.0,
        np.maximum(np.sqrt(np.maximum(var, 0.0)), np.maximum(1e-2, 1e-2 * np.abs(mean))),
    )
    return mean, scale


def _standardize(
    X: FloatArray,
    mean: FloatArray,
    scale: FloatArray,
    std_clip: float,
) -> FloatArray:
    s = np.maximum(scale, 1e-6)
    return np.clip((X - mean[None, :]) / s[None, :], -std_clip, std_clip)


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
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Transform weights, bias, and diagonal Hessian into `(target_mean, target_scale)` frame."""
        d = self.weights.shape[0]
        m_t = validate_1d_float(target_mean, expected_len=d, name="target_mean")
        s_t = validate_1d_float(target_scale, expected_len=d, name="target_scale")
        s_self = np.maximum(self.feature_scale, 1e-6)
        s_target = np.maximum(s_t, 1e-6)
        ratio = s_target / s_self
        w_t = ratio[:, None] * self.weights
        b_t = self.bias + ((m_t - self.feature_mean) / s_self) @ self.weights
        h_t = self.diag_hessian_w / (ratio[:, None] ** 2)
        return w_t, b_t, h_t

    def predict(
        self,
        X: FloatArray,
        offset: FloatArray | None = None,
        temper: bool = True,
    ) -> tuple[FloatArray, FloatArray]:
        """Predict raw/tempered scores and diagonal Laplace epistemic variance."""
        d, k_out = self.weights.shape
        X_arr = validate_2d_float(X, name="X", allow_1d=True, expected_cols=d)
        n = X_arr.shape[0]
        if n == 0:
            return np.empty((0, k_out), dtype=np.float64), np.empty((0, k_out), dtype=np.float64)
        X_std = _standardize(X_arr, self.feature_mean, self.feature_scale, self.std_clip)
        raw = X_std @ self.weights + self.bias[None, :]
        if offset is not None:
            off = validate_2d_float(offset, name="offset", allow_1d=False, expected_cols=k_out)
            if off.shape[0] != n:
                raise ValueError(f"offset row count {off.shape[0]} != {n}")
            raw = raw + off
        total_prec_w = np.maximum(self.diag_hessian_w + self.prior_precision_w, 1e-8)
        total_prec_b = np.maximum(self.diag_hessian_b + self.prior_precision_b, 1e-8)
        ep_var = (X_std**2) @ (1.0 / total_prec_w) + (1.0 / total_prec_b)[None, :]
        ep_var = np.maximum(ep_var, 0.0)
        if temper and self.task_spec.is_classification:
            scores = raw / np.sqrt(1.0 + (math.pi / 8.0) * ep_var)
        else:
            scores = raw
        return scores, ep_var

    def predict_probs(
        self,
        X: FloatArray,
        offset: FloatArray | None = None,
        temper: bool = True,
    ) -> FloatArray:
        """Predict calibrated probabilities (classification) or scores (regression)."""
        scores, _ = self.predict(X, offset=offset, temper=temper)
        if self.task_spec.is_classification:
            return softmax(scores)
        return scores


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
) -> LinearGLMModel:
    """Fit weighted Ridge (regression) or L-BFGS-B MAP GLM (classification) with diagonal Hessian."""
    X_arr = validate_2d_float(X, name="X", allow_1d=False)
    n, d = X_arr.shape
    k_out = task_spec.num_outputs
    l2_val = ensure_positive_scalar(l2, name="l2")
    clip_val = ensure_positive_scalar(std_clip, name="std_clip")

    mu_w = (
        np.zeros((d, k_out), dtype=np.float64)
        if prior_mean_w is None
        else validate_2d_float(prior_mean_w, name="prior_mean_w", expected_cols=k_out).copy()
    )
    if mu_w.shape[0] != d:
        raise ValueError(f"prior_mean_w shape {mu_w.shape} != ({d}, {k_out})")
    mu_b = (
        np.zeros(k_out, dtype=np.float64)
        if prior_mean_b is None
        else validate_1d_float(prior_mean_b, expected_len=k_out, name="prior_mean_b").copy()
    )

    prec_w = (
        np.full((d, k_out), max(l2_val, 1e-6), dtype=np.float64)
        if prior_precision_w is None
        else validate_2d_float(prior_precision_w, name="prior_precision_w", expected_cols=k_out).copy()
    )
    if prec_w.shape[0] != d or np.any(prec_w <= 0.0):
        raise ValueError("prior_precision_w must match (d, k_out) and be > 0")
    prec_b = (
        np.full(k_out, max(l2_val * 0.1, 1e-6), dtype=np.float64)
        if prior_precision_b is None
        else validate_1d_float(prior_precision_b, expected_len=k_out, name="prior_precision_b").copy()
    )
    if np.any(prec_b <= 0.0):
        raise ValueError("prior_precision_b must be > 0")

    w_obs = (
        np.ones(n, dtype=np.float64)
        if sample_weights is None
        else validate_weights(sample_weights, n, name="sample_weights")
    )
    assert w_obs is not None

    if feature_mean is not None and feature_scale is not None:
        f_mean = validate_1d_float(feature_mean, expected_len=d, name="feature_mean").copy()
        f_scale = validate_1d_float(feature_scale, expected_len=d, name="feature_scale").copy()
        f_scale = np.where(f_scale < 1e-6, 1.0, f_scale)
    else:
        f_mean, f_scale = compute_feature_stats(X_arr, sample_weights=w_obs)

    w_sum = float(np.sum(w_obs))
    if n == 0 or w_sum <= 1e-15:
        return LinearGLMModel(
            weights=mu_w,
            bias=mu_b,
            diag_hessian_w=np.zeros((d, k_out), dtype=np.float64),
            diag_hessian_b=np.zeros(k_out, dtype=np.float64),
            prior_precision_w=prec_w,
            prior_precision_b=prec_b,
            n_effective=0.0,
            task_spec=task_spec,
            feature_mean=f_mean,
            feature_scale=f_scale,
            std_clip=clip_val,
        )

    X_std = _standardize(X_arr, f_mean, f_scale, clip_val)
    off = (
        np.zeros((n, k_out), dtype=np.float64)
        if offset is None
        else validate_2d_float(offset, name="offset", expected_cols=k_out)
    )
    if off.shape[0] != n:
        raise ValueError(f"offset row count {off.shape[0]} != {n}")

    n_eff = float((w_sum**2) / max(float(np.sum(w_obs**2)), 1e-15))

    if not task_spec.is_classification:
        y_f = validate_1d_float(y, expected_len=n, name="y") - off[:, 0]
        X_aug = np.hstack([X_std, np.ones((n, 1), dtype=np.float64)])
        lam = np.concatenate([prec_w[:, 0], [prec_b[0]]])
        mu = np.concatenate([mu_w[:, 0], [mu_b[0]]])
        gram = (X_aug.T * w_obs[None, :]) @ X_aug + np.diag(lam)
        rhs = (X_aug.T * w_obs[None, :]) @ y_f + lam * mu
        theta = np.linalg.solve(gram, rhs)
        w_opt = theta[:d, None]
        b_opt = theta[d : d + 1]
        diag_h_w = ((X_std**2).T @ w_obs)[:, None]
        diag_h_b = np.array([w_sum], dtype=np.float64)
        return LinearGLMModel(
            weights=w_opt,
            bias=b_opt,
            diag_hessian_w=diag_h_w,
            diag_hessian_b=diag_h_b,
            prior_precision_w=prec_w,
            prior_precision_b=prec_b,
            n_effective=n_eff,
            task_spec=task_spec,
            feature_mean=f_mean,
            feature_scale=f_scale,
            std_clip=clip_val,
        )

    y_int = validate_actions(y, n, k_out, name="y")
    one_hot = np.eye(k_out, dtype=np.float64)[y_int]
    w_s = w_obs / w_sum
    prec_w_s = prec_w / w_sum
    prec_b_s = prec_b / w_sum
    idx_rows = np.arange(n)

    def _obj_and_grad(params: FloatArray) -> tuple[float, FloatArray]:
        w_mat = params[: d * k_out].reshape(d, k_out)
        b_vec = params[d * k_out :]
        logits = X_std @ w_mat + b_vec[None, :] + off
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        sum_exp = np.sum(exp_s, axis=1, keepdims=True)
        probs = exp_s / sum_exp
        log_probs = shifted - np.log(sum_exp)

        nll = -float(np.sum(w_s * log_probs[idx_rows, y_int]))
        dw = w_mat - mu_w
        db = b_vec - mu_b
        reg = 0.5 * float(np.sum(prec_w_s * (dw**2)) + np.sum(prec_b_s * (db**2)))

        res = (probs - one_hot) * w_s[:, None]
        grad_w = X_std.T @ res + prec_w_s * dw
        grad_b = np.sum(res, axis=0) + prec_b_s * db
        grad = np.concatenate([grad_w.ravel(), grad_b])
        return nll + reg, grad

    theta0 = np.concatenate([mu_w.ravel(), mu_b])
    res_opt = sp_optimize.minimize(
        _obj_and_grad,
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max(int(max_iter), 1), "ftol": 1e-11, "gtol": 1e-7},
    )
    w_opt = res_opt.x[: d * k_out].reshape(d, k_out)
    b_opt = res_opt.x[d * k_out :]
    logits_fit = X_std @ w_opt + b_opt[None, :] + off
    probs_fit = softmax(logits_fit)
    p_var = probs_fit * (1.0 - probs_fit)
    diag_h_w = (X_std**2).T @ (w_obs[:, None] * p_var)
    diag_h_b = np.sum(w_obs[:, None] * p_var, axis=0)
    return LinearGLMModel(
        weights=w_opt,
        bias=b_opt,
        diag_hessian_w=diag_h_w,
        diag_hessian_b=diag_h_b,
        prior_precision_w=prec_w,
        prior_precision_b=prec_b,
        n_effective=n_eff,
        task_spec=task_spec,
        feature_mean=f_mean,
        feature_scale=f_scale,
        std_clip=clip_val,
    )


class RandomFourierProjection:
    """Domain-agnostic Random Fourier Feature map with automatic input standardization."""

    input_dim: int
    rff_dim: int
    gamma: float

    def __init__(
        self, input_dim: int, rff_dim: int, gamma: float = 0.5, seed: int = 0
    ) -> None:
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}")
        if rff_dim < 0:
            raise ValueError(f"rff_dim must be >= 0, got {rff_dim}")
        self.input_dim = int(input_dim)
        self.rff_dim = int(rff_dim)
        self.gamma = ensure_positive_scalar(gamma, name="gamma")
        rng = np.random.default_rng(int(seed))
        if self.rff_dim > 0:
            self._weights = rng.normal(
                0.0, math.sqrt(2.0 * self.gamma), size=(self.input_dim, self.rff_dim)
            )
            self._biases = rng.uniform(0.0, 2.0 * math.pi, size=(self.rff_dim,))
        else:
            self._weights = np.empty((self.input_dim, 0), dtype=np.float64)
            self._biases = np.empty(0, dtype=np.float64)

    def transform(self, X: FloatArray) -> FloatArray:
        X_arr = validate_2d_float(X, name="X", allow_1d=True, expected_cols=self.input_dim)
        if self.rff_dim == 0:
            return X_arr.copy()
        if X_arr.shape[0] == 0:
            return np.empty((0, self.input_dim + self.rff_dim), dtype=np.float64)
        X_clip = np.clip(X_arr, -8.0, 8.0)
        scale = math.sqrt(2.0 / float(self.rff_dim))
        rff_feats = scale * np.cos(X_clip @ self._weights + self._biases[None, :])
        return np.hstack([X_arr, rff_feats])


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
    ) -> tuple[FloatArray, FloatArray]:
        d = self.thetas.shape[1] - 1
        X_arr = validate_2d_float(X, name="X", allow_1d=True, expected_cols=d)
        n = X_arr.shape[0]
        if n == 0:
            return (
                np.empty((0, self.num_arms), dtype=np.float64),
                np.empty((0, self.num_arms), dtype=np.float64),
            )
        X_std = _standardize(X_arr, self.feature_mean, self.feature_scale, self.std_clip)
        phi = np.hstack([X_std, np.ones((n, 1), dtype=np.float64)])
        scores = phi @ self.thetas.T
        if offset is not None:
            off = validate_2d_float(offset, name="offset", expected_cols=self.num_arms)
            if off.shape[0] != n:
                raise ValueError(f"offset row count {off.shape[0]} != {n}")
            scores = scores + off
        ep_var = np.einsum("ni,aij,nj->na", phi, self.inv_grams, phi)
        ep_var = np.maximum(ep_var, 0.0)
        return scores, ep_var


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
) -> ContextualArmModel:
    """Fit disjoint per-arm Ridge reward model with intercept penalty floor `max(l2*0.1, 1e-4)`."""
    if num_arms < 1:
        raise ValueError(f"num_arms must be >= 1, got {num_arms}")
    X_arr = validate_2d_float(X, name="X", allow_1d=False)
    n, d = X_arr.shape
    a_arr = validate_actions(actions, n, num_arms, name="actions")
    r_arr = validate_1d_float(rewards, expected_len=n, name="rewards")
    l2_val = ensure_positive_scalar(l2, name="l2")
    clip_val = ensure_positive_scalar(std_clip, name="std_clip")
    w_arr = validate_weights(sample_weights, n, name="sample_weights")

    if offset_for_chosen is not None:
        off = validate_1d_float(offset_for_chosen, expected_len=n, name="offset_for_chosen")
        r_target = r_arr - off
    else:
        r_target = r_arr

    if feature_mean is not None and feature_scale is not None:
        f_mean = validate_1d_float(feature_mean, expected_len=d, name="feature_mean").copy()
        f_scale = validate_1d_float(feature_scale, expected_len=d, name="feature_scale").copy()
        f_scale = np.where(f_scale < 1e-6, 1.0, f_scale)
    else:
        f_mean, f_scale = compute_feature_stats(X_arr, sample_weights=w_arr)

    p = d + 1
    if prior_thetas is not None:
        prior_t = validate_2d_float(prior_thetas, name="prior_thetas", expected_cols=p).copy()
        if prior_t.shape[0] != num_arms:
            raise ValueError(f"prior_thetas rows {prior_t.shape[0]} != {num_arms}")
    else:
        prior_t = np.zeros((num_arms, p), dtype=np.float64)

    lam_diag = np.concatenate(
        [np.full(d, max(l2_val, 1e-4), dtype=np.float64), [max(l2_val * 0.1, 1e-4)]]
    )
    lam_mat = np.diag(lam_diag)
    inv_lam_mat = np.diag(1.0 / lam_diag)

    thetas = prior_t.copy()
    inv_grams = np.broadcast_to(inv_lam_mat, (num_arms, p, p)).copy()
    arm_counts = np.zeros(num_arms, dtype=np.float64)

    if n == 0:
        return ContextualArmModel(
            thetas=thetas,
            inv_grams=inv_grams,
            arm_counts=arm_counts,
            feature_mean=f_mean,
            feature_scale=f_scale,
            num_arms=num_arms,
            std_clip=clip_val,
        )

    X_std = _standardize(X_arr, f_mean, f_scale, clip_val)
    phi = np.hstack([X_std, np.ones((n, 1), dtype=np.float64)])

    for a in range(num_arms):
        idx = a_arr == a
        if not np.any(idx):
            continue
        phi_a = phi[idx]
        r_a = r_target[idx]
        if w_arr is not None:
            w_a = w_arr[idx]
            cnt = float(np.sum(w_a))
            if cnt <= 1e-15:
                continue
            gram = lam_mat + (phi_a.T * w_a[None, :]) @ phi_a
            rhs = lam_diag * prior_t[a] + phi_a.T @ (w_a * r_a)
            arm_counts[a] = cnt
        else:
            gram = lam_mat + phi_a.T @ phi_a
            rhs = lam_diag * prior_t[a] + phi_a.T @ r_a
            arm_counts[a] = float(phi_a.shape[0])
        thetas[a] = np.linalg.solve(gram, rhs)
        inv_grams[a] = np.linalg.inv(gram)

    return ContextualArmModel(
        thetas=thetas,
        inv_grams=inv_grams,
        arm_counts=arm_counts,
        feature_mean=f_mean,
        feature_scale=f_scale,
        num_arms=num_arms,
        std_clip=clip_val,
    )


def reward_scores_to_policy(
    scores: FloatArray,
    epistemic_var: FloatArray,
    ucb_beta: float = 0.6,
    temperature: float = 0.15,
    mask: ActionMask | None = None,
) -> FloatArray:
    """Convert reward scores + epistemic variance into a masked Boltzmann-UCB policy."""
    sc = validate_2d_float(scores, name="scores", allow_1d=False)
    ev = validate_2d_float(
        epistemic_var, name="epistemic_var", allow_1d=False, expected_cols=sc.shape[1]
    )
    if ev.shape[0] != sc.shape[0]:
        raise ValueError(f"epistemic_var row count {ev.shape[0]} != {sc.shape[0]}")
    if np.any(ev < 0.0):
        raise ValueError("epistemic_var must be >= 0.0")
    beta = ensure_finite_scalar(ucb_beta, name="ucb_beta")
    temp = ensure_positive_scalar(temperature, name="temperature")
    if sc.shape[0] == 0:
        return np.empty_like(sc)
    ucb = sc + beta * np.sqrt(ev)
    if mask is not None:
        ucb, _ = apply_action_mask(ucb, None, mask)
    probs = softmax(ucb / temp)
    if mask is not None:
        _, probs = apply_action_mask(ucb, probs, mask)
    assert probs is not None
    return probs
