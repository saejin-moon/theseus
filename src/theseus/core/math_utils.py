"""Shared differentiable math primitives, unified (N, K_out) MAP/Laplace-Fisher solver
with MacKay Bayesian logit tempering, proper scoring rules, and Murphy Brier decomposition.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from theseus.core.types import TaskSpec


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise numerically stable softmax for (N, C) logits."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v, axis=1, keepdims=True)


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise numerically stable log-softmax for (N, C) logits."""
    return logits - logsumexp(logits, axis=1, keepdims=True)


def probs_to_logits(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Convert (N, C) probabilities to zero-mean log-odds logits."""
    clipped = np.clip(probs, eps, 1.0 - eps)
    log_p = np.log(clipped)
    return log_p - np.mean(log_p, axis=1, keepdims=True)


def per_sample_loss(
    scores: np.ndarray,
    y: np.ndarray,
    task_spec: TaskSpec,
    probs: np.ndarray | None = None,
) -> np.ndarray:
    """Compute strictly proper per-sample loss: cross-entropy (classification) or MSE (regression)."""
    n = scores.shape[0]
    if task_spec.is_classification:
        y_int = np.asarray(y, dtype=np.int64).reshape(-1)
        if probs is not None:
            p_true = np.clip(probs[np.arange(n), y_int], 1e-12, 1.0)
            return -np.log(p_true)
        lsm = log_softmax(scores)
        return -lsm[np.arange(n), y_int]
    y_mat = np.asarray(y, dtype=np.float64).reshape(n, task_spec.num_outputs)
    return np.mean((scores - y_mat) ** 2, axis=1)


def classification_accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    """Top-1 classification accuracy."""
    y_int = np.asarray(y, dtype=np.int64).reshape(-1)
    preds = np.argmax(probs, axis=1)
    return float(np.mean(preds == y_int))


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    """Multiclass / binary Brier score: mean_i sum_c (p_{i,c} - 1[y_i = c])^2."""
    n, c = probs.shape
    y_int = np.asarray(y, dtype=np.int64).reshape(-1)
    one_hot = np.zeros((n, c), dtype=np.float64)
    one_hot[np.arange(n), y_int] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def murphy_brier_decomposition(
    probs: np.ndarray,
    y: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float, float, float]:
    """Multiclass / binary Murphy (1973) Brier decomposition:
    Brier = Reliability - Resolution + Uncertainty (summed across classes).
    """
    n, c = probs.shape
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    y_int = np.asarray(y, dtype=np.int64).reshape(-1)
    one_hot = np.zeros((n, c), dtype=np.float64)
    one_hot[np.arange(n), y_int] = 1.0

    rel_total = 0.0
    res_total = 0.0
    unc_total = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    for k in range(c):
        p_k = np.clip(probs[:, k], 0.0, 1.0)
        o_k = one_hot[:, k]
        o_bar = float(np.mean(o_k))
        unc_total += o_bar * (1.0 - o_bar)

        bin_idx = np.clip(np.digitize(p_k, edges[1:-1], right=False), 0, n_bins - 1)
        for b in range(n_bins):
            mask = bin_idx == b
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            w = cnt / n
            p_bar_b = float(np.mean(p_k[mask]))
            o_bar_b = float(np.mean(o_k[mask]))
            rel_total += w * (p_bar_b - o_bar_b) ** 2
            res_total += w * (o_bar_b - o_bar) ** 2

    bs = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return bs, float(rel_total), float(res_total), float(unc_total)


@dataclass(frozen=True)
class LinearGLMModel:
    """Immutable stateless fitted MAP GLM model with exact diagonal Hessian / Fisher info
    and MacKay (1992) Bayesian logit tempering against OOD feature extrapolation spikes.
    """

    weights: np.ndarray  # shape (d, K_out)
    bias: np.ndarray  # shape (K_out,)
    diag_hessian_w: np.ndarray  # shape (d, K_out)
    diag_hessian_b: np.ndarray  # shape (K_out,)
    prior_precision_w: np.ndarray  # shape (d, K_out)
    prior_precision_b: np.ndarray  # shape (K_out,)
    n_effective: float
    task_spec: TaskSpec
    feature_mean: np.ndarray  # shape (d,)
    feature_scale: np.ndarray  # shape (d,)
    std_clip: float = 8.0

    def transform_to_frame(
        self,
        target_mean: np.ndarray,
        target_scale: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact affine coordinate transform of (weights, bias, diag_hessian_w) into
        `(target_mean, target_scale)` standardized space so cross-regime priors are frame-consistent.
        """
        ratio = target_scale / np.maximum(self.feature_scale, 1e-6)
        w_t = self.weights * ratio[:, None]
        shift = (target_mean - self.feature_mean) / np.maximum(self.feature_scale, 1e-6)
        b_t = self.bias + shift @ self.weights
        h_t = self.diag_hessian_w * (ratio[:, None] ** 2)
        return w_t, b_t, h_t

    def predict(
        self,
        X: np.ndarray,
        offset: np.ndarray | None = None,
        temper: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores, epistemic_var) both of shape (N, K_out)."""
        X_std = np.clip((X - self.feature_mean) / self.feature_scale, -self.std_clip, self.std_clip)
        raw_scores = X_std @ self.weights + self.bias[None, :]

        # Diagonal Laplace posterior variance: Var(x^T w_c + b_c)
        post_prec_w = np.maximum(self.diag_hessian_w + self.prior_precision_w, 1e-6)
        post_prec_b = np.maximum(self.diag_hessian_b + self.prior_precision_b, 1e-6)
        epistemic_var = (X_std**2) @ (1.0 / post_prec_w) + (1.0 / post_prec_b)[None, :]
        epistemic_var = np.maximum(epistemic_var, 1e-9)

        if self.task_spec.is_classification and temper:
            # MacKay (1992) Laplace probit tempering prevents OOD feature-spike log-loss explosions
            scores = raw_scores / np.sqrt(1.0 + (np.pi / 8.0) * epistemic_var)
        else:
            scores = raw_scores

        if offset is not None:
            scores = scores + offset
        return scores, epistemic_var

    def predict_probs(
        self,
        X: np.ndarray,
        offset: np.ndarray | None = None,
        temper: bool = True,
    ) -> np.ndarray:
        scores, _ = self.predict(X, offset=offset, temper=temper)
        if not self.task_spec.is_classification:
            raise ValueError("predict_probs called on regression model")
        return softmax(scores)


def compute_feature_stats(
    X: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute numerically stable weighted feature mean and robust standard deviation floor."""
    if X.shape[0] == 0:
        d = X.shape[1]
        return np.zeros(d, dtype=np.float64), np.ones(d, dtype=np.float64)
    if sample_weights is None:
        mean = np.mean(X, axis=0)
        var = np.mean((X - mean) ** 2, axis=0)
    else:
        w = np.maximum(np.asarray(sample_weights, dtype=np.float64), 0.0)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            mean = np.mean(X, axis=0)
            var = np.mean((X - mean) ** 2, axis=0)
        else:
            w_norm = w / w_sum
            mean = w_norm @ X
            var = w_norm @ ((X - mean) ** 2)
    raw_scale = np.sqrt(np.maximum(var, 0.0))
    # Prevent near-constant local features (e.g., Elec2 daily date) from amplifying tiny shifts 1000x
    min_scale = np.maximum(1e-2, 1e-2 * np.abs(mean))
    scale = np.where(raw_scale < 1e-6, 1.0, np.maximum(raw_scale, min_scale))
    return mean.astype(np.float64), scale.astype(np.float64)


def fit_glm_map(
    X: np.ndarray,
    y: np.ndarray,
    task_spec: TaskSpec,
    l2: float = 1.0,
    sample_weights: np.ndarray | None = None,
    offset: np.ndarray | None = None,
    prior_mean_w: np.ndarray | None = None,
    prior_mean_b: np.ndarray | None = None,
    prior_precision_w: np.ndarray | None = None,
    prior_precision_b: np.ndarray | None = None,
    feature_mean: np.ndarray | None = None,
    feature_scale: np.ndarray | None = None,
    max_iter: int = 50,
    std_clip: float = 8.0,
) -> LinearGLMModel:
    """Stateless, strictly convex MAP GLM solver supporting:
    - Binary (K_out=2), Multiclass (K_out=C), and Regression (K_out=D)
    - Sample weights w_i >= 0
    - Fixed logit/score offset (for Agent 3 dynamic-base residual learning)
    - Frame-consistent diagonal quadratic prior (for Agent 2 cross-regime invariant transfer)
    - Exact closed-form diagonal Hessian (Fisher information) computation.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    n, d = X_arr.shape
    k_out = task_spec.num_outputs

    if sample_weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.maximum(np.asarray(sample_weights, dtype=np.float64).reshape(n), 0.0)
    w_sum = float(np.sum(w))
    n_eff = float((w_sum**2) / np.sum(w**2)) if np.sum(w**2) > 1e-12 else 0.0

    if feature_mean is None or feature_scale is None:
        f_mean, f_scale = compute_feature_stats(X_arr, w)
    else:
        f_mean = np.asarray(feature_mean, dtype=np.float64)
        f_scale = np.asarray(feature_scale, dtype=np.float64)

    X_std = np.clip((X_arr - f_mean) / f_scale, -std_clip, std_clip)

    mu_w = (
        np.zeros((d, k_out), dtype=np.float64)
        if prior_mean_w is None
        else np.asarray(prior_mean_w, dtype=np.float64).reshape(d, k_out)
    )
    mu_b = (
        np.zeros(k_out, dtype=np.float64)
        if prior_mean_b is None
        else np.asarray(prior_mean_b, dtype=np.float64).reshape(k_out)
    )
    lam_w = (
        np.full((d, k_out), max(float(l2), 1e-4), dtype=np.float64)
        if prior_precision_w is None
        else np.maximum(np.asarray(prior_precision_w, dtype=np.float64).reshape(d, k_out), 1e-4)
    )
    lam_b = (
        np.full(k_out, max(float(l2) * 0.1, 1e-4), dtype=np.float64)
        if prior_precision_b is None
        else np.maximum(np.asarray(prior_precision_b, dtype=np.float64).reshape(k_out), 1e-4)
    )

    if n == 0 or w_sum <= 1e-12:
        return LinearGLMModel(
            weights=mu_w.copy(),
            bias=mu_b.copy(),
            diag_hessian_w=np.zeros((d, k_out), dtype=np.float64),
            diag_hessian_b=np.zeros(k_out, dtype=np.float64),
            prior_precision_w=lam_w.copy(),
            prior_precision_b=lam_b.copy(),
            n_effective=0.0,
            task_spec=task_spec,
            feature_mean=f_mean,
            feature_scale=f_scale,
            std_clip=std_clip,
        )

    off = (
        np.zeros((n, k_out), dtype=np.float64)
        if offset is None
        else np.asarray(offset, dtype=np.float64).reshape(n, k_out)
    )

    if not task_spec.is_classification:
        y_mat = np.asarray(y, dtype=np.float64).reshape(n, k_out) - off
        X_aug = np.hstack([X_std, np.ones((n, 1), dtype=np.float64)])
        XtW = X_aug.T * w[None, :]
        gram = XtW @ X_aug

        W_hat = np.zeros((d, k_out), dtype=np.float64)
        b_hat = np.zeros(k_out, dtype=np.float64)
        diag_h_w = np.zeros((d, k_out), dtype=np.float64)
        diag_h_b = np.zeros(k_out, dtype=np.float64)

        x2_w = (X_std**2).T @ w
        for c in range(k_out):
            prior_diag = np.concatenate([lam_w[:, c], [lam_b[c]]])
            prior_mu = np.concatenate([mu_w[:, c], [mu_b[c]]])
            A = gram + np.diag(prior_diag)
            rhs = XtW @ y_mat[:, c] + prior_diag * prior_mu
            sol = np.linalg.solve(A, rhs)
            W_hat[:, c] = sol[:d]
            b_hat[c] = sol[d]
            diag_h_w[:, c] = x2_w
            diag_h_b[c] = w_sum

        return LinearGLMModel(
            weights=W_hat,
            bias=b_hat,
            diag_hessian_w=diag_h_w,
            diag_hessian_b=diag_h_b,
            prior_precision_w=lam_w,
            prior_precision_b=lam_b,
            n_effective=n_eff,
            task_spec=task_spec,
            feature_mean=f_mean,
            feature_scale=f_scale,
            std_clip=std_clip,
        )

    # Strictly convex MAP softmax / logistic regression via L-BFGS-B with exact gradient
    y_int = np.asarray(y, dtype=np.int64).reshape(n)
    one_hot = np.zeros((n, k_out), dtype=np.float64)
    one_hot[np.arange(n), y_int] = 1.0

    inv_w_sum = 1.0 / max(w_sum, 1e-12)
    w_scaled = w * inv_w_sum
    lam_w_scaled = lam_w * inv_w_sum
    lam_b_scaled = lam_b * inv_w_sum

    theta0 = np.concatenate([mu_w.ravel(), mu_b.ravel()])
    n_w = d * k_out

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        W_mat = theta[:n_w].reshape(d, k_out)
        b_vec = theta[n_w:]
        logits = X_std @ W_mat + b_vec[None, :] + off
        lse = np.asarray(logsumexp(logits, axis=1), dtype=np.float64)
        probs = np.exp(logits - lse[:, None])
        nll = -np.sum(w_scaled * (logits[np.arange(n), y_int] - lse))
        diff_w = W_mat - mu_w
        diff_b = b_vec - mu_b
        reg = 0.5 * (np.sum(lam_w_scaled * (diff_w**2)) + np.sum(lam_b_scaled * (diff_b**2)))

        resid = (probs - one_hot) * w_scaled[:, None]
        grad_w = X_std.T @ resid + lam_w_scaled * diff_w
        grad_b = np.sum(resid, axis=0) + lam_b_scaled * diff_b
        return float(nll + reg), np.concatenate([grad_w.ravel(), grad_b.ravel()])

    res = minimize(
        obj_and_grad,
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-5, "gtol": 1e-4},
    )
    W_hat = res.x[:n_w].reshape(d, k_out)
    b_hat = res.x[n_w:]

    final_logits = X_std @ W_hat + b_hat[None, :] + off
    final_probs = softmax(final_logits)
    p_var = final_probs * (1.0 - final_probs)
    weighted_p_var = p_var * w[:, None]
    diag_h_w = (X_std**2).T @ weighted_p_var
    diag_h_b = np.sum(weighted_p_var, axis=0)

    return LinearGLMModel(
        weights=W_hat,
        bias=b_hat,
        diag_hessian_w=diag_h_w,
        diag_hessian_b=diag_h_b,
        prior_precision_w=lam_w,
        prior_precision_b=lam_b,
        n_effective=n_eff,
        task_spec=task_spec,
        feature_mean=f_mean,
        feature_scale=f_scale,
        std_clip=std_clip,
    )


class RandomFourierProjection:
    """Domain-agnostic Random Fourier Feature map with automatic input standardization
    (prevents phase aliasing on large-scale features like INSECTS/Elec2).
    """

    def __init__(self, input_dim: int, rff_dim: int, gamma: float = 0.5, seed: int = 0) -> None:
        self.input_dim = input_dim
        self.rff_dim = rff_dim
        self.gamma = gamma
        rng = np.random.default_rng(seed)
        self._W = rng.normal(0.0, np.sqrt(2.0 * gamma), size=(input_dim, rff_dim))
        self._b = rng.uniform(0.0, 2.0 * np.pi, size=(rff_dim,))
        self._scale = np.sqrt(2.0 / max(rff_dim, 1))
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if self._mean is None or self._std is None:
            self._mean, self._std = compute_feature_stats(X_arr)
        X_std = np.clip((X_arr - self._mean) / self._std, -8.0, 8.0)
        proj = self._scale * np.cos(X_std @ self._W + self._b[None, :])
        return np.hstack([X_arr, proj])
