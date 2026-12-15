"""Online residual learners, IMM bank, dormant immune memory, lag gate, and pending grams."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from theseus.core.types import (
    FloatArray,
    IntArray,
    ensure_finite_scalar,
    ensure_positive_scalar,
    validate_1d_float,
    validate_2d_float,
    validate_actions,
)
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
    ) -> None:
        if num_arms < 1:
            raise ValueError(f"num_arms must be >= 1, got {num_arms}")
        if feature_dim < 1:
            raise ValueError(f"feature_dim must be >= 1, got {feature_dim}")
        self.num_arms = int(num_arms)
        self.feature_dim = int(feature_dim)
        self.config = config if config is not None else OnlineResidualConfig()
        self._init_storage(self.feature_dim + 1)
        self._dim_locked = False
        self._sigma2_ema = 1.0
        self._sigma_initialized = False
        if prior is not None:
            self.init_from_cohort_prior(prior, prior_strength=prior_strength)

    def _init_storage(self, param_dim: int) -> None:
        self._param_dim = int(param_dim)
        l2 = ensure_positive_scalar(self.config.residual_l2, name="residual_l2")
        reg = np.full(self._param_dim, l2, dtype=np.float64)
        if self._param_dim > 1:
            reg[0] = max(l2 * 0.25, 1e-4)
        base_mat = np.diag(reg)
        inv_mat = np.diag(1.0 / reg)
        self._prior_precision = np.broadcast_to(base_mat, (self.num_arms, self._param_dim, self._param_dim)).copy()
        self._prior_delta = np.zeros((self.num_arms, self._param_dim), dtype=np.float64)
        self._precision = self._prior_precision.copy()
        self._b = np.zeros((self.num_arms, self._param_dim), dtype=np.float64)
        self._delta = np.zeros((self.num_arms, self._param_dim), dtype=np.float64)
        self._inv_prec = np.broadcast_to(inv_mat, (self.num_arms, self._param_dim, self._param_dim)).copy()

    def _validate_phi(self, phi: FloatArray) -> FloatArray:
        arr = validate_2d_float(phi, name="phi", allow_1d=True)
        cols = arr.shape[1]
        if not self._dim_locked:
            if cols == self.feature_dim:
                self._init_storage(self.feature_dim)
                self._dim_locked = True
            elif cols == self.feature_dim + 1:
                self._dim_locked = True
            else:
                raise ValueError(
                    f"phi cols {cols} must be {self.feature_dim} or {self.feature_dim + 1}"
                )
        elif cols != self._param_dim:
            raise ValueError(f"phi expected {self._param_dim} cols, got {cols}")
        return arr

    @property
    def delta_weights(self) -> FloatArray:
        return self._delta.copy()

    @property
    def precision_matrices(self) -> FloatArray:
        return self._precision.copy()

    @property
    def prior_precision(self) -> FloatArray:
        return self._prior_precision.copy()

    @property
    def innovation_var(self) -> float:
        return float(self._sigma2_ema)

    @property
    def innovation_std(self) -> float:
        return math.sqrt(max(self._sigma2_ema, 1e-8))

    @property
    def sigma_initialized(self) -> bool:
        return self._sigma_initialized

    def _solve_arm(self, a: int) -> None:
        self._delta[a] = np.linalg.solve(self._precision[a], self._b[a])
        self._inv_prec[a] = np.linalg.inv(self._precision[a])

    def reset_arms(self, arms: Sequence[int]) -> None:
        for a in arms:
            idx = int(a)
            if 0 <= idx < self.num_arms:
                self._precision[idx] = self._prior_precision[idx].copy()
                self._b[idx] = self._prior_precision[idx] @ self._prior_delta[idx]
                self._delta[idx] = self._prior_delta[idx].copy()
                self._inv_prec[idx] = np.linalg.inv(self._precision[idx])

    def warm_start_prior(
        self,
        delta_prior: FloatArray,
        strength: float = 1.0,
        precision_prior: FloatArray | None = None,
    ) -> None:
        s = ensure_positive_scalar(strength, name="strength")
        l2 = self.config.residual_l2
        floor = min(l2, max(0.25 * l2, 1e-4))
        dp = validate_2d_float(delta_prior, name="delta_prior")
        if dp.shape[0] != self.num_arms:
            raise ValueError(f"delta_prior rows {dp.shape[0]} != {self.num_arms}")
        if not self._dim_locked:
            self._init_storage(dp.shape[1])
            self._dim_locked = True
        elif dp.shape[1] != self._param_dim:
            raise ValueError(f"delta_prior cols {dp.shape[1]} != {self._param_dim}")

        self._prior_delta = dp.copy()
        if precision_prior is not None:
            pp = np.asarray(precision_prior, dtype=np.float64)
            for a in range(self.num_arms):
                if pp.ndim == 2:
                    vec = np.maximum(pp[a] * s, floor)
                    if vec.shape[0] == self._param_dim - 1:
                        vec = np.concatenate(([floor], vec))
                    mat = np.diag(vec)
                elif pp.ndim == 3:
                    sym = 0.5 * (pp[a] + pp[a].T) * s
                    vals, vecs = np.linalg.eigh(sym)
                    vals = np.maximum(vals, floor)
                    mat = (vecs * vals[None, :]) @ vecs.T
                else:
                    raise ValueError(f"precision_prior must be 2D or 3D, got {pp.ndim}D")
                self._prior_precision[a] = mat
        else:
            self._prior_precision[:] = np.diag(np.full(self._param_dim, max(l2 * s, floor)))

        for a in range(self.num_arms):
            self._precision[a] = self._prior_precision[a].copy()
            self._b[a] = self._prior_precision[a] @ self._prior_delta[a]
            self._delta[a] = self._prior_delta[a].copy()
            self._inv_prec[a] = np.linalg.inv(self._precision[a])

    def init_from_cohort_prior(
        self, prior: CrossMerchantPrior, prior_strength: float = 1.0
    ) -> None:
        if prior.num_arms != self.num_arms or prior.feature_dim != self.feature_dim:
            raise ValueError("CrossMerchantPrior dimensions do not match OnlineResidualModel")
        self._dim_locked = True
        self.warm_start_prior(
            delta_prior=prior.prior_theta,
            strength=prior_strength,
            precision_prior=prior.prior_precision,
        )
        self._sigma2_ema = float(prior.residual_sigma2)
        self._sigma_initialized = True

    def predict(
        self, phi: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        return self.predict_with_pending(phi, None)

    def predict_with_pending(
        self, phi: FloatArray, pend_gram: FloatArray | None
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        X_phi = self._validate_phi(phi)
        n = X_phi.shape[0]
        if n == 0:
            empty = np.empty((0, self.num_arms), dtype=np.float64)
            return empty, empty.copy(), empty.copy()
        mean = X_phi @ self._delta.T
        if pend_gram is None:
            inv_mats = self._inv_prec
        else:
            inv_mats = np.linalg.inv(self._precision + pend_gram)
        lev = np.maximum(np.einsum("ni,aij,nj->na", X_phi, inv_mats, X_phi), 0.0)
        std = np.sqrt(max(self._sigma2_ema, 1e-8) * lev)
        return mean, std, lev

    def predict_chosen_mean(self, phi: FloatArray, actions: IntArray) -> FloatArray:
        X_phi = self._validate_phi(phi)
        n = X_phi.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float64)
        acts = validate_actions(actions, n, self.num_arms, name="actions")
        mean = X_phi @ self._delta.T
        return mean[np.arange(n), acts]

    def effective_halflife_rows(self) -> float:
        base = ensure_positive_scalar(self.config.halflife_rows, name="halflife_rows")
        if not self.config.use_dof_halflife:
            return base
        scale = max(1.0, float(self._param_dim) / max(float(self.config.dof_ref), 1.0))
        return base * scale

    def compute_robust_bocpd_signal(
        self,
        phi: FloatArray,
        actions: IntArray | None,
        e_targets: FloatArray,
        disable_wolf: bool = False,
    ) -> float:
        _ = disable_wolf
        X_phi = self._validate_phi(phi)
        n = X_phi.shape[0]
        if n == 0:
            return 0.0
        if actions is None:
            pred = X_phi @ self._delta.T
            targ = np.asarray(e_targets, dtype=np.float64)
            err = targ - pred
        else:
            acts = validate_actions(actions, n, self.num_arms, name="actions")
            pred = (X_phi @ self._delta.T)[np.arange(n), acts]
            targ = validate_1d_float(e_targets, expected_len=n, name="e_targets")
            err = targ - pred
        z = np.clip(err / self.innovation_std, -self.config.clamp_sigma_mult, self.config.clamp_sigma_mult)
        return float(np.mean(z))

    def _effective_decay_halflife(self, shift_prob: float, disable_wolf: bool, halflife_mult: float) -> float:
        hl_base = self.effective_halflife_rows() * max(float(halflife_mult), 1e-3)
        if not self.config.use_wolf or disable_wolf:
            return hl_base
        hl_shift = max(float(self.config.shift_halflife_rows), 1.0) * max(float(halflife_mult), 1e-3)
        w = min(max(float(shift_prob) * float(self.config.wolf_c), 0.0), 1.0)
        rate = (1.0 - w) / max(hl_base, 1.0) + w / max(hl_shift, 1.0)
        return 1.0 / max(rate, 1e-9)

    def _update_sigma(self, sq_errs: FloatArray, n_obs: int, hl_eff: float) -> None:
        if n_obs <= 0:
            return
        if self._sigma_initialized:
            sigma_mult = max(float(self.config.clamp_sigma_mult), 4.0)
            cap = (sigma_mult * self.innovation_std) ** 2
            clipped = np.minimum(sq_errs, cap)
            batch_var = float(np.mean(clipped))
            alpha = 1.0 - math.exp(-math.log(2.0) * float(n_obs) / max(hl_eff, 1.0))
            self._sigma2_ema = max((1.0 - alpha) * self._sigma2_ema + alpha * batch_var, 1e-6)
        else:
            self._sigma2_ema = max(float(np.mean(sq_errs)), 1e-6)
            self._sigma_initialized = True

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
    ) -> tuple[float, FloatArray]:
        X_phi = self._validate_phi(phi)
        n = X_phi.shape[0]
        if n == 0:
            return 0.0, np.empty(0, dtype=np.float64)
        acts = validate_actions(actions, n, self.num_arms, name="actions")
        targets = validate_1d_float(e_targets, expected_len=n, name="e_targets")
        w_extra = (
            np.ones(n, dtype=np.float64)
            if extra_weights is None
            else validate_1d_float(extra_weights, expected_len=n, name="extra_weights")
        )

        pred_before = (X_phi @ self._delta.T)[np.arange(n), acts]
        err = targets - pred_before
        sig = self.compute_robust_bocpd_signal(X_phi, acts, targets, disable_wolf=disable_wolf)
        hl_eff = self._effective_decay_halflife(shift_prob, disable_wolf, halflife_mult)

        arm_set = range(self.num_arms) if only_arms is None else [int(a) for a in only_arms if 0 <= int(a) < self.num_arms]
        for a in arm_set:
            idx = acts == a
            n_a = int(np.sum(idx))
            if n_a == 0:
                continue
            gamma_a = math.exp(-math.log(2.0) * float(n_a) / max(hl_eff, 1.0))
            phi_a = X_phi[idx]
            t_a = targets[idx]
            w_a = np.maximum(w_extra[idx], 0.0)
            phi_aw = phi_a * w_a[:, None]
            p_prior = self._prior_precision[a]
            b_prior = p_prior @ self._prior_delta[a]
            self._precision[a] = (1.0 - gamma_a) * p_prior + gamma_a * self._precision[a] + phi_aw.T @ phi_a
            self._b[a] = (1.0 - gamma_a) * b_prior + gamma_a * self._b[a] + phi_aw.T @ t_a
            self._solve_arm(a)

        if update_sigma:
            self._update_sigma(err**2, n, hl_eff)

        return sig, pred_before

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
    ) -> tuple[float, FloatArray]:
        X_phi = self._validate_phi(phi)
        n = X_phi.shape[0]
        if n == 0:
            return 0.0, np.empty((0, self.num_arms), dtype=np.float64)
        targets = validate_2d_float(
            e_targets_2d, name="e_targets_2d", allow_1d=False, expected_cols=self.num_arms
        )
        if targets.shape[0] != n:
            raise ValueError(f"e_targets_2d rows {targets.shape[0]} != {n}")
        w_extra = (
            np.ones((n, self.num_arms), dtype=np.float64)
            if extra_weights_2d is None
            else validate_2d_float(
                extra_weights_2d, name="extra_weights_2d", allow_1d=False, expected_cols=self.num_arms
            )
        )

        pred_before = X_phi @ self._delta.T
        err = targets - pred_before
        sig = float(
            np.mean(
                np.clip(
                    err / self.innovation_std,
                    -self.config.clamp_sigma_mult,
                    self.config.clamp_sigma_mult,
                )
            )
        )
        hl_eff = self._effective_decay_halflife(shift_prob, disable_wolf, halflife_mult)
        gamma = math.exp(-math.log(2.0) * float(n) / max(hl_eff, 1.0))

        arm_set = range(self.num_arms) if only_arms is None else [int(a) for a in only_arms if 0 <= int(a) < self.num_arms]
        for a in arm_set:
            w_a = np.maximum(w_extra[:, a], 0.0)
            phi_aw = X_phi * w_a[:, None]
            p_prior = self._prior_precision[a]
            b_prior = p_prior @ self._prior_delta[a]
            self._precision[a] = (1.0 - gamma) * p_prior + gamma * self._precision[a] + phi_aw.T @ X_phi
            self._b[a] = (1.0 - gamma) * b_prior + gamma * self._b[a] + phi_aw.T @ targets[:, a]
            self._solve_arm(a)

        if update_sigma:
            self._update_sigma(np.mean(err**2, axis=1), n, hl_eff)

        return sig, pred_before

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "num_arms": self.num_arms,
            "feature_dim": self.feature_dim,
            "param_dim": self._param_dim,
            "dim_locked": self._dim_locked,
            "prior_precision": self._prior_precision.tolist(),
            "prior_delta": self._prior_delta.tolist(),
            "precision": self._precision.tolist(),
            "b": self._b.tolist(),
            "delta": self._delta.tolist(),
            "inv_prec": self._inv_prec.tolist(),
            "sigma2_ema": self._sigma2_ema,
            "sigma_initialized": self._sigma_initialized,
        }

    @classmethod
    def from_state_dict(
        cls, state: dict[str, Any], config: OnlineResidualConfig
    ) -> OnlineResidualModel:
        m = cls(
            num_arms=int(state["num_arms"]),
            feature_dim=int(state["feature_dim"]),
            config=config,
        )
        m._init_storage(int(state["param_dim"]))
        m._dim_locked = bool(state["dim_locked"])
        m._prior_precision = np.asarray(state["prior_precision"], dtype=np.float64)
        m._prior_delta = np.asarray(state["prior_delta"], dtype=np.float64)
        m._precision = np.asarray(state["precision"], dtype=np.float64)
        m._b = np.asarray(state["b"], dtype=np.float64)
        m._delta = np.asarray(state["delta"], dtype=np.float64)
        m._inv_prec = np.asarray(state["inv_prec"], dtype=np.float64)
        m._sigma2_ema = float(state["sigma2_ema"])
        m._sigma_initialized = bool(state["sigma_initialized"])
        return m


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
    ) -> None:
        self.num_arms = int(num_arms)
        self.feature_dim = int(feature_dim)
        self.config = config if config is not None else IMMBankConfig()
        k = len(self.config.halflives_rows)
        if k < 1:
            raise ValueError("halflives_rows must be non-empty")
        self._modes = [
            OnlineResidualModel(
                num_arms=self.num_arms,
                feature_dim=self.feature_dim,
                config=OnlineResidualConfig(
                    residual_l2=self.config.residual_l2,
                    halflife_rows=hl,
                    shift_halflife_rows=max(5.0, hl * 0.25),
                    use_wolf=self.config.use_wolf,
                    wolf_c=self.config.wolf_c,
                    clamp_sigma_mult=self.config.clamp_sigma_mult,
                    use_dof_halflife=self.config.use_dof_halflife,
                    dof_ref=self.config.dof_ref,
                ),
            )
            for hl in self.config.halflives_rows
        ]
        self._mode_probs = np.full(k, 1.0 / float(k), dtype=np.float64)

    @property
    def mode_probs(self) -> FloatArray:
        return self._mode_probs.copy()

    @property
    def delta_weights(self) -> FloatArray:
        return sum(
            (w * m.delta_weights for w, m in zip(self._mode_probs, self._modes, strict=True)),
            np.zeros_like(self._modes[0].delta_weights),
        )

    @property
    def innovation_var(self) -> float:
        return float(sum(w * m.innovation_var for w, m in zip(self._mode_probs, self._modes, strict=True)))

    @property
    def innovation_std(self) -> float:
        return math.sqrt(max(self.innovation_var, 1e-8))

    @property
    def sigma_initialized(self) -> bool:
        return any(m.sigma_initialized for m in self._modes)

    def reset_arms(self, arms: Sequence[int]) -> None:
        for m in self._modes:
            m.reset_arms(arms)

    def warm_start_prior(
        self,
        delta_prior: FloatArray,
        strength: float = 1.0,
        precision_prior: FloatArray | None = None,
    ) -> None:
        for m in self._modes:
            m.warm_start_prior(delta_prior, strength=strength, precision_prior=precision_prior)

    def predict(self, phi: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        return self.predict_with_pending(phi, None)

    def predict_with_pending(
        self, phi: FloatArray, pend_gram: FloatArray | None
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        preds = [m.predict_with_pending(phi, pend_gram) for m in self._modes]
        mean = sum((w * p[0] for w, p in zip(self._mode_probs, preds, strict=True)), np.zeros_like(preds[0][0]))
        var = sum(
            (w * ((p[1] ** 2) + (p[0] - mean) ** 2) for w, p in zip(self._mode_probs, preds, strict=True)),
            np.zeros_like(preds[0][1]),
        )
        lev = sum((w * p[2] for w, p in zip(self._mode_probs, preds, strict=True)), np.zeros_like(preds[0][2]))
        return mean, np.sqrt(np.maximum(var, 0.0)), lev

    def predict_chosen_mean(self, phi: FloatArray, actions: IntArray) -> FloatArray:
        return sum(
            (w * m.predict_chosen_mean(phi, actions) for w, m in zip(self._mode_probs, self._modes, strict=True)),
            np.zeros(phi.shape[0], dtype=np.float64),
        )

    def effective_halflife_rows(self) -> float:
        return float(sum(w * m.effective_halflife_rows() for w, m in zip(self._mode_probs, self._modes, strict=True)))

    def compute_robust_bocpd_signal(
        self,
        phi: FloatArray,
        actions: IntArray | None,
        e_targets: FloatArray,
        disable_wolf: bool = False,
    ) -> float:
        return self._modes[0].compute_robust_bocpd_signal(
            phi, actions, e_targets, disable_wolf=disable_wolf
        )

    def _update_mode_probs(self, log_liks: FloatArray) -> None:
        k = len(self._modes)
        if k == 1:
            self._mode_probs = np.array([1.0], dtype=np.float64)
            return
        stay = float(self.config.stay_prob)
        off = (1.0 - stay) / float(k - 1)
        prior_p = stay * self._mode_probs + off * (1.0 - self._mode_probs)
        shifted = log_liks - float(np.max(log_liks))
        post = prior_p * np.exp(shifted)
        p_sum = float(np.sum(post))
        if p_sum <= 1e-15 or not math.isfinite(p_sum):
            post = np.full(k, 1.0 / float(k), dtype=np.float64)
        else:
            post /= p_sum
        floor = min(max(float(self.config.mode_floor), 0.0), 1.0 / float(k) - 1e-6)
        self._mode_probs = floor + (1.0 - float(k) * floor) * post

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
    ) -> tuple[float, FloatArray]:
        if phi.shape[0] == 0:
            return 0.0, np.empty(0, dtype=np.float64)
        pred_mix = self.predict_chosen_mean(phi, actions)
        log_liks = np.zeros(len(self._modes), dtype=np.float64)
        sig = 0.0
        for idx, m in enumerate(self._modes):
            var_m = max(m.innovation_var, 1e-4)
            s_m, p_m = m.update(
                phi,
                actions,
                e_targets,
                shift_prob=shift_prob,
                only_arms=only_arms,
                update_sigma=update_sigma,
                extra_weights=extra_weights,
                disable_wolf=disable_wolf,
                halflife_mult=halflife_mult,
            )
            if idx == 0:
                sig = s_m
            mse_m = float(np.mean((e_targets - p_m) ** 2))
            log_liks[idx] = -0.5 * mse_m / var_m
        self._update_mode_probs(log_liks)
        return sig, pred_mix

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
    ) -> tuple[float, FloatArray]:
        if phi.shape[0] == 0:
            return 0.0, np.empty((0, self.num_arms), dtype=np.float64)
        pred_mix, _, _ = self.predict(phi)
        log_liks = np.zeros(len(self._modes), dtype=np.float64)
        sig = 0.0
        for idx, m in enumerate(self._modes):
            var_m = max(m.innovation_var, 1e-4)
            s_m, p_m = m.update_supervised_multioutput(
                phi,
                e_targets_2d,
                shift_prob=shift_prob,
                only_arms=only_arms,
                update_sigma=update_sigma,
                extra_weights_2d=extra_weights_2d,
                disable_wolf=disable_wolf,
                halflife_mult=halflife_mult,
            )
            if idx == 0:
                sig = s_m
            mse_m = float(np.mean((e_targets_2d - p_m) ** 2))
            log_liks[idx] = -0.5 * mse_m / var_m
        self._update_mode_probs(log_liks)
        return sig, pred_mix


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
    ) -> None:
        self.num_arms = int(num_arms)
        self.param_dim = int(param_dim)
        self.config = config if config is not None else ImmuneMemoryConfig()
        self._cells: list[ImmuneBCell] = []
        self._next_id = 0
        self.total_germinations = 0

    @property
    def num_cells(self) -> int:
        return len(self._cells)

    @property
    def max_e_value(self) -> float:
        if not self._cells:
            return 1.0
        return float(math.exp(min(max(c.log_e for c in self._cells), 50.0)))

    def maybe_snapshot(
        self,
        delta: FloatArray,
        context_mean: FloatArray,
        regime_batches: int,
        step: int,
    ) -> bool:
        if int(regime_batches) < self.config.min_regime_batches:
            return False
        d_arr = validate_2d_float(delta, name="delta", expected_cols=self.param_dim).copy()
        if d_arr.shape[0] != self.num_arms:
            raise ValueError(f"delta shape {d_arr.shape} != ({self.num_arms}, {self.param_dim})")
        norm_d = float(np.linalg.norm(d_arr))
        if norm_d < self.config.min_delta_norm:
            return False
        ctx = validate_1d_float(context_mean, name="context_mean").copy()

        flat_d = d_arr.ravel()
        for cell in self._cells:
            flat_c = cell.delta.ravel()
            denom = float(np.linalg.norm(flat_c)) * norm_d
            if denom > 1e-12 and float(np.dot(flat_d, flat_c) / denom) >= self.config.merge_cosine_thresh:
                cell.delta = 0.5 * (cell.delta + d_arr)
                cell.context_mean = ctx
                cell.last_used_step = int(step)
                return True

        if len(self._cells) >= self.config.max_cells:
            victim = min(self._cells, key=lambda c: c.last_used_step)
            self._cells.remove(victim)

        self._cells.append(
            ImmuneBCell(
                cell_id=self._next_id,
                delta=d_arr,
                context_mean=ctx,
                created_step=int(step),
                last_used_step=int(step),
            )
        )
        self._next_id += 1
        return True

    def evaluate_and_germinate(
        self,
        phi: FloatArray,
        actions: IntArray | None,
        e_targets: FloatArray,
        live_pred: FloatArray,
        noise_var: float,
        step: int,
        shift_hint: float = 0.0,
    ) -> FloatArray | None:
        if not self._cells or phi.shape[0] == 0:
            return None
        X_phi = validate_2d_float(phi, name="phi", expected_cols=self.param_dim)
        n = X_phi.shape[0]
        var = max(float(noise_var), 1e-4)
        lam = float(self.config.bet_lambda)
        margin = float(self.config.cfar_margin)

        acts: IntArray | None = None
        if actions is None:
            targ = np.asarray(e_targets, dtype=np.float64)
            live = np.asarray(live_pred, dtype=np.float64)
            err_live = np.mean((targ - live) ** 2, axis=1)
        else:
            acts = validate_actions(actions, n, self.num_arms, name="actions")
            targ = validate_1d_float(e_targets, expected_len=n, name="e_targets")
            live = np.asarray(live_pred, dtype=np.float64)
            live_c = live[np.arange(n), acts] if live.ndim == 2 else live
            err_live = (targ - live_c) ** 2

        best_cell: ImmuneBCell | None = None
        best_log_e = math.log(max(self.config.bf_threshold, 1.0001))
        for cell in self._cells:
            pred_all = X_phi @ cell.delta.T
            if acts is None:
                err_cell = np.mean((targ - pred_all) ** 2, axis=1)
            else:
                pred_c = pred_all[np.arange(n), acts]
                err_cell = (targ - pred_c) ** 2
            llr = (err_live - err_cell) / (2.0 * var)
            boost = max(0.0, float(shift_hint)) * 0.25
            inc = float(np.sum(np.clip(lam * (llr - margin + boost), -2.0, 4.0)))
            cell.log_e = max(0.0, min(50.0, cell.log_e + inc))
            if cell.log_e >= best_log_e:
                best_log_e = cell.log_e
                best_cell = cell

        if best_cell is not None:
            best_cell.log_e = 0.0
            best_cell.germinations += 1
            best_cell.last_used_step = int(step)
            self.total_germinations += 1
            return best_cell.delta.copy()
        return None

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "num_arms": self.num_arms,
            "param_dim": self.param_dim,
            "next_id": self._next_id,
            "total_germinations": self.total_germinations,
            "cells": [
                {
                    "cell_id": c.cell_id,
                    "delta": c.delta.tolist(),
                    "context_mean": c.context_mean.tolist(),
                    "created_step": c.created_step,
                    "last_used_step": c.last_used_step,
                    "log_e": c.log_e,
                    "germinations": c.germinations,
                }
                for c in self._cells
            ],
        }

    @classmethod
    def from_state_dict(
        cls, state: dict[str, Any], config: ImmuneMemoryConfig
    ) -> DormantImmuneMemory:
        mem = cls(
            num_arms=int(state["num_arms"]),
            param_dim=int(state["param_dim"]),
            config=config,
        )
        mem._next_id = int(state["next_id"])
        mem.total_germinations = int(state["total_germinations"])
        mem._cells = [
            ImmuneBCell(
                cell_id=int(c["cell_id"]),
                delta=np.asarray(c["delta"], dtype=np.float64),
                context_mean=np.asarray(c["context_mean"], dtype=np.float64),
                created_step=int(c["created_step"]),
                last_used_step=int(c["last_used_step"]),
                log_e=float(c["log_e"]),
                germinations=int(c["germinations"]),
            )
            for c in state["cells"]
        ]
        return mem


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

    def __init__(self, config: LagGateConfig | None = None) -> None:
        self.config = config if config is not None else LagGateConfig()
        self._g_lag = float(np.clip(self.config.gate_init, 0.0, 1.0))
        self._num_ema = 0.0
        self._den_ema = 0.0
        self._n_eff = 0.0

    @property
    def g_lag(self) -> float:
        if not self.config.use_lag_gate:
            return 1.0
        return float(self._g_lag)

    def update(
        self,
        pred_base: FloatArray,
        pred_fast: FloatArray,
        rewards: FloatArray,
        innovation_std: float,
    ) -> float:
        if not self.config.use_lag_gate:
            return 1.0
        pb = validate_1d_float(np.asarray(pred_base, dtype=np.float64).ravel(), name="pred_base")
        pf = validate_1d_float(np.asarray(pred_fast, dtype=np.float64).ravel(), expected_len=pb.shape[0], name="pred_fast")
        rw = validate_1d_float(np.asarray(rewards, dtype=np.float64).ravel(), expected_len=pb.shape[0], name="rewards")
        n = pb.shape[0]
        if n == 0:
            return self.g_lag

        inv_var = 1.0 / (max(ensure_finite_scalar(innovation_std, "innovation_std"), 1e-4) ** 2)
        delta = pf - pb
        err_base = rw - pb
        hl = max(float(self.config.gate_halflife_rows), 1.0)
        decay = 0.5 ** (float(n) / hl)
        num_b = float(np.sum(delta * err_base)) * inv_var
        den_b = float(np.sum(delta * delta)) * inv_var
        self._n_eff = decay * self._n_eff + float(n)
        self._num_ema = decay * self._num_ema + num_b
        self._den_ema = decay * self._den_ema + den_b
        pw = max(float(self.config.gate_prior_weight), 0.0) * decay
        gi = float(np.clip(self.config.gate_init, 0.0, 1.0))
        if self._den_ema <= 1e-12 or self._n_eff <= 1e-12:
            self._g_lag = gi
        else:
            g_b = self._num_ema / self._den_ema
            g_post = (pw * gi + self._n_eff * g_b) / (pw + self._n_eff)
            d2_avg = self._den_ema / self._n_eff
            self._g_lag = float(np.clip(g_post * (d2_avg / (d2_avg + 1e-4)), 0.0, 1.0))
        return self._g_lag

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "g_lag": self._g_lag,
            "num_ema": self._num_ema,
            "den_ema": self._den_ema,
            "n_eff": self._n_eff,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any], config: LagGateConfig) -> LagCalibrationGate:
        gate = cls(config=config)
        gate._g_lag = float(state["g_lag"])
        gate._num_ema = float(state["num_ema"])
        gate._den_ema = float(state["den_ema"])
        gate._n_eff = float(state["n_eff"])
        return gate


class PendingGramTracker:
    """OrderedDict-backed bounded in-flight pending Gram tracker (zero silent gram drift)."""

    def __init__(self, internal_arms: int, max_queue: int = 64) -> None:
        if internal_arms < 1:
            raise ValueError(f"internal_arms must be >= 1, got {internal_arms}")
        if max_queue < 1:
            raise ValueError(f"max_queue must be >= 1, got {max_queue}")
        self._internal_arms = int(internal_arms)
        self._max_queue = int(max_queue)
        self._pending: OrderedDict[int, tuple[FloatArray, FloatArray, FloatArray | None]] = OrderedDict()
        self._p_base: int | None = None
        self._p_res: int | None = None
        self._p_res_nl: int | None = None
        self._pend_base_gram: FloatArray | None = None
        self._pend_res_gram: FloatArray | None = None
        self._pend_res_nl_gram: FloatArray | None = None
        self._pop_count = 0

    def __len__(self) -> int:
        return len(self._pending)

    def initialize(self, p_base: int, p_res: int, p_res_nl: int | None) -> None:
        if p_base < 1 or p_res < 1:
            raise ValueError(f"p_base and p_res must be >= 1, got {p_base}, {p_res}")
        if p_res_nl is not None and p_res_nl < 1:
            raise ValueError(f"p_res_nl must be >= 1, got {p_res_nl}")
        self._p_base = int(p_base)
        self._p_res = int(p_res)
        self._p_res_nl = None if p_res_nl is None else int(p_res_nl)
        self._pend_base_gram = np.zeros((self._internal_arms, self._p_base, self._p_base), dtype=np.float64)
        self._pend_res_gram = np.zeros((self._internal_arms, self._p_res, self._p_res), dtype=np.float64)
        self._pend_res_nl_gram = (
            None
            if self._p_res_nl is None
            else np.zeros((self._internal_arms, self._p_res_nl, self._p_res_nl), dtype=np.float64)
        )
        self._pending.clear()
        self._pop_count = 0

    def _add_entry(
        self, gb: FloatArray, gr: FloatArray, gnl: FloatArray | None, sign: float
    ) -> None:
        assert self._pend_base_gram is not None and self._pend_res_gram is not None
        self._pend_base_gram += sign * gb
        self._pend_res_gram += sign * gr
        if gnl is not None and self._pend_res_nl_gram is not None and gnl.shape == self._pend_res_nl_gram.shape:
            self._pend_res_nl_gram += sign * gnl

    def _recompute_sums(self) -> None:
        if self._pend_base_gram is None or self._pend_res_gram is None:
            return
        self._pend_base_gram.fill(0.0)
        self._pend_res_gram.fill(0.0)
        if self._pend_res_nl_gram is not None:
            self._pend_res_nl_gram.fill(0.0)
        for gb, gr, gnl in self._pending.values():
            self._add_entry(gb, gr, gnl, 1.0)

    def push(
        self,
        pend_id: int,
        g_b: FloatArray,
        g_r: FloatArray,
        g_r_nl: FloatArray | None,
    ) -> None:
        if self._pend_base_gram is None:
            raise RuntimeError("PendingGramTracker must be initialized before push()")
        pid = int(pend_id)
        gb = np.asarray(g_b, dtype=np.float64).copy()
        gr = np.asarray(g_r, dtype=np.float64).copy()
        gnl = None if g_r_nl is None else np.asarray(g_r_nl, dtype=np.float64).copy()

        if pid in self._pending:
            old_b, old_r, old_nl = self._pending.pop(pid)
            self._add_entry(old_b, old_r, old_nl, -1.0)

        self._pending[pid] = (gb, gr, gnl)
        self._add_entry(gb, gr, gnl, 1.0)

        while len(self._pending) > self._max_queue:
            _, (ev_b, ev_r, ev_nl) = self._pending.popitem(last=False)
            self._add_entry(ev_b, ev_r, ev_nl, -1.0)

    def pop(self, pend_id: int | None) -> None:
        if pend_id is None:
            return
        pid = int(pend_id)
        if pid not in self._pending:
            return
        old_b, old_r, old_nl = self._pending.pop(pid)
        self._pop_count += 1
        if not self._pending:
            if self._pend_base_gram is not None:
                self._pend_base_gram.fill(0.0)
            if self._pend_res_gram is not None:
                self._pend_res_gram.fill(0.0)
            if self._pend_res_nl_gram is not None:
                self._pend_res_nl_gram.fill(0.0)
            return
        self._add_entry(old_b, old_r, old_nl, -1.0)
        if self._pop_count % 256 == 0:
            self._recompute_sums()

    def reset_nl(self) -> None:
        for pid in list(self._pending.keys()):
            gb, gr, _ = self._pending[pid]
            self._pending[pid] = (gb, gr, None)
        if self._pend_res_nl_gram is not None:
            self._pend_res_nl_gram.fill(0.0)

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
    ) -> None:
        if pend_id is None or self._pend_base_gram is None:
            return
        include_nl = int(meta.get("leaf_gen", -1)) == int(leaf_gen)
        gb, gr, gnl = compute_fn(X_raw, logged_actions, include_nl)
        self.push(int(pend_id), gb, gr, gnl)

    def active_grams(
        self, enabled: bool
    ) -> tuple[FloatArray | None, FloatArray | None]:
        if not enabled or self._pend_base_gram is None or self._pend_res_gram is None:
            return (None, None)
        return self._pend_base_gram.copy(), self._pend_res_gram.copy()

    def active_nl_gram(self, enabled: bool) -> FloatArray | None:
        if not enabled or self._pend_res_nl_gram is None:
            return None
        return self._pend_res_nl_gram.copy()

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "internal_arms": self._internal_arms,
            "max_queue": self._max_queue,
            "p_base": self._p_base,
            "p_res": self._p_res,
            "p_res_nl": self._p_res_nl,
            "pop_count": self._pop_count,
            "entries": [
                [
                    int(pid),
                    gb.tolist(),
                    gr.tolist(),
                    None if gnl is None else gnl.tolist(),
                ]
                for pid, (gb, gr, gnl) in self._pending.items()
            ],
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> PendingGramTracker:
        tracker = cls(
            internal_arms=int(state["internal_arms"]),
            max_queue=int(state["max_queue"]),
        )
        if state["p_base"] is not None and state["p_res"] is not None:
            tracker.initialize(
                int(state["p_base"]),
                int(state["p_res"]),
                None if state["p_res_nl"] is None else int(state["p_res_nl"]),
            )
            for pid, gb_l, gr_l, gnl_l in state["entries"]:
                tracker.push(
                    int(pid),
                    np.asarray(gb_l, dtype=np.float64),
                    np.asarray(gr_l, dtype=np.float64),
                    None if gnl_l is None else np.asarray(gnl_l, dtype=np.float64),
                )
        tracker._pop_count = int(state["pop_count"])
        return tracker
