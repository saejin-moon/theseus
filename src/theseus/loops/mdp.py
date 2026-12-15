"""Stabilized multi-step non-stationary RL agent (`TheseusMDPQAgent`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from theseus.core.types import (
    FloatArray,
    ensure_finite_scalar,
    ensure_positive_scalar,
    validate_1d_float,
)
from theseus.engine.adaptive import TheseusEngine
from theseus.engine.config import AdaptiveConfig


@dataclass(frozen=True)
class MDPBenchmarkResult:
    """Evaluation metrics for an RL agent on multi-step MDP benchmarks."""

    method: str
    seed: int
    mean_reward: float
    post_shift_reward: float
    total_reward: float
    mean_hot_ms: float


class TheseusMDPQAgent:
    """Stabilized Double-Q + Polyak Target + BOCPD-Synced Multi-Step RL Agent."""

    num_actions: int
    gamma: float
    batch_size: int
    target_tau: float
    bocpd_sync_thresh: float
    reward_clip: float
    engine: TheseusEngine

    def __init__(
        self,
        num_actions: int,
        gamma: float = 0.90,
        batch_size: int = 16,
        target_tau: float = 0.35,
        bocpd_sync_thresh: float = 0.35,
        reward_clip: float = 5.0,
        config: AdaptiveConfig | None = None,
        seed: int = 0,
    ) -> None:
        if num_actions < 1:
            raise ValueError(f"num_actions must be >= 1, got {num_actions}")
        self.num_actions = int(num_actions)
        self.gamma = float(np.clip(ensure_finite_scalar(gamma, "gamma"), 0.0, 0.999))
        self.batch_size = max(1, int(batch_size))
        self.target_tau = float(np.clip(ensure_finite_scalar(target_tau, "target_tau"), 0.0, 1.0))
        self.bocpd_sync_thresh = ensure_finite_scalar(bocpd_sync_thresh, "bocpd_sync_thresh")
        self.reward_clip = ensure_positive_scalar(reward_clip, "reward_clip")
        cfg = (
            config
            if config is not None
            else AdaptiveConfig.for_research(
                num_arms=self.num_actions,
                seed=seed,
                backbone_type="ridge",
                ucb_beta=0.2,
                exploration_mode="eps_greedy",
                exploration_eps=0.08,
            )
        )
        self.engine = TheseusEngine(cfg)
        self._q_cap = self.reward_clip / max(1.0 - self.gamma, 0.05)
        self._target_backbone_theta: FloatArray | None = None
        self._target_res_delta: FloatArray | None = None
        self._buffer: list[tuple[FloatArray, int, float, FloatArray]] = []
        self._hard_sync_count = 0
        self._step = 0

    @property
    def hard_sync_count(self) -> int:
        return self._hard_sync_count

    def select_action(self, state: FloatArray) -> tuple[int, float]:
        s_arr = validate_1d_float(state, name="state")
        pkt = self.engine.select_actions(s_arr[None, :], t_decision=self._step)
        self._step += 1
        a = int(pkt.actions[0])
        q_val = float(np.clip(pkt.pred_full[0, a], -self._q_cap, self._q_cap))
        return a, q_val

    def _sync_targets(self, hard: bool) -> None:
        eng_any = cast(Any, self.engine)
        if eng_any._backbone is None or eng_any._residual is None:
            return
        online_bb = eng_any._backbone._theta
        online_res = eng_any._residual.delta_weights
        if hard or self._target_backbone_theta is None or self._target_res_delta is None:
            self._target_backbone_theta = online_bb.copy()
            self._target_res_delta = online_res.copy()
            if hard:
                self._hard_sync_count += 1
            return
        tau = self.target_tau
        self._target_backbone_theta = (1.0 - tau) * self._target_backbone_theta + tau * online_bb
        self._target_res_delta = (1.0 - tau) * self._target_res_delta + tau * online_res

    def _predict_target_q(self, next_states: FloatArray) -> FloatArray:
        eng_any = cast(Any, self.engine)
        if (
            self._target_backbone_theta is None
            or self._target_res_delta is None
            or eng_any._backbone is None
        ):
            pkt = self.engine.select_actions(next_states)
            return np.clip(pkt.pred_full, -self._q_cap, self._q_cap)
        X_std = eng_any._scaler.transform(next_states)
        phi_b = eng_any._backbone.backbone_phi(X_std)
        phi_r = np.hstack([np.ones((X_std.shape[0], 1), dtype=np.float64), X_std])
        q_base = phi_b @ self._target_backbone_theta.T
        q_res = phi_r @ self._target_res_delta.T
        return np.clip(q_base + self.engine.g_lag * q_res, -self._q_cap, self._q_cap)

    def _process_buffer(self) -> None:
        if not self._buffer:
            return
        states = np.stack([b[0] for b in self._buffer], axis=0)
        actions = np.array([b[1] for b in self._buffer], dtype=np.int64)
        rewards = np.array([b[2] for b in self._buffer], dtype=np.float64)
        next_states = np.stack([b[3] for b in self._buffer], axis=0)
        self._buffer.clear()

        # Double-Q: argmax from online engine, evaluate on Polyak target
        pkt_s = self.engine.select_actions(states, t_decision=self._step)
        self._step += 1
        pkt_ns = self.engine.select_actions(next_states, t_decision=self._step)
        self._step += 1
        a_star = np.argmax(pkt_ns.pred_full, axis=1)
        q_target_ns = self._predict_target_q(next_states)
        q_next = q_target_ns[np.arange(states.shape[0]), a_star]
        td_targets = np.clip(rewards + self.gamma * q_next, -self._q_cap, self._q_cap)

        self.engine.observe_logged_feedback(pkt_s, actions, td_targets)
        hard = self.engine.last_changepoint_prob >= self.bocpd_sync_thresh
        self._sync_targets(hard=hard)

    def observe_transition(
        self,
        state: FloatArray,
        action: int,
        reward: float,
        next_state: FloatArray,
    ) -> None:
        s_arr = validate_1d_float(state, name="state").copy()
        ns_arr = validate_1d_float(next_state, expected_len=s_arr.shape[0], name="next_state").copy()
        a_int = int(action)
        if a_int < 0 or a_int >= self.num_actions:
            raise ValueError(f"action {a_int} out of range [0, {self.num_actions})")
        r_clip = float(np.clip(ensure_finite_scalar(reward, "reward"), -self.reward_clip, self.reward_clip))
        self._buffer.append((s_arr, a_int, r_clip, ns_arr))
        if len(self._buffer) >= self.batch_size:
            self._process_buffer()

    def flush(self) -> None:
        self._process_buffer()
