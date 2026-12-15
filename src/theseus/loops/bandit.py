"""Phase 1B interactive contextual bandit loop, CORRAL arbiter, and Active Probe agent."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from scipy import optimize as sp_optimize

from theseus.core.drift import (
    BOCPDMonitor,
    CovariateShiftDetector,
    bandit_bidirectional_transfer_conflict,
)
from theseus.core.math import (
    ContextualArmModel,
    fit_contextual_arm_model,
    reward_scores_to_policy,
    softmax,
)
from theseus.core.memory import (
    BanditHistoricalStore,
    BanditRegimeBank,
    NonDeadlockingDelayQueue,
)
from theseus.core.ope import dr_estimate, ips_estimate, switch_dr_estimate
from theseus.core.types import (
    ActionMask,
    ConstraintFilter,
    FloatArray,
    IntArray,
    SpecialistOutput,
    TheseusConfig,
    apply_action_mask,
    ensure_finite_scalar,
    validate_1d_float,
    validate_2d_float,
    validate_actions,
)


@dataclass(frozen=True)
class BanditCandidate:
    """Single isolated or residual-hybrid contextual bandit candidate policy."""

    name: str
    scores: FloatArray
    epistemic_var: FloatArray
    policy_probs: FloatArray
    components: tuple[str, ...]


def log_barrier_omd_update(
    p_prev: FloatArray,
    losses: FloatArray,
    eta: float,
) -> FloatArray:
    """Exact Brent-solved log-barrier Online Mirror Descent update on the simplex."""
    p = validate_1d_float(p_prev, name="p_prev")
    m = p.shape[0]
    if m < 1:
        raise ValueError("p_prev must be non-empty")
    l_vec = validate_1d_float(losses, expected_len=m, name="losses")
    eta_f = ensure_finite_scalar(eta, name="eta")
    if eta_f < 0.0:
        raise ValueError(f"eta must be >= 0, got {eta_f}")
    p_safe = np.clip(p, 1e-12, 1.0)
    p_safe = p_safe / np.sum(p_safe)
    if eta_f == 0.0:
        return p_safe

    c = (1.0 / p_safe) + eta_f * (l_vec - float(np.min(l_vec)))
    lam_min = -float(np.min(c))

    def _gap(lam: float) -> float:
        return float(np.sum(1.0 / (c + lam))) - 1.0

    lo = lam_min + 1e-9
    while _gap(lo) < 0.0:
        lo = lam_min + 0.5 * (lo - lam_min)
    hi = lam_min + float(m) + 1.0
    while _gap(hi) > 0.0:
        hi = lam_min + 2.0 * (hi - lam_min)

    lam_star = float(
        cast(
            Any,
            sp_optimize.brentq(_gap, lo, hi, xtol=1e-13, rtol=np.float64(1e-13), maxiter=200),
        )
    )
    p_new = 1.0 / (c + lam_star)
    p_new = np.maximum(p_new, 1e-15)
    p_new /= np.sum(p_new)
    return p_new


class CorralArbiter:
    """Builds bandit candidates, composes unified mixture propensity, and updates via CORRAL."""

    num_arms: int
    config: TheseusConfig

    def __init__(self, num_arms: int, config: TheseusConfig) -> None:
        if num_arms < 1:
            raise ValueError(f"num_arms must be >= 1, got {num_arms}")
        self.num_arms = int(num_arms)
        self.config = config
        self._weights: dict[str, float] = {}

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    def _make_candidate(
        self,
        name: str,
        scores: FloatArray,
        ep_var: FloatArray,
        components: tuple[str, ...],
        mask: ActionMask | None,
    ) -> BanditCandidate:
        probs = reward_scores_to_policy(
            scores,
            ep_var,
            ucb_beta=self.config.ucb_beta,
            temperature=self.config.action_temp,
            mask=mask,
        )
        sc_m, pr_m = apply_action_mask(scores, probs, mask)
        assert pr_m is not None
        return BanditCandidate(
            name=name,
            scores=sc_m,
            epistemic_var=ep_var,
            policy_probs=pr_m,
            components=components,
        )

    def build_candidates(
        self,
        anchor_out: SpecialistOutput,
        regime_out: SpecialistOutput | None,
        anchor_delta: SpecialistOutput | None,
        regime_delta: SpecialistOutput | None,
        scout_standalone: SpecialistOutput | None,
        mask: ActionMask | None = None,
    ) -> list[BanditCandidate]:
        cands = [
            self._make_candidate("anchor", anchor_out.scores, anchor_out.epistemic_var, ("anchor",), mask)
        ]
        if regime_out is not None:
            cands.append(
                self._make_candidate("regime", regime_out.scores, regime_out.epistemic_var, ("regime",), mask)
            )
        if anchor_delta is not None:
            cands.append(
                self._make_candidate(
                    "anchor+delta",
                    anchor_out.scores + anchor_delta.scores,
                    anchor_out.epistemic_var + anchor_delta.epistemic_var,
                    ("anchor", "scout_delta"),
                    mask,
                )
            )
        if regime_out is not None and regime_delta is not None:
            cands.append(
                self._make_candidate(
                    "regime+delta",
                    regime_out.scores + regime_delta.scores,
                    regime_out.epistemic_var + regime_delta.epistemic_var,
                    ("regime", "scout_delta"),
                    mask,
                )
            )
        if scout_standalone is not None:
            cands.append(
                self._make_candidate(
                    "scout", scout_standalone.scores, scout_standalone.epistemic_var, ("scout",), mask
                )
            )
        return cands

    def _aligned_weights(self, candidates: list[BanditCandidate]) -> FloatArray:
        m = len(candidates)
        if m == 0:
            return np.empty(0, dtype=np.float64)
        w = np.array([self._weights.get(c.name, 1.0 / float(m)) for c in candidates], dtype=np.float64)
        s = float(np.sum(w))
        if s <= 1e-15:
            return np.full(m, 1.0 / float(m), dtype=np.float64)
        return w / s

    def compose_unified_policy(
        self,
        candidates: list[BanditCandidate],
        p_probe: FloatArray | None,
        gamma: FloatArray | None,
        mask: ActionMask | None = None,
    ) -> tuple[FloatArray, FloatArray, str]:
        if not candidates:
            raise ValueError("candidates must be non-empty")
        w = self._aligned_weights(candidates)
        if not self._weights:
            self._weights = {c.name: float(wi) for c, wi in zip(candidates, w, strict=True)}
        n = candidates[0].policy_probs.shape[0]
        pi_base = sum(
            (float(wi) * c.policy_probs for wi, c in zip(w, candidates, strict=True)),
            np.zeros((n, self.num_arms), dtype=np.float64),
        )
        q_ens = sum(
            (float(wi) * c.scores for wi, c in zip(w, candidates, strict=True)),
            np.zeros((n, self.num_arms), dtype=np.float64),
        )
        if p_probe is not None and gamma is not None:
            g = np.clip(validate_1d_float(gamma, expected_len=n, name="gamma"), 0.0, 1.0)[:, None]
            pi_mix = (1.0 - g) * pi_base + g * p_probe
        else:
            pi_mix = pi_base

        p_floor = min(max(float(self.config.propensity_floor), 0.0), 0.5)
        if mask is None:
            uni = np.full((n, self.num_arms), 1.0 / float(self.num_arms), dtype=np.float64)
            pi_mix = (1.0 - p_floor) * pi_mix + p_floor * uni
        else:
            vm = mask.valid_mask.astype(np.float64)
            counts = np.maximum(np.sum(vm, axis=1, keepdims=True), 1.0)
            uni_m = vm / counts
            pi_mix = (1.0 - p_floor) * (pi_mix * vm) + p_floor * uni_m
            _, pi_checked = apply_action_mask(q_ens, pi_mix, mask)
            assert pi_checked is not None
            pi_mix = pi_checked

        best_idx = int(np.argmax(w))
        return pi_mix, q_ens, candidates[best_idx].name

    def on_regime_switch(self) -> None:
        if not self._weights:
            return
        m = len(self._weights)
        uni = 1.0 / float(m)
        lifted = {k: 0.5 * v + 0.5 * uni for k, v in self._weights.items()}
        s = float(sum(lifted.values()))
        self._weights = {k: v / s for k, v in lifted.items()}

    def evaluate_candidate_ope(
        self,
        candidate: BanditCandidate,
        q_hat_pre: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> dict[str, float]:
        if self.config.use_switch_dr:
            res = switch_dr_estimate(
                candidate.policy_probs,
                q_hat_pre,
                actions,
                rewards,
                propensities,
                tau_switch=self.config.switch_dr_tau,
            )
        else:
            res = dr_estimate(candidate.policy_probs, q_hat_pre, actions, rewards, propensities)
        ips = ips_estimate(candidate.policy_probs, actions, rewards, propensities)
        return {
            "value": float(res.value),
            "se": float(res.se),
            "ess": float(res.ess),
            "ips_value": float(ips.value),
        }

    def update(
        self,
        candidates: list[BanditCandidate],
        q_hat_pre: FloatArray,
        actions: IntArray,
        rewards: FloatArray,
        propensities: FloatArray,
    ) -> dict[str, float]:
        if not candidates:
            return {}
        w_prev = self._aligned_weights(candidates)
        vals = np.array(
            [
                self.evaluate_candidate_ope(c, q_hat_pre, actions, rewards, propensities)["value"]
                for c in candidates
            ],
            dtype=np.float64,
        )
        losses = -vals
        p_omd = log_barrier_omd_update(w_prev, losses, eta=float(self.config.corral_eta))
        alpha = min(max(float(self.config.corral_alpha), 0.0), 0.5)
        m = len(candidates)
        p_new = (1.0 - alpha) * p_omd + alpha / float(m)
        p_new /= np.sum(p_new)
        self._weights = {c.name: float(w) for c, w in zip(candidates, p_new, strict=True)}
        return self.weights


class ActiveProbeAgent:
    """Agent 4: Context-Space Epistemic Active Probe with adaptive bounded budget."""

    num_arms: int
    min_budget: float
    max_budget: float
    probe_temp: float

    def __init__(
        self,
        num_arms: int,
        min_budget: float = 0.015,
        max_budget: float = 0.08,
        probe_temp: float = 0.25,
    ) -> None:
        if num_arms < 1:
            raise ValueError(f"num_arms must be >= 1, got {num_arms}")
        self.num_arms = int(num_arms)
        self.min_budget = float(min_budget)
        self.max_budget = max(self.min_budget, float(max_budget))
        self.probe_temp = max(float(probe_temp), 1e-4)

    def propose(
        self,
        specialist_outputs: list[SpecialistOutput],
        reactive: object,
        mask: ActionMask | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        if not specialist_outputs:
            raise ValueError("specialist_outputs must be non-empty")
        n = specialist_outputs[0].scores.shape[0]
        if n == 0:
            return (
                np.empty((0, self.num_arms), dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        ep_mean = np.mean(np.stack([o.epistemic_var for o in specialist_outputs], axis=0), axis=0)
        if len(specialist_outputs) > 1:
            sc_stack = np.stack([o.scores for o in specialist_outputs], axis=0)
            disagree = np.var(sc_stack, axis=0)
        else:
            disagree = np.zeros_like(ep_mean)
        unc = np.sqrt(np.maximum(ep_mean + disagree, 0.0))
        p_probe = softmax(unc / self.probe_temp)
        if mask is not None:
            _, p_masked = apply_action_mask(unc, p_probe, mask)
            assert p_masked is not None
            p_probe = p_masked

        cp = float(getattr(reactive, "changepoint_prob", 0.0))
        cs = float(getattr(reactive, "covariate_shift_score", 0.0))
        row_unc = np.mean(unc, axis=1)
        signal = np.tanh(0.5 * cp + 0.25 * cs + 0.25 * row_unc)
        gamma = self.min_budget + (self.max_budget - self.min_budget) * np.clip(signal, 0.0, 1.0)
        return p_probe, gamma


@dataclass(frozen=True)
class BanditDecisionPacket:
    """Immutable decision snapshot recorded at `t_decision` for delayed-feedback maturation."""

    t_decision: int
    X: FloatArray
    actions: IntArray
    propensities: FloatArray
    q_ensemble_pre: FloatArray
    candidates: list[BanditCandidate]
    selected_candidate: str
    hot_ms: float
    cov_shift_t: float = 0.0


class TheseusBanditLoop:
    """Domain-agnostic 3+1 rapid-adaptation contextual bandit loop (Phase 1B)."""

    num_arms: int
    config: TheseusConfig
    constraint_filter: ConstraintFilter | None
    store: BanditHistoricalStore
    bank: BanditRegimeBank
    bocpd: BOCPDMonitor
    cov_shift: CovariateShiftDetector
    probe_agent: ActiveProbeAgent
    arbiter: CorralArbiter
    delay_queue: NonDeadlockingDelayQueue[BanditDecisionPacket]

    def __init__(
        self,
        num_arms: int,
        config: TheseusConfig | None = None,
        constraint_filter: ConstraintFilter | None = None,
    ) -> None:
        if num_arms < 1:
            raise ValueError(f"num_arms must be >= 1, got {num_arms}")
        self.num_arms = int(num_arms)
        self.config = config if config is not None else TheseusConfig()
        self.constraint_filter = constraint_filter
        self.store = BanditHistoricalStore(min_era_size=self.config.min_era_size)
        self.bank = BanditRegimeBank(
            num_arms=self.num_arms,
            max_regimes=self.config.max_regimes,
            slice_cap=self.config.regime_slice_cap,
            l2=self.config.regime_l2,
            hysteresis_eps=self.config.hysteresis_eps,
            incubation_batches=self.config.incubation_batches,
            dormancy_batches=self.config.dormancy_batches,
            use_hysteresis=self.config.use_hysteresis,
        )
        self.bocpd = BOCPDMonitor(
            hazard=self.config.bocpd_hazard,
            max_run_length=self.config.bocpd_max_run_length,
        )
        self.cov_shift = CovariateShiftDetector()
        self.probe_agent = ActiveProbeAgent(
            num_arms=self.num_arms,
            min_budget=self.config.probe_min_budget,
            max_budget=self.config.probe_max_budget,
        )
        self.arbiter = CorralArbiter(num_arms=self.num_arms, config=self.config)
        self.delay_queue = NonDeadlockingDelayQueue()
        self._rng = np.random.default_rng(self.config.seed)
        self._step_counter = 0
        self._ingest_step = 0
        self._last_spawn_step = -1000
        self._anchor_model: ContextualArmModel | None = None
        self._scout_model: ContextualArmModel | None = None
        self._last_cp_prob = 0.0

    def select_actions(
        self, X: FloatArray, t_decision: int | None = None
    ) -> BanditDecisionPacket:
        t0 = time.perf_counter()
        X_arr = validate_2d_float(X, name="X", allow_1d=True)
        n = X_arr.shape[0]
        t_dec = self._step_counter if t_decision is None else int(t_decision)
        if t_decision is None:
            self._step_counter += 1
        else:
            self._step_counter = max(self._step_counter, t_dec + 1)

        cov_shift_t = self.cov_shift.score_and_update(X_arr)
        mask: ActionMask | None = None
        if self.constraint_filter is not None:
            mask = ActionMask(self.constraint_filter.get_mask(X_arr, self.num_arms))

        if n == 0:
            empty_f = np.empty((0, self.num_arms), dtype=np.float64)
            empty_i = np.empty(0, dtype=np.int64)
            return BanditDecisionPacket(
                t_decision=t_dec,
                X=X_arr.copy(),
                actions=empty_i,
                propensities=np.empty(0, dtype=np.float64),
                q_ensemble_pre=empty_f,
                candidates=[],
                selected_candidate="anchor",
                hot_ms=0.0,
                cov_shift_t=cov_shift_t,
            )

        if self._anchor_model is not None:
            sc_a, ev_a = self._anchor_model.predict(X_arr)
            anchor_out = SpecialistOutput("anchor", sc_a, ev_a)
        else:
            anchor_out = SpecialistOutput(
                "anchor",
                np.zeros((n, self.num_arms), dtype=np.float64),
                np.ones((n, self.num_arms), dtype=np.float64),
            )

        regime_out: SpecialistOutput | None = None
        active_ent = self.bank.get_active_entry()
        if self.config.use_regime_pool and active_ent is not None:
            sc_r, ev_r = active_ent.model.predict(X_arr)
            regime_out = SpecialistOutput("regime", sc_r, ev_r)

        scout_out: SpecialistOutput | None = None
        if self.config.use_residual and self._scout_model is not None:
            sc_s, ev_s = self._scout_model.predict(X_arr)
            scout_out = SpecialistOutput("scout", sc_s, ev_s)

        cands = self.arbiter.build_candidates(
            anchor_out, regime_out, None, None, scout_out, mask=mask
        )
        p_probe: FloatArray | None = None
        gamma: FloatArray | None = None
        if self.config.use_active_probe:
            outs = [o for o in (anchor_out, regime_out, scout_out) if o is not None]
            reactive_proxy = type(
                "_Reactive",
                (),
                {"changepoint_prob": self._last_cp_prob, "covariate_shift_score": cov_shift_t},
            )()
            p_probe, gamma = self.probe_agent.propose(outs, reactive_proxy, mask=mask)

        pi_mix, q_ens, selected = self.arbiter.compose_unified_policy(
            cands, p_probe, gamma, mask=mask
        )
        actions = np.array(
            [int(self._rng.choice(self.num_arms, p=pi_mix[i])) for i in range(n)],
            dtype=np.int64,
        )
        propensities = pi_mix[np.arange(n), actions]
        hot_ms = (time.perf_counter() - t0) * 1000.0
        return BanditDecisionPacket(
            t_decision=t_dec,
            X=X_arr.copy(),
            actions=actions,
            propensities=propensities,
            q_ensemble_pre=q_ens,
            candidates=cands,
            selected_candidate=selected,
            hot_ms=hot_ms,
            cov_shift_t=cov_shift_t,
        )

    def _ingest_packet(self, pkt: BanditDecisionPacket, rewards: FloatArray) -> None:
        n = pkt.X.shape[0]
        if n == 0:
            return
        r_arr = validate_1d_float(rewards, expected_len=n, name="rewards")
        acts = validate_actions(pkt.actions, n, self.num_arms, name="actions")
        step = self._ingest_step
        self._ingest_step += 1

        chosen_q = pkt.q_ensemble_pre[np.arange(n), acts]
        mse = float(np.mean((chosen_q - r_arr) ** 2))
        cp_state = self.bocpd.update(mse)
        self._last_cp_prob = cp_state.changepoint_prob

        if pkt.candidates:
            self.arbiter.update(
                pkt.candidates, pkt.q_ensemble_pre, acts, r_arr, pkt.propensities
            )

        # Transfer conflict vs active regime
        conflict_trig = False
        active_ent = self.bank.get_active_entry()
        if active_ent is not None and n >= 4 and active_ent.X_raw.shape[0] >= 4:
            m_new = fit_contextual_arm_model(pkt.X, acts, r_arr, num_arms=self.num_arms, l2=self.config.regime_l2)
            cres = bandit_bidirectional_transfer_conflict(
                active_ent.X_raw,
                active_ent.a_raw,
                active_ent.r_raw,
                pkt.X,
                acts,
                r_arr,
                active_ent.model,
                m_new,
                num_arms=self.num_arms,
                tau=0.012,
                z_threshold=self.config.conflict_z,
            )
            conflict_trig = cres.triggered

        self.store.append(pkt.X, acts, r_arr, pkt.propensities)
        era_fin = self.store.maybe_finalize_era()

        if self.config.use_regime_pool:
            if not self.bank.mature_entries:
                self.bank.spawn_regime(pkt.X, acts, r_arr, step=step, immediate_mature=True)
                self._last_spawn_step = step
            else:
                self.bank.step_incubation(pkt.X, acts, r_arr, step=step)
                prev_id = self.bank.active_regime_id
                self.bank.select_active_regime(pkt.X, acts, r_arr, step=step)
                if prev_id is not None and self.bank.active_regime_id != prev_id:
                    self.arbiter.on_regime_switch()
                shift_trig = (
                    cp_state.changepoint_prob >= self.config.bocpd_shift_threshold
                    or conflict_trig
                )
                if shift_trig and (step - self._last_spawn_step) >= self.config.spawn_cooldown_batches:
                    self.bank.spawn_regime(pkt.X, acts, r_arr, step=step, immediate_mature=False)
                    self._last_spawn_step = step
                elif not shift_trig:
                    self.bank.append_to_active(pkt.X, acts, r_arr, step=step)
                self.bank.cull_dormant(step=step)

        Xa, aa, ra = self.store.get_anchor_data(
            include_unfinalized_tail=not self.config.use_firewall,
            max_rows=self.config.max_anchor_rows,
        )
        if Xa.shape[0] > 0 and (self._anchor_model is None or era_fin or not self.config.use_firewall):
            self._anchor_model = fit_contextual_arm_model(
                Xa, aa, ra, num_arms=self.num_arms, l2=self.config.anchor_l2
            )

        if self.config.use_residual:
            Xr, ar, rr, _ = self.store.get_recent(self.config.recent_window_max)
            if Xr.shape[0] > 0:
                w = max(self.config.recent_window_min, int(round(self.config.recent_window_max * (1.0 - 0.7 * self._last_cp_prob))))
                self._scout_model = fit_contextual_arm_model(
                    Xr[-w:], ar[-w:], rr[-w:], num_arms=self.num_arms, l2=self.config.residual_base_l2
                )

    def queue_feedback(
        self, packet: BanditDecisionPacket, rewards: FloatArray
    ) -> None:
        self.delay_queue.push(packet.t_decision, packet, np.asarray(rewards, dtype=np.float64))

    def ingest_ready(self, max_t: int | None = None) -> int:
        ready = self.delay_queue.pop_ready(max_t=max_t)
        for _, pkt, fb in ready:
            self._ingest_packet(pkt, fb)
        return len(ready)

    def observe_feedback(
        self, packet: BanditDecisionPacket, rewards: FloatArray
    ) -> int:
        self.queue_feedback(packet, rewards)
        return self.ingest_ready(max_t=packet.t_decision)

    def flush_pending(self) -> int:
        return self.ingest_ready(max_t=None)
