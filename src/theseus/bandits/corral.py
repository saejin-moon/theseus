"""Unified-Propensity CorralArbiter (Log-Barrier OMD + Fixed-Share Restart + Smooth KL Inertia)
composing Meta-Arbiter policies and ActiveProbeAgent into ONE masked, floored distribution
p_final(a | x) BEFORE action sampling so Switch-DR and CORRAL stay 100% unbiased.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from theseus.bandits.models import reward_scores_to_policy
from theseus.bandits.ope import dr_estimate, ips_estimate, switch_dr_estimate
from theseus.core.types import ActionMask, SpecialistOutput, TheseusConfig, apply_action_mask


@dataclass(frozen=True)
class BanditCandidate:
    """Single isolated or residual-hybrid contextual bandit candidate policy."""

    name: str
    scores: np.ndarray  # expected arm rewards (N, A)
    epistemic_var: np.ndarray  # (N, A)
    policy_probs: np.ndarray  # (N, A) strictly valid masked action distribution
    components: tuple[str, ...]


def log_barrier_omd_update(
    p_prev: np.ndarray,
    losses: np.ndarray,
    eta: float,
) -> np.ndarray:
    """Exact CORRAL (Agarwal et al., COLT 2017) log-barrier OMD update:
    p_new[m] = 1 / (1 / p_prev[m] + eta * losses[m] - lam*) with sum(p_new) == 1.
    """
    p = np.maximum(np.asarray(p_prev, dtype=np.float64), 1e-9)
    p /= float(np.sum(p))
    shifted_l = np.asarray(losses, dtype=np.float64) - float(np.min(losses))
    inv_p = 1.0 / p + float(eta) * shifted_l

    # f(lam) = sum(1 / (inv_p - lam)) is strictly increasing on (-inf, min(inv_p))
    hi_limit = float(np.min(inv_p)) - 1e-12
    lo = hi_limit - 1.0
    while float(np.sum(1.0 / (inv_p - lo))) > 1.0:
        lo -= max(1.0, abs(lo))
    hi = hi_limit - 1e-12
    while float(np.sum(1.0 / (inv_p - hi))) < 1.0:
        hi = 0.5 * (hi + float(np.min(inv_p)))

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = float(np.sum(1.0 / (inv_p - mid)))
        if val > 1.0:
            hi = mid
        else:
            lo = mid

    p_new = 1.0 / (inv_p - 0.5 * (lo + hi))
    p_new = np.maximum(p_new, 1e-9)
    p_new /= float(np.sum(p_new))
    return p_new


class CorralArbiter:
    """Builds bandit candidates, enforces Unified Mixture Propensity Logging, and updates
    candidate weights via Log-Barrier OMD (CORRAL) on Switch-DR counterfactual values.
    """

    def __init__(self, num_arms: int, config: TheseusConfig) -> None:
        self.num_arms = int(num_arms)
        self.config = config
        self._weights: dict[str, float] = {}

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    def _sync_keys(self, names: list[str]) -> None:
        if not self._weights or set(self._weights.keys()) != set(names):
            u = 1.0 / max(len(names), 1)
            prev_total = sum(self._weights.get(k, 0.0) for k in names)
            if prev_total <= 1e-12:
                self._weights = {k: u for k in names}
            else:
                raw = {k: self._weights.get(k, 0.5 * u) for k in names}
                s = sum(raw.values())
                self._weights = {k: v / s for k, v in raw.items()}

    def build_candidates(
        self,
        anchor_out: SpecialistOutput,
        regime_out: SpecialistOutput | None,
        anchor_delta: SpecialistOutput | None,
        regime_delta: SpecialistOutput | None,
        scout_standalone: SpecialistOutput | None,
        mask: ActionMask | None = None,
    ) -> list[BanditCandidate]:
        cands: list[BanditCandidate] = []
        beta = self.config.ucb_beta
        temp = self.config.action_temp

        def add(name: str, sc: np.ndarray, var: np.ndarray, comps: tuple[str, ...]) -> None:
            pi = reward_scores_to_policy(sc, var, ucb_beta=beta, temperature=temp, mask=mask)
            cands.append(BanditCandidate(name=name, scores=sc, epistemic_var=var, policy_probs=pi, components=comps))

        add("anchor_only", anchor_out.scores, anchor_out.epistemic_var, ("anchor",))
        if self.config.use_regime_pool and regime_out is not None:
            add("regime_only", regime_out.scores, regime_out.epistemic_var, ("regime",))
        if self.config.use_residual and scout_standalone is not None:
            add("scout_standalone", scout_standalone.scores, scout_standalone.epistemic_var, ("residual",))
        if self.config.use_residual and anchor_delta is not None:
            add(
                "anchor_plus_residual",
                anchor_out.scores + anchor_delta.scores,
                anchor_out.epistemic_var + anchor_delta.epistemic_var,
                ("anchor", "residual"),
            )
        if self.config.use_regime_pool and regime_out is not None:
            if self.config.use_residual and regime_delta is not None:
                add(
                    "regime_plus_residual",
                    regime_out.scores + regime_delta.scores,
                    regime_out.epistemic_var + regime_delta.epistemic_var,
                    ("regime", "residual"),
                )
            prec_a = 1.0 / np.maximum(anchor_out.epistemic_var, 1e-6)
            prec_r = 1.0 / np.maximum(regime_out.epistemic_var, 1e-6)
            blend_sc = (prec_a * anchor_out.scores + prec_r * regime_out.scores) / (prec_a + prec_r)
            blend_var = 1.0 / (prec_a + prec_r)
            add("precision_blend", blend_sc, blend_var, ("anchor", "regime"))

        self._sync_keys([c.name for c in cands])
        return cands

    def compose_unified_policy(
        self,
        candidates: list[BanditCandidate],
        p_probe: np.ndarray | None,
        gamma: np.ndarray | None,
        mask: ActionMask | None = None,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Compose Meta-Arbiter mixture + ActiveProbeAgent into ONE masked, floored
        propensity distribution `p_final(a | x)` BEFORE sampling!

        Returns `(p_final, q_ensemble, selected_candidate_name)`.
        """
        names = [c.name for c in candidates]
        self._sync_keys(names)
        w_vec = np.array([self._weights[n] for n in names], dtype=np.float64)
        w_vec /= float(np.sum(w_vec))
        selected = names[int(np.argmax(w_vec))]

        n = candidates[0].policy_probs.shape[0]
        p_arb = np.zeros((n, self.num_arms), dtype=np.float64)
        q_ens = np.zeros((n, self.num_arms), dtype=np.float64)
        for w_c, cand in zip(w_vec, candidates, strict=True):
            p_arb += w_c * cand.policy_probs
            q_ens += w_c * cand.scores

        if self.config.use_active_probe and p_probe is not None and gamma is not None:
            p_mix = (1.0 - gamma) * p_arb + gamma * p_probe
        else:
            p_mix = p_arb

        # Apply ActionMask FIRST, then apply uniform exploration floor ONLY across valid arms!
        if mask is not None:
            valid = mask.valid_mask
            valid_counts = np.maximum(np.sum(valid, axis=1, keepdims=True).astype(np.float64), 1.0)
            uniform_valid = valid.astype(np.float64) / valid_counts
            _, p_mix = apply_action_mask(q_ens, p_mix, mask)
            assert p_mix is not None
        else:
            uniform_valid = np.full((n, self.num_arms), 1.0 / self.num_arms, dtype=np.float64)

        eps = float(np.clip(self.config.propensity_floor, 0.0, 0.25))
        p_final = (1.0 - eps) * p_mix + eps * uniform_valid
        # Final exact normalization & mask guard
        _, p_final = apply_action_mask(q_ens, p_final, mask)
        assert p_final is not None
        return p_final, q_ens, selected

    def on_regime_switch(self) -> None:
        """Reset stale log-barrier penalties on regime-dependent candidates when
        BanditRegimeBank switches `active_regime_id` or promotes a newly incubated regime.
        """
        if not self._weights:
            return
        u = 1.0 / len(self._weights)
        for key in ("regime_only", "regime_plus_residual"):
            if key in self._weights:
                self._weights[key] = max(self._weights[key], u)
        total = sum(self._weights.values())
        if total > 1e-12:
            self._weights = {k: v / total for k, v in self._weights.items()}

    def update(
        self,
        candidates: list[BanditCandidate],
        q_hat_pre: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        propensities: np.ndarray,
    ) -> dict[str, float]:
        """Update CORRAL log-barrier weights using unbiased Switch-DR (or IPS/DR) estimates
        computed with pre-feedback `q_hat_pre` and exact logged `propensities`.
        """
        names = [c.name for c in candidates]
        self._sync_keys(names)

        est_values = np.empty(len(candidates), dtype=np.float64)
        val_map: dict[str, float] = {}
        for i, cand in enumerate(candidates):
            if self.config.use_switch_dr:
                res = switch_dr_estimate(
                    cand.policy_probs,
                    q_hat_pre,
                    actions,
                    rewards,
                    propensities,
                    tau_switch=self.config.switch_dr_tau,
                )
            else:
                res = ips_estimate(cand.policy_probs, actions, rewards, propensities)
            est_values[i] = res.value
            val_map[cand.name] = res.value

        # Convert counterfactual values to non-negative losses (higher value -> lower loss)
        losses = float(np.max(est_values)) - est_values
        w_prev = np.array([self._weights[n] for n in names], dtype=np.float64)
        w_prev /= float(np.sum(w_prev))

        # 1. Exact CORRAL log-barrier OMD update
        w_omd = log_barrier_omd_update(w_prev, losses, eta=self.config.corral_eta)

        # 2. Fixed-Share mixing floor (prevents permanent starvation across regime flips)
        alpha = float(np.clip(self.config.corral_alpha, 0.0, 0.3))
        w_fs = (1.0 - alpha) * w_omd + alpha / len(names)

        # 3. Smooth KL switching inertia (preserves strictly positive stochastic weights!)
        rho = float(np.clip(self.config.kl_inertia * 0.5, 0.0, 0.5))
        log_w = (1.0 - rho) * np.log(np.maximum(w_fs, 1e-12)) + rho * np.log(
            np.maximum(w_prev, 1e-12)
        )
        log_w -= float(np.max(log_w))
        w_new = np.exp(log_w)
        w_new /= float(np.sum(w_new))

        self._weights = {n: float(w) for n, w in zip(names, w_new, strict=True)}
        return val_map

    def evaluate_candidate_ope(
        self,
        candidate: BanditCandidate,
        q_hat_pre: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        propensities: np.ndarray,
    ) -> dict[str, float]:
        """Return IPS, DR, and Switch-DR diagnostics for Critic telemetry."""
        return {
            "ips": ips_estimate(candidate.policy_probs, actions, rewards, propensities).value,
            "dr": dr_estimate(candidate.policy_probs, q_hat_pre, actions, rewards, propensities).value,
            "switch_dr": switch_dr_estimate(
                candidate.policy_probs,
                q_hat_pre,
                actions,
                rewards,
                propensities,
                tau_switch=self.config.switch_dr_tau,
            ).value,
        }
