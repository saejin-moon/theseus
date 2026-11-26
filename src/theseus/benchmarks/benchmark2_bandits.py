"""Benchmark 2: Non-Stationary Switching & Delayed Contextual Bandits +
Real-World Supervised-to-Bandit INSECTS (6 arms) & Delayed Elec2 (2 arms) with
exact ground-truth counterfactual reward matrices for Switch-DR OPE verification.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from theseus.benchmarks.benchmark1_streams import load_elec2_stream, load_insects_stream


@dataclass(frozen=True)
class BanditBatch:
    """Single batch of contextual bandit interactions with exact counterfactual oracle."""

    X: np.ndarray  # shape (N, d)
    expected_rewards: np.ndarray  # shape (N, A) — exact E[r | x, a] for every arm (counterfactual oracle!)
    realized_rewards: np.ndarray  # shape (N, A) — realized noisy rewards per arm (CRN-paired across methods!)
    optimal_rewards: np.ndarray  # shape (N,) — max_a expected_rewards[i, a]
    timestamps: np.ndarray  # shape (N,)
    regime_id: int  # ground-truth regime (-1 if unknown on real streams)

    @property
    def batch_size(self) -> int:
        return int(self.X.shape[0])


@dataclass(frozen=True)
class BanditBenchmark:
    """Standardized interactive contextual bandit benchmark bundle."""

    name: str
    num_arms: int
    batches: list[BanditBatch]
    changepoint_steps: list[int]
    label_delay_batches: int = 0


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
) -> BanditBenchmark:
    """Generate a controlled-chaos non-stationary contextual bandit benchmark.

    Scenarios:
    - abrupt_recurring: 4 arm-reward regimes [0, 1, 2, 0, 1, 3, 0] with inversions + covariate shifts.
    - silent_recurring: Stationary X ~ N(0, I) while arm-reward laws invert [0, 1, 2, 0, 2, 3, 0].
    - delayed_recurring: Abrupt + recurring shifts with delayed feedback (delay_batches=2).
    """
    rng = np.random.default_rng(seed)

    # Shared cross-regime invariant arm preferences on first n_invariant features
    W_inv = np.zeros((num_arms, n_features), dtype=np.float64)
    W_inv[:, :n_invariant] = rng.normal(0.0, 0.7, size=(num_arms, n_invariant))

    d_var = n_features - n_invariant
    V0 = rng.normal(0.0, 1.0, size=(num_arms, d_var))
    V0 /= np.maximum(np.linalg.norm(V0, axis=1, keepdims=True), 1e-6)
    V0 *= 1.8

    # Regime 1: direct arm-preference inversion + cyclic arm permutation!
    V1 = -np.roll(V0, shift=1, axis=0)
    # Regime 2: orthogonal rotation + different arm permutation
    V2_raw = rng.normal(0.0, 1.0, size=(num_arms, d_var))
    for a in range(num_arms):
        V2_raw[a] -= (np.dot(V2_raw[a], V0[a]) / max(float(np.dot(V0[a], V0[a])), 1e-6)) * V0[a]
    V2 = V2_raw / np.maximum(np.linalg.norm(V2_raw, axis=1, keepdims=True), 1e-6) * 1.8
    # Regime 3: novel 4th regime contradicting Regime 2
    V3 = -np.roll(V2, shift=2, axis=0)

    # Arm-level baseline offsets per regime so optimal arm shifts sharply
    arm_biases = [
        np.linspace(-0.25, 0.25, num_arms),
        np.linspace(0.25, -0.25, num_arms),
        np.roll(np.linspace(-0.25, 0.25, num_arms), 2),
        np.roll(np.linspace(0.25, -0.25, num_arms), 3),
    ]

    regime_W = []
    regime_mu = []
    for r_idx, V in enumerate([V0, V1, V2, V3]):
        Wr = W_inv.copy()
        Wr[:, n_invariant:] = V
        regime_W.append(Wr)
        if scenario == "silent_recurring":
            regime_mu.append(np.zeros(n_features, dtype=np.float64))
        else:
            mu = np.zeros(n_features, dtype=np.float64)
            if r_idx > 0:
                mu[n_invariant:] = rng.normal(0.0, 0.45, size=d_var)
            regime_mu.append(mu)

    if scenario == "abrupt_recurring":
        schedule = [0, 1, 2, 0, 1, 3, 0]
        eff_delay = delay_batches
    elif scenario == "silent_recurring":
        schedule = [0, 1, 2, 0, 2, 3, 0]
        eff_delay = delay_batches
    elif scenario == "delayed_recurring":
        schedule = [0, 1, 2, 0, 1, 3, 0]
        eff_delay = max(delay_batches, 2)
    else:
        raise ValueError(f"Unknown bandit scenario: {scenario}")

    batches: list[BanditBatch] = []
    changepoint_steps: list[int] = []
    t_cur = 0

    for era_idx, r_id in enumerate(schedule):
        if era_idx > 0:
            changepoint_steps.append(len(batches))
        Wr = regime_W[r_id]
        br = arm_biases[r_id]
        mu = regime_mu[r_id]

        for _ in range(era_batches):
            X = rng.normal(0.0, 1.0, size=(batch_size, n_features)) + mu[None, :]
            raw = X @ Wr.T + br[None, :]  # (N, A)
            exp_r = 1.0 / (1.0 + np.exp(-np.clip(raw, -10.0, 10.0)))
            # Controlled-chaos bounded reward in [0, 1] with realistic irreducible noise
            realized = np.clip(exp_r + rng.normal(0.0, reward_noise_std, size=exp_r.shape), 0.0, 1.0)
            opt_r = np.max(exp_r, axis=1)
            ts = np.arange(t_cur, t_cur + batch_size, dtype=np.float64)
            t_cur += batch_size
            batches.append(
                BanditBatch(
                    X=X,
                    expected_rewards=exp_r,
                    realized_rewards=realized,
                    optimal_rewards=opt_r,
                    timestamps=ts,
                    regime_id=r_id,
                )
            )

    return BanditBenchmark(
        name=f"bandit_{scenario}",
        num_arms=num_arms,
        batches=batches,
        changepoint_steps=changepoint_steps,
        label_delay_batches=eff_delay,
    )


def _supervised_to_bandit(
    name: str,
    batches_sup: list,
    num_arms: int,
    label_delay_batches: int = 0,
) -> BanditBenchmark:
    """Dudik et al. (2011) exact supervised-to-bandit conversion:
    reward(x_i, a) = 1[a == y_i], providing an exact counterfactual reward oracle for OPE!
    """
    b_batches: list[BanditBatch] = []
    for sb in batches_sup:
        assert sb.y is not None
        n = sb.batch_size
        y_int = np.asarray(sb.y, dtype=np.int64).reshape(n)
        one_hot = np.zeros((n, num_arms), dtype=np.float64)
        one_hot[np.arange(n), y_int] = 1.0
        b_batches.append(
            BanditBatch(
                X=sb.X,
                expected_rewards=one_hot,
                realized_rewards=one_hot,
                optimal_rewards=np.ones(n, dtype=np.float64),
                timestamps=sb.timestamps,
                regime_id=-1,
            )
        )
    return BanditBenchmark(
        name=name,
        num_arms=num_arms,
        batches=b_batches,
        changepoint_steps=[],
        label_delay_batches=label_delay_batches,
    )


def load_insects_bandit(
    variant: str = "abrupt_balanced",
    batch_size: int = 100,
    max_rows: int | None = 25000,
) -> BanditBenchmark:
    """Real-world 6-arm contextual bandit from INSECTS with exact counterfactual rewards."""
    sup = load_insects_stream(variant=variant, batch_size=batch_size, max_rows=max_rows)
    return _supervised_to_bandit(
        name=f"insects_bandit_{variant}",
        batches_sup=sup.batches,
        num_arms=sup.task_spec.num_outputs,
        label_delay_batches=0,
    )


def load_elec2_bandit(
    delay_steps: int = 24,
    batch_size: int = 24,
    max_rows: int | None = 25000,
) -> BanditBenchmark:
    """Real-world 2-arm delayed contextual bandit from Elec2."""
    sup = load_elec2_stream(delay_steps=delay_steps, batch_size=batch_size, max_rows=max_rows)
    return _supervised_to_bandit(
        name=f"elec2_bandit_delay{delay_steps}",
        batches_sup=sup.batches,
        num_arms=2,
        label_delay_batches=sup.label_delay_batches,
    )
