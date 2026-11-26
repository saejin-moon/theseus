"""Benchmark 1: Controlled-Chaos Concept-Drift Streams + Real-World INSECTS & Delayed Elec2.

All synthetic streams model realistic 'controlled chaos' (10-15% irreducible label noise)
combining cross-regime invariant features with shifting/recurring regime-specific rules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from theseus.core.types import DataBatch, TaskSpec


@dataclass(frozen=True)
class BenchmarkStream:
    """Standardized streaming benchmark bundle."""

    name: str
    task_spec: TaskSpec
    batches: list[DataBatch]
    regime_ids: np.ndarray  # shape (num_batches,), -1 if unknown on real streams
    changepoint_steps: list[int]  # 0-based batch indices where regime switches occur
    label_delay_batches: int = 0  # > 0 for delayed-label Elec2 anti-leakage control
    oracle_losses: np.ndarray | None = None


def generate_controlled_chaos_stream(
    scenario: str = "abrupt_recurring",
    seed: int = 0,
    batch_size: int = 25,
    era_batches: int = 16,
    noise_rate: float = 0.12,
    n_features: int = 12,
    n_invariant: int = 4,
) -> BenchmarkStream:
    """Generate a controlled-chaos binary classification stream with known changepoints.

    Scenarios:
    - abrupt_recurring: Regimes [0, 1, 2, 0, 1, 3, 0] with covariate + rule shifts.
    - silent_recurring: Stationary X ~ N(0, I) while decision law flips [0, 1, 2, 0, 2, 3].
    - gradual_mixed: Smooth sigmoid transitions blended with abrupt recurring jumps.
    - nonlinear_recurring: Shared linear invariants + regime-specific quadratic/interaction rules.
    """
    rng = np.random.default_rng(seed)
    task_spec = TaskSpec(task_type="binary", num_outputs=2)

    # Cross-regime invariant weights (shared across ALL regimes)
    w_inv = np.zeros(n_features, dtype=np.float64)
    w_inv[:n_invariant] = rng.normal(0.0, 1.0, size=n_invariant)
    w_inv[:n_invariant] *= 1.4 / max(float(np.linalg.norm(w_inv[:n_invariant])), 1e-6)

    # 4 distinct regime-specific weight vectors on remaining coordinates (with genuine contradictions)
    d_var = n_features - n_invariant
    base_v0 = rng.normal(0.0, 1.0, size=d_var)
    base_v0 *= 2.2 / max(float(np.linalg.norm(base_v0)), 1e-6)
    base_v1 = -base_v0.copy()  # direct rule inversion!
    raw_v2 = rng.normal(0.0, 1.0, size=d_var)
    # Orthogonalize v2 against v0
    raw_v2 -= (np.dot(raw_v2, base_v0) / max(float(np.dot(base_v0, base_v0)), 1e-6)) * base_v0
    base_v2 = raw_v2 * (2.2 / max(float(np.linalg.norm(raw_v2)), 1e-6))
    base_v3 = -base_v2.copy()  # novel 4th regime contradicting regime 2

    regime_weights = []
    regime_cov_shifts = []
    for r_idx, v in enumerate([base_v0, base_v1, base_v2, base_v3]):
        w_r = w_inv.copy()
        w_r[n_invariant:] = v
        regime_weights.append(w_r)
        if scenario == "silent_recurring":
            regime_cov_shifts.append(np.zeros(n_features, dtype=np.float64))
        else:
            shift = np.zeros(n_features, dtype=np.float64)
            shift[n_invariant:] = rng.normal(0.0, 0.55, size=d_var) * (1.0 if r_idx > 0 else 0.0)
            regime_cov_shifts.append(shift)

    # Regime-specific nonlinear interaction matrices for nonlinear_recurring
    quad_signs = [1.0, -1.0, 0.5, -1.5]

    if scenario == "abrupt_recurring":
        schedule = [0, 1, 2, 0, 1, 3, 0]
    elif scenario == "silent_recurring":
        schedule = [0, 1, 2, 0, 2, 3, 0]
    elif scenario == "gradual_mixed":
        schedule = [0, 1, 2, 0, 3, 1]
    elif scenario == "nonlinear_recurring":
        schedule = [0, 1, 2, 0, 3, 1]
    else:
        raise ValueError(f"Unknown synthetic scenario: {scenario}")

    batches: list[DataBatch] = []
    regime_ids: list[int] = []
    changepoint_steps: list[int] = []
    oracle_losses: list[float] = []
    t_cursor = 0

    for era_idx, r_id in enumerate(schedule):
        if era_idx > 0:
            changepoint_steps.append(len(batches))
        prev_r_id = schedule[era_idx - 1] if era_idx > 0 else r_id

        for b_in_era in range(era_batches):
            if scenario == "gradual_mixed" and era_idx > 0 and era_idx in (1, 2):
                # Smooth 4-batch transition blend between prev_r_id and r_id
                blend = float(1.0 / (1.0 + np.exp(-1.5 * (b_in_era - 1.5))))
                w_eff = (1.0 - blend) * regime_weights[prev_r_id] + blend * regime_weights[r_id]
                mu_eff = (
                    (1.0 - blend) * regime_cov_shifts[prev_r_id] + blend * regime_cov_shifts[r_id]
                )
            else:
                w_eff = regime_weights[r_id]
                mu_eff = regime_cov_shifts[r_id]

            X = rng.normal(0.0, 1.0, size=(batch_size, n_features)) + mu_eff[None, :]
            margin = X @ w_eff

            if scenario == "nonlinear_recurring":
                # Regime-specific interaction + quadratic terms on variable coordinates
                i0, i1, i2 = n_invariant, n_invariant + 1, n_invariant + 2
                nl_term = quad_signs[r_id] * (X[:, i0] * X[:, i1] + 0.6 * (X[:, i2] ** 2 - 1.0))
                margin = margin + nl_term

            # Clean Bayes-optimal probability with controlled-chaos label-flip floor
            raw_p1 = 1.0 / (1.0 + np.exp(-np.clip(margin, -15.0, 15.0)))
            true_p1 = (1.0 - noise_rate) * raw_p1 + 0.5 * noise_rate
            true_probs = np.column_stack([1.0 - true_p1, true_p1])
            y = (rng.uniform(0.0, 1.0, size=batch_size) < true_p1).astype(np.int64)

            p_y = np.clip(true_probs[np.arange(batch_size), y], 1e-12, 1.0)
            oracle_losses.append(float(np.mean(-np.log(p_y))))

            ts = np.arange(t_cursor, t_cursor + batch_size, dtype=np.float64)
            t_cursor += batch_size
            batches.append(DataBatch(X=X, y=y, timestamps=ts))
            regime_ids.append(r_id)

    return BenchmarkStream(
        name=f"synth_{scenario}",
        task_spec=task_spec,
        batches=batches,
        regime_ids=np.array(regime_ids, dtype=np.int64),
        changepoint_steps=changepoint_steps,
        label_delay_batches=0,
        oracle_losses=np.array(oracle_losses, dtype=np.float64),
    )


def load_insects_stream(
    variant: str = "abrupt_balanced",
    batch_size: int = 100,
    max_rows: int | None = 25000,
) -> BenchmarkStream:
    """Load real-world 6-class INSECTS concept-drift benchmark via `river.datasets.Insects`.

    Valid variants include 'abrupt_balanced', 'incremental_reoccurring_balanced', 'gradual_balanced'.
    """
    from river import datasets

    ds = datasets.Insects(variant=variant)
    X_rows: list[list[float]] = []
    y_raw: list[str] = []
    feature_keys: list[str] | None = None

    for idx, (x_dict, y_val) in enumerate(ds):
        if max_rows is not None and idx >= max_rows:
            break
        if feature_keys is None:
            feature_keys = sorted(x_dict.keys())
        X_rows.append([float(x_dict[k]) for k in feature_keys])
        y_raw.append(str(y_val))

    if not X_rows:
        raise RuntimeError(f"INSECTS variant '{variant}' returned 0 rows")

    classes = sorted(set(y_raw))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    X_all = np.asarray(X_rows, dtype=np.float64)
    y_all = np.array([class_to_idx[c] for c in y_raw], dtype=np.int64)
    n_classes = len(classes)
    task_spec = TaskSpec(
        task_type="multiclass" if n_classes >= 3 else "binary",
        num_outputs=n_classes,
    )

    batches: list[DataBatch] = []
    for start in range(0, X_all.shape[0] - batch_size + 1, batch_size):
        end = start + batch_size
        batches.append(
            DataBatch(
                X=X_all[start:end],
                y=y_all[start:end],
                timestamps=np.arange(start, end, dtype=np.float64),
            )
        )

    return BenchmarkStream(
        name=f"insects_{variant}",
        task_spec=task_spec,
        batches=batches,
        regime_ids=np.full(len(batches), -1, dtype=np.int64),
        changepoint_steps=[],
        label_delay_batches=0,
    )


def load_elec2_stream(
    delay_steps: int = 24,
    batch_size: int = 24,
    max_rows: int | None = 12000,
) -> BenchmarkStream:
    """Load real-world Elec2 stream via `river.datasets.Elec2` with exact batch-aligned delay.

    Using batch_size=24 (12 hours) ensures delay_steps=24 -> exact 1 batch (12h) and
    delay_steps=48 -> exact 2 batches (24h), genuinely distinguishing delay24 vs. delay48.
    """
    from river import datasets

    ds = datasets.Elec2()
    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    feature_keys: list[str] | None = None

    for idx, (x_dict, y_val) in enumerate(ds):
        if max_rows is not None and idx >= max_rows:
            break
        if feature_keys is None:
            feature_keys = sorted(x_dict.keys())
        X_rows.append([float(x_dict[k]) for k in feature_keys])
        y_rows.append(1 if bool(y_val) else 0)

    X_all = np.asarray(X_rows, dtype=np.float64)
    y_all = np.asarray(y_rows, dtype=np.int64)
    task_spec = TaskSpec(task_type="binary", num_outputs=2)

    batches: list[DataBatch] = []
    for start in range(0, X_all.shape[0] - batch_size + 1, batch_size):
        end = start + batch_size
        batches.append(
            DataBatch(
                X=X_all[start:end],
                y=y_all[start:end],
                timestamps=np.arange(start, end, dtype=np.float64),
            )
        )

    delay_batches = int(np.ceil(delay_steps / max(batch_size, 1))) if delay_steps > 0 else 0
    return BenchmarkStream(
        name=f"elec2_delay{delay_steps}",
        task_spec=task_spec,
        batches=batches,
        regime_ids=np.full(len(batches), -1, dtype=np.int64),
        changepoint_steps=[],
        label_delay_batches=delay_batches,
    )
