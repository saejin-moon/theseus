"""Unified supervised, contextual bandit, RL MDP, commerce (P1-P8), and OPE benchmarks."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
from river import datasets as river_datasets

from theseus.core.types import (
    BoolArray,
    ConstraintFilter,
    DataBatch,
    FloatArray,
    IntArray,
    MaskPredicateFn,
    OnlineFeatureScaler,
    TaskSpec,
)
from theseus.engine.config import CrossMerchantPrior
from theseus.engine.explain import BusinessGuardrailFilter


@dataclass(frozen=True)
class BenchmarkStream:
    """Supervised non-stationary benchmark stream."""

    name: str
    task_spec: TaskSpec
    batches: list[DataBatch]
    changepoint_steps: list[int]
    label_delay_batches: int = 0
    oracle_losses: FloatArray | None = None
    regime_ids: IntArray | None = None


@dataclass(frozen=True)
class BanditBatch:
    """Single batch of a simulated or semi-synthetic contextual bandit benchmark."""

    X: FloatArray
    expected_rewards: FloatArray
    realized_rewards: FloatArray
    optimal_actions: IntArray
    optimal_rewards: FloatArray
    regime_id: int = 0
    timestamps: FloatArray | None = None

    @property
    def batch_size(self) -> int:
        return int(self.X.shape[0])


@dataclass(frozen=True)
class BanditBenchmark:
    """Contextual bandit benchmark stream with counterfactual rewards."""

    name: str
    num_arms: int
    batches: list[BanditBatch]
    changepoint_steps: list[int]
    label_delay_batches: int = 0


@dataclass(frozen=True)
class CommerceBatch:
    """Single batch of a commerce/payment decision benchmark."""

    X: FloatArray
    expected_rewards: FloatArray
    realized_rewards: FloatArray
    valid_mask: BoolArray
    baseline_actions: IntArray
    optimal_valid_rewards: FloatArray
    is_peak_event: bool = False
    is_legitimate: BoolArray | None = None
    decline_arm_idx: int | None = None
    fraud_slip_probs: tuple[float, ...] | None = None

    @property
    def batch_size(self) -> int:
        return int(self.X.shape[0])


@dataclass(frozen=True)
class CommerceBenchmark:
    """End-to-end commerce/payment benchmark specification."""

    name: str
    unit_label: str
    num_arms: int
    feature_names: tuple[str, ...]
    arm_names: tuple[str, ...]
    batches: list[CommerceBatch]
    delay_batches: int
    guardrail_mask_fn: MaskPredicateFn
    guardrail_reason: str = "margin_or_risk_guardrail"


@dataclass(frozen=True)
class LoggedBanditBatch:
    """Logged contextual bandit batch for counterfactual OPE evaluation."""

    X: FloatArray
    actions: IntArray
    rewards: FloatArray
    propensities: FloatArray
    valid_mask: BoolArray

    @property
    def batch_size(self) -> int:
        return int(self.X.shape[0])


@dataclass(frozen=True)
class LoggedBanditOPEBenchmark:
    """Real logged-bandit OPE benchmark (e.g., ZOZOTOWN Open Bandit Dataset)."""

    name: str
    num_arms: int
    feature_names: tuple[str, ...]
    arm_names: tuple[str, ...]
    batches: list[LoggedBanditBatch]
    delay_batches: int = 0
    total_rows: int = 0
    n_dev_prefix_batches: int = 0
    logging_ctr: float = 0.0
    guardrail_filter: ConstraintFilter | None = None


@dataclass(frozen=True)
class MDPStepResult:
    """Single environment transition for multi-step MDP benchmarks."""

    next_state: FloatArray
    reward: float
    regime_id: int


class SeasonalInventoryPricingMDP:
    """Multi-step non-stationary RL environment (seasonal inventory & dynamic pricing)."""

    num_arms: int
    state_dim: int

    def __init__(self, seed: int = 0, horizon: int = 480) -> None:
        self.num_arms = 5
        self.state_dim = 6
        self._seed = int(seed)
        self._horizon = int(horizon)
        self._rng = np.random.default_rng(self._seed)
        self._step = 0
        self._inventory = 15.0
        self._demand_base = 5.0
        self._prices = np.array([8.0, 10.0, 12.0, 15.0, 18.0], dtype=np.float64)
        self._regime_period = max(60, self._horizon // 4)
        self.reset()

    def _current_regime(self) -> int:
        return (self._step // self._regime_period) % 3

    def _obs(self) -> FloatArray:
        phase = 2.0 * math.pi * float(self._step % self._regime_period) / float(self._regime_period)
        reg = float(self._current_regime())
        return np.array(
            [
                self._inventory / 30.0,
                math.sin(phase),
                math.cos(phase),
                self._demand_base / 10.0,
                reg / 2.0,
                1.0,
            ],
            dtype=np.float64,
        )

    def reset(self) -> FloatArray:
        self._rng = np.random.default_rng(self._seed)
        self._step = 0
        self._inventory = 15.0
        self._demand_base = 5.0
        return self._obs()

    def step(self, action: int) -> MDPStepResult:
        if action < 0 or action >= self.num_arms:
            raise ValueError(f"action {action} out of [0, {self.num_arms})")
        reg = self._current_regime()
        price = float(self._prices[action])
        elasticity = (0.15, 0.28, 0.08)[reg]
        base_d = (6.5, 4.5, 8.0)[reg]
        phase = 2.0 * math.pi * float(self._step % self._regime_period) / float(self._regime_period)
        season_boost = 1.5 * math.sin(phase)
        expected_d = max(0.2, base_d + season_boost - elasticity * (price - 10.0))
        demand = max(0.0, float(expected_d + self._rng.normal(0.0, 0.6)))
        sold = min(self._inventory, demand)
        stockout_pen = 0.8 * max(0.0, demand - self._inventory)
        holding_cost = 0.15 * max(0.0, self._inventory - sold)
        reward = 0.1 * (sold * (price - 6.0) - holding_cost - stockout_pen)

        replenish = 5.0 if (self._inventory - sold) < 8.0 else 1.0
        self._inventory = float(np.clip(self._inventory - sold + replenish, 0.0, 40.0))
        self._demand_base = expected_d
        self._step += 1
        return MDPStepResult(next_state=self._obs(), reward=float(reward), regime_id=reg)


def _default_cache_root() -> Path:
    return Path.home() / ".cache" / "theseus"


def generate_controlled_chaos_stream(
    scenario: str = "abrupt_recurring",
    seed: int = 0,
    batch_size: int = 25,
    era_batches: int = 16,
    noise_rate: float = 0.12,
    n_features: int = 12,
    n_invariant: int = 4,
) -> BenchmarkStream:
    """Generate non-stationary supervised stream with invariant + shifting causal rules."""
    rng = np.random.default_rng(int(seed))
    w_inv = rng.normal(scale=0.8, size=n_invariant)
    w_regimes = [rng.normal(scale=1.5, size=n_features - n_invariant) for _ in range(3)]
    if scenario == "abrupt_recurring":
        era_seq = [0, 1, 0, 2]
    elif scenario == "abrupt_novel":
        era_seq = [0, 1, 2, 0]
    else:
        era_seq = [0, 1, 2, 1]

    batches: list[DataBatch] = []
    changepoints: list[int] = []
    regime_ids: list[int] = []
    oracle_losses: list[float] = []
    step = 0

    for e_idx, reg in enumerate(era_seq):
        if e_idx > 0:
            changepoints.append(step)
        w_sp = w_regimes[reg]
        for b in range(era_batches):
            X = rng.normal(size=(batch_size, n_features))
            if scenario == "gradual" and e_idx > 0 and b < 4:
                blend = float(b + 1) / 4.0
                w_prev = w_regimes[era_seq[e_idx - 1]]
                w_eff = (1.0 - blend) * w_prev + blend * w_sp
            else:
                w_eff = w_sp
            logits = X[:, :n_invariant] @ w_inv + X[:, n_invariant:] @ w_eff
            probs_pos = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
            y_clean = (rng.uniform(size=batch_size) < probs_pos).astype(np.int64)
            flip = rng.uniform(size=batch_size) < noise_rate
            y = np.where(flip, 1 - y_clean, y_clean)
            ts = np.arange(step * batch_size, (step + 1) * batch_size, dtype=np.float64)
            batches.append(DataBatch(X=X, y=y, timestamps=ts))
            p_c = np.clip(probs_pos * (1.0 - noise_rate) + (1.0 - probs_pos) * noise_rate, 1e-6, 1.0 - 1e-6)
            oracle_losses.append(float(-np.mean(y * np.log(p_c) + (1 - y) * np.log(1.0 - p_c))))
            regime_ids.append(reg)
            step += 1

    return BenchmarkStream(
        name=f"chaos_{scenario}",
        task_spec=TaskSpec("binary", 2),
        batches=batches,
        changepoint_steps=changepoints,
        label_delay_batches=0,
        oracle_losses=np.asarray(oracle_losses, dtype=np.float64),
        regime_ids=np.asarray(regime_ids, dtype=np.int64),
    )


def _river_to_stream(
    dataset: object,
    name: str,
    batch_size: int,
    max_rows: int | None,
    delay_batches: int = 0,
) -> BenchmarkStream:
    xs: list[list[float]] = []
    ys_raw: list[object] = []
    keys: list[str] | None = None
    for idx, (x_dict, y_val) in enumerate(dataset):  # type: ignore[arg-type]
        if max_rows is not None and idx >= max_rows:
            break
        if keys is None:
            keys = sorted(x_dict.keys())
        xs.append(
            [
                float(x_dict[k])
                if isinstance(x_dict[k], (int, float))
                else float(int.from_bytes(hashlib.blake2b(str(x_dict[k]).encode(), digest_size=4).digest(), "little") % 100)
                for k in keys
            ]
        )
        ys_raw.append(y_val)

    classes = sorted({str(v) for v in ys_raw})
    cls_map = {c: i for i, c in enumerate(classes)}
    X_all = np.asarray(xs, dtype=np.float64)
    y_all = np.array([cls_map[str(v)] for v in ys_raw], dtype=np.int64)
    n_tot = X_all.shape[0]
    n_batches = max(1, n_tot // batch_size)
    batches: list[DataBatch] = []
    for b in range(n_batches):
        lo = b * batch_size
        hi = min(n_tot, lo + batch_size)
        if hi <= lo:
            break
        ts = np.arange(lo, hi, dtype=np.float64)
        batches.append(DataBatch(X=X_all[lo:hi], y=y_all[lo:hi], timestamps=ts))
    k_cls = max(2, len(classes))
    ts_spec = TaskSpec("binary" if k_cls == 2 else "multiclass", k_cls)
    cps = [n_batches // 4, n_batches // 2, (3 * n_batches) // 4] if n_batches >= 8 else []
    return BenchmarkStream(
        name=name,
        task_spec=ts_spec,
        batches=batches,
        changepoint_steps=cps,
        label_delay_batches=delay_batches,
    )


def load_insects_stream(
    variant: str = "abrupt_balanced",
    batch_size: int = 100,
    max_rows: int | None = 25000,
) -> BenchmarkStream:
    ds = river_datasets.Insects(variant=variant)
    return _river_to_stream(ds, f"insects_{variant}", batch_size=batch_size, max_rows=max_rows)


def load_elec2_stream(
    delay_steps: int = 24,
    batch_size: int = 24,
    max_rows: int | None = 12000,
) -> BenchmarkStream:
    ds = river_datasets.Elec2()
    delay_b = max(0, int(delay_steps) // max(1, int(batch_size)))
    return _river_to_stream(ds, "elec2", batch_size=batch_size, max_rows=max_rows, delay_batches=delay_b)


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
    """Generate non-stationary contextual bandit benchmark with counterfactual rewards."""
    rng = np.random.default_rng(int(seed))
    w_inv = rng.normal(scale=0.5, size=(num_arms, n_invariant))
    w_regimes = [rng.normal(scale=0.9, size=(num_arms, n_features - n_invariant)) for _ in range(3)]
    era_seq = [0, 1, 0, 2] if scenario == "abrupt_recurring" else [0, 1, 2, 0]

    batches: list[BanditBatch] = []
    changepoints: list[int] = []
    step = 0
    for e_idx, reg in enumerate(era_seq):
        if e_idx > 0:
            changepoints.append(step)
        w_sp = w_regimes[reg]
        for b in range(era_batches):
            X = rng.normal(size=(batch_size, n_features))
            if scenario == "gradual" and e_idx > 0 and b < 4:
                blend = float(b + 1) / 4.0
                w_eff = (1.0 - blend) * w_regimes[era_seq[e_idx - 1]] + blend * w_sp
            else:
                w_eff = w_sp
            logits = X[:, :n_invariant] @ w_inv.T + X[:, n_invariant:] @ w_eff.T
            exp_r = 1.0 / (1.0 + np.exp(-np.clip(logits, -10.0, 10.0)))
            real_r = exp_r + rng.normal(0.0, reward_noise_std, size=(batch_size, num_arms))
            opt_a = np.argmax(exp_r, axis=1)
            opt_r = exp_r[np.arange(batch_size), opt_a]
            ts = np.arange(step * batch_size, (step + 1) * batch_size, dtype=np.float64)
            batches.append(
                BanditBatch(
                    X=X,
                    expected_rewards=exp_r,
                    realized_rewards=real_r,
                    optimal_actions=opt_a,
                    optimal_rewards=opt_r,
                    regime_id=reg,
                    timestamps=ts,
                )
            )
            step += 1

    return BanditBenchmark(
        name=f"bandit_{scenario}",
        num_arms=num_arms,
        batches=batches,
        changepoint_steps=changepoints,
        label_delay_batches=delay_batches,
    )


def _stream_to_bandit(stream: BenchmarkStream, seed: int = 0) -> BanditBenchmark:
    rng = np.random.default_rng(int(seed))
    num_arms = stream.task_spec.num_outputs
    batches: list[BanditBatch] = []
    for b in stream.batches:
        assert b.y is not None
        n = b.batch_size
        y_int = np.asarray(b.y, dtype=np.int64)
        exp_r = np.zeros((n, num_arms), dtype=np.float64)
        exp_r[np.arange(n), y_int] = 1.0
        real_r = exp_r + rng.normal(0.0, 0.02, size=(n, num_arms))
        batches.append(
            BanditBatch(
                X=b.X,
                expected_rewards=exp_r,
                realized_rewards=real_r,
                optimal_actions=y_int,
                optimal_rewards=np.ones(n, dtype=np.float64),
                timestamps=b.timestamps,
            )
        )
    return BanditBenchmark(
        name=stream.name,
        num_arms=num_arms,
        batches=batches,
        changepoint_steps=stream.changepoint_steps,
        label_delay_batches=stream.label_delay_batches,
    )


def load_insects_bandit(
    variant: str = "abrupt_balanced",
    batch_size: int = 100,
    max_rows: int | None = 25000,
) -> BanditBenchmark:
    return _stream_to_bandit(load_insects_stream(variant=variant, batch_size=batch_size, max_rows=max_rows))


def load_elec2_bandit(
    delay_steps: int = 24,
    batch_size: int = 24,
    max_rows: int | None = 25000,
) -> BanditBenchmark:
    return _stream_to_bandit(load_elec2_stream(delay_steps=delay_steps, batch_size=batch_size, max_rows=max_rows))


def load_bike_sharing_bandit(
    batch_size: int = 48,
    delay_batches: int = 1,
    seed: int = 0,
    cache_dir: Path | None = None,
) -> BanditBenchmark:
    root = cache_dir if cache_dir is not None else _default_cache_root() / "research_ext"
    pq = root / "uci_bike_sharing_hourly.parquet"
    csv = root / "hour.csv"
    con = duckdb.connect()
    if pq.exists():
        df_rows = con.execute(
            f"SELECT season, yr, mnth, hr, holiday, weekday, workingday, weathersit, temp, atemp, hum, windspeed, cnt FROM read_parquet('{pq}') ORDER BY instant"
        ).fetchall()
    elif csv.exists():
        df_rows = con.execute(
            f"SELECT season, yr, mnth, hr, holiday, weekday, workingday, weathersit, temp, atemp, hum, windspeed, cnt FROM read_csv_auto('{csv}') ORDER BY instant"
        ).fetchall()
    else:
        return generate_switching_bandit("abrupt_recurring", seed=seed, num_arms=4, delay_batches=delay_batches)

    arr = np.asarray(df_rows, dtype=np.float64)
    X_all = arr[:, :-1]
    cnt = arr[:, -1] / 500.0
    rng = np.random.default_rng(int(seed))
    num_arms = 4
    prices = np.array([0.8, 1.0, 1.25, 1.5], dtype=np.float64)
    n_tot = X_all.shape[0]
    exp_r = np.zeros((n_tot, num_arms), dtype=np.float64)
    for a in range(num_arms):
        elast = 1.0 - 0.6 * (prices[a] - 1.0) * (1.0 + 0.3 * X_all[:, 8])
        exp_r[:, a] = cnt * np.maximum(0.1, elast) * prices[a]
    real_r = exp_r + rng.normal(0.0, 0.05, size=exp_r.shape)
    opt_a = np.argmax(exp_r, axis=1)
    opt_r = exp_r[np.arange(n_tot), opt_a]

    batches: list[BanditBatch] = []
    n_b = max(1, n_tot // batch_size)
    for b in range(n_b):
        lo, hi = b * batch_size, min(n_tot, (b + 1) * batch_size)
        batches.append(
            BanditBatch(
                X=X_all[lo:hi],
                expected_rewards=exp_r[lo:hi],
                realized_rewards=real_r[lo:hi],
                optimal_actions=opt_a[lo:hi],
                optimal_rewards=opt_r[lo:hi],
                regime_id=int(X_all[lo, 0]) % 4,
            )
        )
    return BanditBenchmark(
        name="bike_sharing",
        num_arms=num_arms,
        batches=batches,
        changepoint_steps=[n_b // 4, n_b // 2, (3 * n_b) // 4],
        label_delay_batches=delay_batches,
    )


def make_bandit_benchmark(
    stream_key: str,
    seed: int = 0,
    max_rows: int | None = 25000,
) -> BanditBenchmark:
    key = stream_key.lower()
    if key in ("abrupt_recurring", "gradual", "abrupt_novel", "silent_recurring", "delayed_recurring"):
        delay = 4 if key == "delayed_recurring" else 0
        scen = "abrupt_recurring" if key in ("delayed_recurring", "silent_recurring") else key
        bm = generate_switching_bandit(scenario=scen, seed=seed, delay_batches=delay)
        return BanditBenchmark(
            name=f"bandit_{key}",
            num_arms=bm.num_arms,
            batches=bm.batches,
            changepoint_steps=bm.changepoint_steps,
            label_delay_batches=bm.label_delay_batches,
        )
    if key.startswith("insects"):
        var = key.replace("insects_", "") if "_" in key else "abrupt_balanced"
        if var == "reoccurring":
            var = "incremental_reoccurring_balanced"
        return load_insects_bandit(variant=var, max_rows=max_rows)
    if key == "elec2":
        return load_elec2_bandit(max_rows=max_rows)
    if key == "bike_sharing":
        return load_bike_sharing_bandit(seed=seed)
    return generate_switching_bandit(scenario="abrupt_recurring", seed=seed)


def _offer_guardrail_mask(X: FloatArray, num_arms: int) -> BoolArray:
    """Arm 0 (0% discount) is always allowed; deep discounts blocked when gross margin col 0 is low."""
    n = X.shape[0]
    mask = np.ones((n, num_arms), dtype=np.bool_)
    if num_arms > 2 and X.shape[1] >= 1:
        low_margin = X[:, 0] < -0.5
        mask[low_margin, -1] = False
        if num_arms > 3:
            very_low = X[:, 0] < -1.0
            mask[very_low, -2] = False
    mask[:, 0] = True
    return mask


def _risk_guardrail_mask(X: FloatArray, num_arms: int) -> BoolArray:
    """Block unchallenged approve (arm 0) on high risk score col 0 while keeping decline valid."""
    n = X.shape[0]
    mask = np.ones((n, num_arms), dtype=np.bool_)
    if num_arms > 1 and X.shape[1] >= 1:
        high_risk = X[:, 0] > 1.0
        mask[high_risk, 0] = False
    mask[:, -1] = True
    return mask


def generate_shopify_offer_benchmark(
    seed: int = 0,
    n_days: int = 180,
    batch_size: int = 32,
    delay_days: int = 3,
) -> CommerceBenchmark:
    rng = np.random.default_rng(int(seed))
    num_arms = 4
    f_names = ("margin_z", "intent_z", "basket_val_z", "repeat_buyer", "device_mob", "season_sin", "season_cos")
    a_names = ("no_offer", "off_10pct", "off_20pct", "off_30pct")
    discounts = np.array([0.0, 0.10, 0.20, 0.30], dtype=np.float64)
    batches: list[CommerceBatch] = []

    for day in range(n_days):
        phase = 2.0 * math.pi * float(day) / 45.0
        is_peak = (day % 60) in (25, 26, 27)
        reg = (day // 45) % 2
        X = rng.normal(size=(batch_size, len(f_names)))
        X[:, 5] = math.sin(phase)
        X[:, 6] = math.cos(phase)
        basket = 60.0 + 20.0 * X[:, 2] + (25.0 if is_peak else 0.0)
        base_margin = np.clip(0.38 + 0.08 * X[:, 0], 0.12, 0.65)
        sens = 1.2 + 0.5 * reg + 0.4 * X[:, 1]
        logits = (-0.6 + 0.7 * X[:, 1] + 0.3 * X[:, 3])[:, None] + sens[:, None] * discounts[None, :] * 4.0
        conv_p = 1.0 / (1.0 + np.exp(-np.clip(logits, -10.0, 10.0)))
        exp_r = conv_p * basket[:, None] * (base_margin[:, None] - discounts[None, :])
        conv_real = (rng.uniform(size=conv_p.shape) < conv_p).astype(np.float64)
        real_r = conv_real * basket[:, None] * (base_margin[:, None] - discounts[None, :])
        mask = _offer_guardrail_mask(X, num_arms)
        valid_exp = np.where(mask, exp_r, -1e9)
        opt_r = np.max(valid_exp, axis=1)
        base_acts = np.where(X[:, 1] > 0.5, 1, 0).astype(np.int64)
        batches.append(
            CommerceBatch(
                X=X,
                expected_rewards=exp_r,
                realized_rewards=real_r,
                valid_mask=mask,
                baseline_actions=base_acts,
                optimal_valid_rewards=opt_r,
                is_peak_event=is_peak,
            )
        )
    return CommerceBenchmark(
        name="shopify_offer",
        unit_label="$",
        num_arms=num_arms,
        feature_names=f_names,
        arm_names=a_names,
        batches=batches,
        delay_batches=max(0, int(delay_days)),
        guardrail_mask_fn=_offer_guardrail_mask,
    )


def generate_stripe_payment_benchmark(
    seed: int = 0,
    n_days: int = 180,
    batch_size: int = 36,
    delay_days: int = 14,
) -> CommerceBenchmark:
    rng = np.random.default_rng(int(seed))
    num_arms = 4
    f_names = ("risk_score_z", "amount_z", "velocity_z", "avs_match", "bin_trust", "cross_border")
    a_names = ("approve", "3ds_light", "3ds_strict", "decline")
    slip_probs = (1.0, 0.45, 0.15, 0.0)
    friction_pass = np.array([1.0, 0.92, 0.80, 0.0], dtype=np.float64)
    batches: list[CommerceBatch] = []

    for day in range(n_days):
        is_peak = (day % 60) in (30, 31)
        reg = (day // 45) % 2
        X = rng.normal(size=(batch_size, len(f_names)))
        fraud_logit = -2.2 + 1.4 * X[:, 0] + 0.5 * X[:, 2] + 0.4 * reg + (0.8 if is_peak else 0.0)
        p_fraud = 1.0 / (1.0 + np.exp(-np.clip(fraud_logit, -10.0, 10.0)))
        is_fraud = rng.uniform(size=batch_size) < p_fraud
        is_legit = ~is_fraud
        amt = np.maximum(20.0, 80.0 + 30.0 * X[:, 1])
        margin_val = 0.03 * amt
        cb_cost = 1.25 * amt

        slip_arr = np.asarray(slip_probs, dtype=np.float64)
        exp_r = (
            (1.0 - p_fraud)[:, None] * friction_pass[None, :] * margin_val[:, None]
            - p_fraud[:, None] * slip_arr[None, :] * cb_cost[:, None]
        )
        real_r = np.zeros_like(exp_r)
        for a in range(num_arms):
            passed = rng.uniform(size=batch_size) < (slip_probs[a] if a < 3 else 0.0)
            legit_pass = rng.uniform(size=batch_size) < friction_pass[a]
            real_r[:, a] = np.where(
                is_legit,
                np.where(legit_pass, margin_val, 0.0),
                np.where(passed, -cb_cost, 0.0),
            )
        mask = _risk_guardrail_mask(X, num_arms)
        opt_r = np.max(np.where(mask, exp_r, -1e9), axis=1)
        base_acts = np.where(X[:, 0] > 1.0, 3, np.where(X[:, 0] > 0.2, 1, 0)).astype(np.int64)
        batches.append(
            CommerceBatch(
                X=X,
                expected_rewards=exp_r,
                realized_rewards=real_r,
                valid_mask=mask,
                baseline_actions=base_acts,
                optimal_valid_rewards=opt_r,
                is_peak_event=is_peak,
                is_legitimate=is_legit,
                decline_arm_idx=3,
                fraud_slip_probs=slip_probs,
            )
        )
    return CommerceBenchmark(
        name="stripe_payment",
        unit_label="$",
        num_arms=num_arms,
        feature_names=f_names,
        arm_names=a_names,
        batches=batches,
        delay_batches=max(0, int(delay_days)),
        guardrail_mask_fn=_risk_guardrail_mask,
    )


def generate_smb_low_volume_stress_benchmark(
    seed: int = 0,
    n_days: int = 180,
    batch_size: int = 15,
    delay_days: int = 14,
) -> CommerceBenchmark:
    bench = generate_stripe_payment_benchmark(
        seed=seed, n_days=n_days, batch_size=batch_size, delay_days=delay_days
    )
    return CommerceBenchmark(
        name="smb_low_volume",
        unit_label=bench.unit_label,
        num_arms=bench.num_arms,
        feature_names=bench.feature_names,
        arm_names=bench.arm_names,
        batches=bench.batches,
        delay_batches=bench.delay_batches,
        guardrail_mask_fn=bench.guardrail_mask_fn,
        guardrail_reason=bench.guardrail_reason,
    )


def build_smb_peer_cohort_prior(
    exclude_seed: int,
    n_peers: int = 4,
    n_days: int = 120,
    batch_size: int = 15,
    delay_days: int = 14,
    ridge_l2: float = 1.0,
    effective_obs_per_arm: float = 45.0,
    peer_base_seed: int = 9100,
) -> CrossMerchantPrior:
    """Distill Empirical-Bayes CrossMerchantPrior from disjoint peer merchants."""
    Xs: list[FloatArray] = []
    acts_all: list[IntArray] = []
    rews_all: list[FloatArray] = []
    num_arms = 4
    feat_dim = 6
    collected = 0
    cand_seed = int(peer_base_seed)

    while collected < n_peers:
        if cand_seed == exclude_seed:
            cand_seed += 1
            continue
        pb = generate_smb_low_volume_stress_benchmark(
            seed=cand_seed, n_days=n_days, batch_size=batch_size, delay_days=delay_days
        )
        num_arms = pb.num_arms
        feat_dim = len(pb.feature_names)
        rng_p = np.random.default_rng(cand_seed + 500)
        for batch in pb.batches:
            Xs.append(batch.X)
            a_b = np.array(
                [int(rng_p.choice(np.flatnonzero(batch.valid_mask[i]))) for i in range(batch.batch_size)],
                dtype=np.int64,
            )
            acts_all.append(a_b)
            rews_all.append(batch.realized_rewards[np.arange(batch.batch_size), a_b])
        collected += 1
        cand_seed += 1

    X_cat = np.vstack(Xs)
    a_cat = np.concatenate(acts_all)
    r_cat = np.concatenate(rews_all)

    scaler = OnlineFeatureScaler(dim=feat_dim, std_clip=8.0)
    X_std = scaler.transform_and_update(X_cat)
    phi = np.hstack([np.ones((X_std.shape[0], 1), dtype=np.float64), X_std])
    p = feat_dim + 1
    prior_theta = np.zeros((num_arms, p), dtype=np.float64)
    prior_prec = np.zeros((num_arms, p, p), dtype=np.float64)
    res_sq: list[float] = []

    for a in range(num_arms):
        idx = a_cat == a
        reg_mat = np.eye(p, dtype=np.float64) * max(ridge_l2, 1e-4)
        if not np.any(idx):
            prior_prec[a] = reg_mat
            continue
        phi_a = phi[idx]
        r_a = r_cat[idx]
        gram = reg_mat + phi_a.T @ phi_a
        theta_a = np.linalg.solve(gram, phi_a.T @ r_a)
        prior_theta[a] = theta_a
        scale_obs = min(1.0, float(effective_obs_per_arm) / max(float(phi_a.shape[0]), 1.0))
        prior_prec[a] = reg_mat + scale_obs * (phi_a.T @ phi_a)
        err = r_a - phi_a @ theta_a
        res_sq.extend((err**2).tolist())

    sigma2 = max(float(np.mean(res_sq)) if res_sq else 1.0, 1e-4)
    return CrossMerchantPrior(
        num_arms=num_arms,
        feature_dim=feat_dim,
        prior_theta=prior_theta,
        prior_precision=prior_prec,
        feature_mean=scaler.mean.copy(),
        feature_m2=scaler.m2.copy(),
        feature_n=scaler.n,
        residual_sigma2=sigma2,
        cohort_size=n_peers,
        excluded_merchant_id=exclude_seed,
    )


def generate_ad_creative_landing_routing_benchmark(
    seed: int = 0,
    n_days: int = 180,
    batch_size: int = 36,
    delay_days: int = 7,
) -> CommerceBenchmark:
    rng = np.random.default_rng(int(seed))
    num_arms = 4
    f_names = ("intent_z", "audience_fit", "device_score", "recency", "freq_cap", "season")
    a_names = ("hero_fast", "video_demo", "social_proof", "direct_checkout")
    batches: list[CommerceBatch] = []

    for day in range(n_days):
        is_peak = (day % 45) in (20, 21)
        reg = (day // 45) % 2
        X = rng.normal(size=(batch_size, len(f_names)))
        X[:, 5] = math.sin(2.0 * math.pi * day / 60.0)
        arm_bias = np.array([-3.3, -3.1 + 0.4 * reg, -3.2 - 0.3 * reg, -3.4], dtype=np.float64)
        logits = (
            arm_bias[None, :]
            + 0.6 * X[:, 0:1]
            + np.column_stack([X[:, 1], X[:, 2], X[:, 3], -X[:, 4]]) * 0.5
        )
        p_ctr = 1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))
        real_r = (rng.uniform(size=p_ctr.shape) < p_ctr).astype(np.float64)
        mask = np.ones((batch_size, num_arms), dtype=np.bool_)
        mask[X[:, 4] > 1.5, 3] = False
        opt_r = np.max(np.where(mask, p_ctr, -1e9), axis=1)
        base_acts = np.zeros(batch_size, dtype=np.int64)
        batches.append(
            CommerceBatch(
                X=X,
                expected_rewards=p_ctr,
                realized_rewards=real_r,
                valid_mask=mask,
                baseline_actions=base_acts,
                optimal_valid_rewards=opt_r,
                is_peak_event=is_peak,
            )
        )
    return CommerceBenchmark(
        name="ad_routing",
        unit_label="CTR ",
        num_arms=num_arms,
        feature_names=f_names,
        arm_names=a_names,
        batches=batches,
        delay_batches=max(0, int(delay_days)),
        guardrail_mask_fn=lambda X_in, k: np.column_stack(
            [np.ones((X_in.shape[0], k - 1), dtype=np.bool_), ~(X_in[:, 4] > 1.5)]
        ),
    )


def _commerce_from_tabular(
    name: str,
    X_all: FloatArray,
    y_signal: FloatArray,
    f_names: tuple[str, ...],
    batch_size: int,
    seed: int,
    delay_batches: int = 2,
    is_risk: bool = False,
) -> CommerceBenchmark:
    rng = np.random.default_rng(int(seed))
    n_tot = X_all.shape[0]
    num_arms = 4
    w_arm = np.array([0.0, 0.15, 0.25, -0.1], dtype=np.float64)
    sig_std = (y_signal - np.mean(y_signal)) / max(float(np.std(y_signal)), 1e-6)
    exp_r = np.zeros((n_tot, num_arms), dtype=np.float64)
    for a in range(num_arms):
        exp_r[:, a] = 0.5 + 0.3 * sig_std + w_arm[a] * (X_all[:, 0] - np.mean(X_all[:, 0])) / max(float(np.std(X_all[:, 0])), 1e-6)
    real_r = exp_r + rng.normal(0.0, 0.05, size=exp_r.shape)
    mask_fn = _risk_guardrail_mask if is_risk else _offer_guardrail_mask
    batches: list[CommerceBatch] = []
    n_b = max(1, n_tot // batch_size)
    for b in range(n_b):
        lo, hi = b * batch_size, min(n_tot, (b + 1) * batch_size)
        Xb = X_all[lo:hi]
        mb = mask_fn(Xb, num_arms)
        opt_r = np.max(np.where(mb, exp_r[lo:hi], -1e9), axis=1)
        batches.append(
            CommerceBatch(
                X=Xb,
                expected_rewards=exp_r[lo:hi],
                realized_rewards=real_r[lo:hi],
                valid_mask=mb,
                baseline_actions=np.zeros(Xb.shape[0], dtype=np.int64),
                optimal_valid_rewards=opt_r,
            )
        )
    return CommerceBenchmark(
        name=name,
        unit_label="$",
        num_arms=num_arms,
        feature_names=f_names,
        arm_names=("arm_0", "arm_1", "arm_2", "arm_3"),
        batches=batches,
        delay_batches=delay_batches,
        guardrail_mask_fn=mask_fn,
    )


def load_uci_online_retail_benchmark(
    batch_size: int = 160,
    max_invoices: int | None = None,
    seed: int = 0,
    cache_dir: Path | None = None,
) -> CommerceBenchmark:
    root = cache_dir if cache_dir is not None else _default_cache_root() / "commerce"
    pq = root / "uci_online_retail_ii_invoices_v2.parquet"
    if not pq.exists():
        pq = root / "uci_online_retail_ii_invoices.parquet"
    if not pq.exists():
        return generate_shopify_offer_benchmark(seed=seed, batch_size=batch_size)
    lim = f"LIMIT {int(max_invoices)}" if max_invoices is not None else ""
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT is_uk, line_items, total_units, avg_unit_price, month_num, dow_num, hour_num, basket_value FROM read_parquet('{pq}') ORDER BY invoice_ts {lim}"
    ).fetchall()
    arr = np.asarray(rows, dtype=np.float64)
    return _commerce_from_tabular(
        "uci_online_retail",
        arr[:, :-1],
        arr[:, -1],
        ("is_uk", "line_items", "total_units", "avg_unit_price", "month_num", "dow_num", "hour_num"),
        batch_size=batch_size,
        seed=seed,
    )


def load_uci_online_shoppers_benchmark(
    batch_size: int = 96,
    seed: int = 0,
    cache_dir: Path | None = None,
) -> CommerceBenchmark:
    root = cache_dir if cache_dir is not None else _default_cache_root() / "commerce"
    pq = root / "uci_online_shoppers.parquet"
    if not pq.exists():
        return generate_shopify_offer_benchmark(seed=seed, batch_size=batch_size)
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT Administrative, Administrative_Duration, Informational, Informational_Duration, ProductRelated, ProductRelated_Duration, BounceRates, ExitRates, PageValues, SpecialDay, OperatingSystems, Browser, Region, TrafficType, CAST(Weekend AS DOUBLE), CAST(Revenue AS DOUBLE) FROM read_parquet('{pq}')"
    ).fetchall()
    arr = np.asarray(rows, dtype=np.float64)
    return _commerce_from_tabular(
        "uci_online_shoppers",
        arr[:, :-1],
        arr[:, -1],
        tuple(f"f{i}" for i in range(arr.shape[1] - 1)),
        batch_size=batch_size,
        seed=seed,
    )


def load_uci_credit_default_benchmark(
    batch_size: int = 120,
    seed: int = 0,
    cache_dir: Path | None = None,
) -> CommerceBenchmark:
    root = cache_dir if cache_dir is not None else _default_cache_root() / "commerce"
    pq = root / "uci_credit_default.parquet"
    if not pq.exists():
        return generate_stripe_payment_benchmark(seed=seed, batch_size=batch_size)
    con = duckdb.connect()
    cols = ", ".join(f"x{i}" for i in range(1, 24))
    rows = con.execute(
        f"SELECT {cols}, CAST(y AS DOUBLE) FROM read_parquet('{pq}') ORDER BY id"
    ).fetchall()
    arr = np.asarray(rows, dtype=np.float64)
    return _commerce_from_tabular(
        "uci_credit_default",
        arr[:, :-1],
        1.0 - arr[:, -1],
        tuple(f"x{i}" for i in range(1, 24)),
        batch_size=batch_size,
        seed=seed,
        is_risk=True,
    )


def load_zozo_open_bandit_dataset(
    max_rows: int = 30_000,
    full: bool = False,
    batch_size: int = 250,
    local_full_dir: Path | None = None,
    cache_dir: Path | None = None,
    subcampaign: Literal["all", "men", "women"] = "all",
    feature_mode: Literal["compact", "onehot"] = "compact",
    local_zip_path: Path | None = None,
) -> LoggedBanditOPEBenchmark:
    """Load ZOZOTOWN Open Bandit Dataset from local cache with zero-leakage causal schema."""
    _ = (local_full_dir, local_zip_path)
    root = cache_dir if cache_dir is not None else _default_cache_root() / "commerce"
    if full:
        pq = root / f"zozo_obd_full_random_{subcampaign}.parquet"
    else:
        pq = root / "zozo_obd_random_v2.parquet"
        if not pq.exists():
            pq = root / "zozo_obd_v1.parquet"
    if not pq.exists():
        raise FileNotFoundError(f"Cached ZOZOTOWN parquet not found at {pq}")

    con = duckdb.connect()
    limit_sql = "" if full else f"LIMIT {int(max_rows)}"
    rows = con.execute(
        f"SELECT item_id, click, propensity_score, uf0, uf1, uf2, uf3, aff0, aff1, aff2, aff3 FROM read_parquet('{pq}') ORDER BY ts {limit_sql}"
    ).fetchall()

    total_raw = len(rows)
    n_batches = max(1, total_raw // batch_size)
    n_eff = n_batches * batch_size
    rows = rows[:n_eff]
    n_dev_prefix = max(1, int(0.25 * n_batches))
    dev_rows = min(n_eff, n_dev_prefix * batch_size)

    item_ids = sorted({int(r[0]) for r in rows})
    item_map = {it: idx for idx, it in enumerate(item_ids)}
    num_arms = len(item_ids)
    actions_all = np.array([item_map[int(r[0])] for r in rows], dtype=np.int64)
    rewards_all = np.array([float(r[1]) for r in rows], dtype=np.float64)
    props_all = np.clip(np.array([float(r[2]) for r in rows], dtype=np.float64), 1e-4, 1.0)
    logging_ctr = float(np.mean(rewards_all)) if n_eff > 0 else 0.0

    aff_mat = np.array([[float(r[7]), float(r[8]), float(r[9]), float(r[10])] for r in rows], dtype=np.float64)
    if feature_mode == "onehot":
        # Causal one-hot vocabulary from warmup prefix ONLY, with explicit __OOV__ bucket
        oh_parts: list[FloatArray] = [aff_mat]
        f_names: list[str] = ["aff0", "aff1", "aff2", "aff3"]
        for col_idx, uf_name in enumerate(("uf0", "uf1", "uf2", "uf3")):
            vocab = sorted({str(r[3 + col_idx]) for r in rows[:dev_rows]})
            vmap = {val: idx for idx, val in enumerate(vocab)}
            oov_idx = len(vocab)
            oh = np.zeros((n_eff, oov_idx + 1), dtype=np.float64)
            for i, r in enumerate(rows):
                j = vmap.get(str(r[3 + col_idx]), oov_idx)
                oh[i, j] = 1.0
            oh_parts.append(oh)
            f_names.extend([f"{uf_name}_{v}" for v in vocab] + [f"{uf_name}___OOV__"])
        X_all = np.hstack(oh_parts)
    else:
        uf_num = np.array(
            [
                [
                    float(int.from_bytes(hashlib.blake2b(str(r[3 + c]).encode(), digest_size=4).digest(), "little") % 64) / 64.0
                    for c in range(4)
                ]
                for r in rows
            ],
            dtype=np.float64,
        )
        X_all = np.hstack([aff_mat, uf_num])
        f_names = ["aff0", "aff1", "aff2", "aff3", "uf0_h", "uf1_h", "uf2_h", "uf3_h"]

    batches: list[LoggedBanditBatch] = []
    for b in range(n_batches):
        lo, hi = b * batch_size, (b + 1) * batch_size
        batches.append(
            LoggedBanditBatch(
                X=X_all[lo:hi],
                actions=actions_all[lo:hi],
                rewards=rewards_all[lo:hi],
                propensities=props_all[lo:hi],
                valid_mask=np.ones((hi - lo, num_arms), dtype=np.bool_),
            )
        )

    return LoggedBanditOPEBenchmark(
        name=f"zozo_{subcampaign}_{feature_mode}",
        num_arms=num_arms,
        feature_names=tuple(f_names),
        arm_names=tuple(f"item_{it}" for it in item_ids),
        batches=batches,
        delay_batches=0,
        total_rows=n_eff,
        n_dev_prefix_batches=n_dev_prefix,
        logging_ctr=logging_ctr,
        guardrail_filter=BusinessGuardrailFilter(
            lambda X_in, k: np.ones((X_in.shape[0], k), dtype=np.bool_),
            reason="zozo_all_valid",
        ),
    )


def make_commerce_benchmark(b_key: str, seed: int = 0) -> CommerceBenchmark:
    key = b_key.lower()
    if key == "shopify_offer":
        return generate_shopify_offer_benchmark(seed=seed)
    if key == "stripe_payment":
        return generate_stripe_payment_benchmark(seed=seed)
    if key == "smb_low_volume":
        return generate_smb_low_volume_stress_benchmark(seed=seed)
    if key == "ad_routing":
        return generate_ad_creative_landing_routing_benchmark(seed=seed)
    if key == "uci_online_retail":
        return load_uci_online_retail_benchmark(seed=seed)
    if key == "uci_online_shoppers":
        return load_uci_online_shoppers_benchmark(seed=seed)
    if key == "uci_credit_default":
        return load_uci_credit_default_benchmark(seed=seed)
    return generate_shopify_offer_benchmark(seed=seed)
