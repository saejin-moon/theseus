# Theseus

Dual-timescale decision engine for **non-stationary, delayed-feedback** contextual bandits and supervised streams.

Theseus separates stable long-horizon structure from rapid regime shifts so a learner does not have to choose between being too slow to react and too noisy to trust:

1. **Slow backbone** (`PluggableSlowBackbone`): regularized Ridge with optional exponential forgetting (`gamma`), firewalled LightGBM nonlinear promotion (2-fold CV gate), and depth-4 residual trees (3-block forward CV gate with shrinkage).
2. **Fast residual & drift adaptation** (`TheseusEngine`): Student-t BOCPD changepoint detection, fast residual updates with re-anchoring, lag-calibration gating, pending-Gram delay tracking, immune/regime memory, and sparse IRLS Fisher-conditioning guards.
3. **Layer 2 loops** (`theseus.loops`):
   - `TheseusLoop` for supervised concept drift (probability-space Fixed-Share mixture, Laplace variance-tempered deltas, global GLM + RFF anchors, mature `RegimeBank` pool, `Learn++.NSE` sliding pool, and firewalled LightGBM specialist).
   - `TheseusBanditLoop` for contextual bandits.
   - `TheseusMDPQAgent` for non-stationary MDP control.

## Architecture

The package is organized as a 4-layer acyclic DAG under `src/theseus/` with `.pyi` type stubs across all modules:

| Layer | Package | Modules |
|---|---|---|
| 0 | `theseus.core` | `types`, `math`, `drift`, `memory`, `ope` |
| 1 | `theseus.engine` | `config`, `backbone`, `residual`, `explain`, `adaptive` |
| 2 | `theseus.loops` | `supervised`, `bandit`, `mdp` |
| 3 | `theseus.eval` | `benchmarks`, `baselines`, `runner` |

See [SPEC.md](SPEC.md) for formal contracts and invariants, and [dev.log](dev.log) for the refactor and verification log.

## Installation

Requires Python `3.12`. Using [uv](https://docs.astral.sh/uv/):

```bash
uv sync --group dev
```

For benchmark baselines (`duckdb`, `river`, `vowpalwabbit`, `catboost`):

```bash
uv sync --extra eval --group dev
```

Or with `pip`:

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
from theseus import AdaptiveConfig, TheseusEngine

config = AdaptiveConfig.for_research(num_arms=5)
engine = TheseusEngine(config=config)
```

Three promoted `AdaptiveConfig` presets are provided in `src/theseus/engine/config.py`:

| Preset | `exploration_mode` | `anneal_ucb` | `igw_gamma_mult` | `backbone_gamma` | `backbone_cp_forget` | `tree_residual_only` |
|---|---|---:|---:|---:|---|---|
| `for_bounded_margin(K)` | `igw` | `True` | `4.0` | `1.0` | `False` | `False` |
| `for_research(K)` | `igw` | `True` | `2.5` | `0.996` | `True` | `False` |
| `for_sparse_ctr(K)` | `deterministic` | `True` | `4.0` | `1.0` | `False` | `True` |

## Benchmark Highlights

> Note: raw `results/` JSON files and external `data/` traces are `.gitignore`d and not bundled in this repository. Benchmark runners live in `src/theseus/eval/runner.py`.

### Contextual Bandit SOTA (6 streams, 11 methods)

Mean rank across 6 benchmarks (10 seeds on synthetic streams, 1 chronological trace on real streams): **`TheseusEngine` 2.67 (#1)**, ahead of `VWSquareCB` (4.33), `DLinUCB` (5.00), `DelayDLinUCB` (5.17), `DiscountedLinTS` (5.17), `MASTER` (6.33), `NeuralLinearTS` (6.50), `TheseusBandit` (6.67), `GuardedCatBoost` (7.17), `DRLearner` (7.67), and `RiverARF` (9.33).

| Stream | `TheseusEngine` Regret (Rank) | Best Competitor / Runner-Up | Hot (ms) |
|---|---|---|---:|
| `abrupt_recurring` | `0.0835 ± 0.0043` (#1) | `DLinUCB` `0.0898 ± 0.0066` | 1.233 |
| `delayed_recurring` (`τ=4`) | `0.1598 ± 0.0106` (#1) | `DiscountedLinTS` `0.1765 ± 0.0180` | 1.123 |
| `elec2` | `0.2134` (#3) | `DRLearner` `0.2019`, `GuardedCatBoost` `0.2084` | 0.765 |
| `insects_abrupt_balanced` | `0.7189` (#3) | `VWSquareCB` `0.6951`, `MASTER` `0.7155` | 3.470 |
| `insects_reoccurring` | `0.5439` (#2) | `VWSquareCB` `0.5399` (`10.254 ms`) | 3.362 |
| `bike_sharing` | `0.0126` (#6) | `GuardedCatBoost`/`DRLearner` `0.0031`, `DLinUCB` `0.0038` | 1.413 |

### Commerce & Payment Suite (0 constraint violations across all 8)

| Benchmark | Theseus | Static Rules | Static ML | Lift vs Rules | Hot (ms) |
|---|---:|---:|---:|---:|---:|
| `shopify_offer` | `$47,914.58` | `$48,351.88` | `$49,724.46` | `-0.9%` | 0.970 |
| `stripe_payment` (`τ=14`) | `-$2,749.79` | `-$38,039.46` | `-$12,156.87` | `+92.8%` | 1.098 |
| `uci_online_retail` | `$22,645.08` | `$19,122.10` | `$22,221.76` | `+18.4%` | 6.729 |
| `uci_online_shoppers` | `$7,663.98` | `$6,151.90` | `$7,566.83` | `+24.6%` | 3.094 |
| `uci_credit_default` | `$19,059.63` | `$15,000.75` | `$18,942.17` | `+27.1%` | 4.038 |
| `smb_low_volume` | `-$2,023.03` | `-$14,773.88` | `-$5,729.93` | `+86.3%` | 0.587 |
| `ad_routing` | `CTR 448.33` | `CTR 301.33` | `CTR 402.33` | `+48.8%` | 0.677 |
| `zozo_all_onehot` (30k slice, `K=80`) | `switch_dr 0.1357` | `0.0045` (logging) | `0.0515` (`LGBM`) | — | 35.763 |

### Known Trade-offs & Limitations

- `TheseusEngine` trails static LightGBM and `DLinUCB` on `shopify_offer` (`-0.9%` vs rules).
- Per-arm scoring scales as `O(K)` (`~35.8 ms` hot batch at `K=80` on the ZOZOTOWN 30k slice; full dataset not yet run).
- `RollingQ` outperforms `THESEUS-Q` on the periodic `SeasonalInventoryPricingMDP` benchmark (`4.5231` vs `4.0491`).
- `ARF` outperforms `TheseusLoop` on `elec2` supervised (`0.4346` vs `0.4630` logloss).
- Real-world chronological streams (`elec2`, `insects_*`, `bike_sharing`, `uci_*`) are deterministic single-trace runs.

## Documentation

Modular [Quarkdown](https://quarkdown.com/) sources live in:

- `docs/blog/` — engineering walkthrough and benchmark narrative
- `docs/report/` — formal A4 paged technical report

Build locally with:

```bash
quarkdown compile docs/blog/main.qd --strict --clean
quarkdown compile docs/report/main.qd --strict --clean
```

## Development & Verification

```bash
uv run ruff check src tests
uv run pyright src tests
uv run pytest -q
```

Multi-seed Hypothesis check:

```bash
HYPOTHESIS_SEED=42 uv run pytest -q
```

## License

[MIT](LICENSE)
