# Theseus Unified Architecture & Verification Specification (`SPEC.md`)

> **Status:** Stage 0B Architectural Contract (Pre-Lock Draft).  
> **Scope:** Unified, domain-agnostic non-stationary adaptive learning library (`src/theseus/`) unifying `prod`, `research` v5, Phase 1A supervised loops, Phase 1B contextual bandit loops, and multi-step MDP RL (`TheseusMDPQAgent`), plus fair evaluation & commerce benchmarking (`theseus.eval`).

---

## 1. Clean Modular Package Architecture (`src/theseus/`)

All modules follow a strict **acyclic dependency DAG** (no upward or cross-layer cycles; focused 150–450 line modules):

```text
src/theseus/
├── __init__.pyi / .py              # Curated top-level public exports
├── core/                           # Layer 0: Domain-agnostic primitives (depends only on stdlib/numpy/scipy)
│   ├── __init__.pyi / .py
│   ├── types.pyi / .py             # Type aliases, validation helpers, OnlineFeatureScaler, TaskSpec, ActionMask, packets
│   ├── math.pyi / .py              # Softmax/logit/proper losses, Murphy Brier, MAP GLM, RFF, ContextualArmModel
│   ├── drift.pyi / .py             # O(R_max) Student-t BOCPDMonitor, CovariateShiftDetector, 2-fold Transfer Conflict
│   ├── memory.pyi / .py            # NonDeadlockingDelayQueue, HistoricalStore, RegimeBank, BanditRegimeBank
│   └── ope.pyi / .py               # Kish ESS, IPS, SNIPS, DM, DR, Switch-DR counterfactual estimators
├── engine/                         # Layer 1: Unified Adaptive Production & Research Engine (replaces ProdEngine & V2Engine)
│   ├── __init__.pyi / .py
│   ├── config.pyi / .py            # CrossMerchantPrior, AdaptiveConfig (with v5 promoted defaults & presets), packets
│   ├── backbone.pyi / .py          # PluggableSlowBackbone (Ridge/RFF/LGBM), GBDTLeafProjector, AutoCVController
│   ├── residual.pyi / .py          # OnlineResidualModel, IMMMultiTimescaleBank, DormantImmuneMemory, LagCalibrationGate, PendingGramTracker
│   ├── explain.pyi / .py           # BusinessGuardrailFilter, DecisionExplanation, IncrementalityProof, MerchantROISummary, paired_bootstrap_total_ci
│   └── adaptive.pyi / .py          # TheseusEngine unified facade + to_state_dict()/from_state_dict()
├── loops/                          # Layer 2: Multi-specialist Phase 1A, Phase 1B, and Multi-Step RL loops
│   ├── __init__.pyi / .py
│   ├── supervised.pyi / .py        # InvariantAnchorAgent, RegimePoolAgent, FastResidualScoutAgent, MetaArbiter, DecomposedCritic, TheseusLoop
│   ├── bandit.pyi / .py            # BanditCandidate, BanditDecisionPacket, log_barrier_omd_update, CorralArbiter, ActiveProbeAgent, TheseusBanditLoop
│   └── mdp.pyi / .py               # TheseusMDPQAgent (Double-Q + Polyak target + BOCPD sync), MDPBenchmarkResult
└── eval/                           # Layer 3: Benchmarks, Baselines & Fair Evaluation Runner
    ├── __init__.pyi / .py
    ├── benchmarks.pyi / .py        # Supervised streams, Bandit streams, SeasonalInventoryPricingMDP, Commerce P1-P8, ZOZOTOWN OPE
    ├── baselines.pyi / .py         # Supervised, Bandit, 2020-2025 SOTA, Commerce, and MDP RL baselines
    └── runner.pyi / .py            # Metrics, permutation tests, causal dev tuning, suites (D1/D2/SOTA/Prod/MDP/ZOZO/Timing), CLI
```

### Acyclic Dependency Rules
1. `core`: `types` -> `math` -> `drift` -> `memory`; `types` -> `ope`. Never imports `engine`, `loops`, or `eval`.
2. `engine`: `config` (depends on `core.types`), `explain` (depends on `core.types`, `core.ope`), `backbone` (depends on `core.types`, `core.math`, `engine.config`), `residual` (depends on `core.types`, `engine.config`), `adaptive` (depends on `core.*` and `engine.*`). Never imports `loops` or `eval`.
3. `loops`: `supervised` & `bandit` depend only on `core.*`; `mdp` depends only on `core.types` and `engine.{config,adaptive}` (never on `eval`!).
4. `eval`: `benchmarks` depends on `core.types`, `engine.{config,explain}`; `baselines` depends on `core.types`, `engine.config`, `eval.benchmarks`; `runner` orchestrates `core`, `engine`, `loops`, and `eval.{benchmarks,baselines}`.

---

## 2. Global Validation & Numerical Edge-Case Laws

Every public function, method, and dataclass boundary MUST enforce these laws:

1. **Strict Finite Input Validation (`NaN` / `±Inf` Rejection):**
   - `ensure_finite_scalar`, `ensure_positive_scalar`, `ensure_finite_array`, `validate_2d_float`, `validate_1d_float`, `validate_weights`, `validate_actions` MUST raise `ValueError` on any `NaN`, `+Inf`, or `-Inf`.
   - `validate_2d_float(X, allow_1d=True)` promotes 1D `(d,)` to `(1, d)` when `allow_1d=True`; rejects `ndim != 2` otherwise, rejects `cols < 1`, and rejects `cols != expected_cols`.
   - `validate_actions` accepts integer dtypes or finite exact-integer floats, and raises `ValueError` if any action lies outside `[0, num_arms)`.
   - `validate_weights` raises `ValueError` if any weight `< 0.0`.
   - `propensities` in OPE and stores MUST satisfy `0.0 < p <= 1.0 + 1e-9` (raises `ValueError` otherwise).
2. **Empty Batch (`N = 0`) & Singleton (`N = 1`) Safety:**
   - `N = 0` inputs with valid column count MUST NOT raise or mutate running state; outputs MUST have exact 2D `(0, K)` / 1D `(0,)` shapes.
   - `select_candidate_actions(X_shared=None, Z_candidates=np.empty((0, K, d_c)))` MUST still compute `d_shared = config.candidate_shared_dim` and initialize the scaler to `d_shared + d_c + d_rel` (where `d_rel = 0` if `candidate_relative_mode == "none"` else `d_c`).
   - `safe_se(values)` MUST return `0.0` when `len(values) <= 1` (never `NaN` or division by `0` with `ddof=1`).
   - `paired_bootstrap_total_ci` on `T = 0` returns `(0.0, 0.0)`, on `T = 1` returns `(v, v)`, and supports 2D `(n_seeds, T)` hierarchical seed+block bootstrap.
3. **Zero-Variance / Constant-Feature Standardization Fallback:**
   - Both `OnlineFeatureScaler` and `compute_feature_stats` MUST compute:
     - `raw_scale = sqrt(max(var, 0.0))`
     - `min_scale = max(1e-2, 1e-2 * abs(mean))`
     - `scale = where(raw_scale < 1e-6, 1.0, maximum(raw_scale, min_scale))`
   - Standardized features are clipped to `[-std_clip, std_clip]` (default `8.0` in `core`/`LinearGLMModel`/`ContextualArmModel` and `6.0` in `OnlineFeatureScaler` when configured, configurable via `std_clip`).
4. **Non-Negative Epistemic Variance & Valid Probability Simplex:**
   - `SpecialistOutput` enforces `epistemic_var >= 0.0` (`ValueError` otherwise) and matching 2D shape with `scores`.
   - `ActionMask` enforces 2D boolean `(N, K_out)` with `K_out >= 1` and at least one `True` per row when `N > 0` (`ValueError` otherwise).
   - `apply_action_mask(scores, probs, mask)` replaces invalid `scores` with `-1e9`, zeroes invalid `probs`, and renormalizes valid entries row-wise (falling back to uniform over valid arms if row sum `<= 1e-15`).
5. **Affine Frame-Consistent Prior Transformation (`LinearGLMModel.transform_to_frame`):**
   - Given `ratio = maximum(target_scale, 1e-6) / maximum(self.feature_scale, 1e-6)`:
     - `w_t = ratio[:, None] * self.weights`
     - `b_t = self.bias + ((target_mean - self.feature_mean) / s_self) @ self.weights`
     - `h_t = self.diag_hessian_w / (ratio[:, None] ** 2)` (exact quadratic Hessian scaling!).

---

## 3. Core Layer (`theseus.core`)

### 3.1 `core/math.py`
- `softmax` & `log_softmax`: shift by row max for overflow immunity; `N=0` returns `(0, C)` empty array.
- `probs_to_logits`: `log_p = log(clip(probs, eps, 1.0))`, centered to zero row mean.
- `per_sample_loss`: cross-entropy for `binary`/`multiclass`, MSE for `regression`.
- `murphy_brier_decomposition`: returns `(brier, reliability, resolution, uncertainty)` matching `brier_score(probs, y)` (and `(0.0, 0.0, 0.0, 0.0)` for `N == 0`), satisfying `abs(brier - (reliability - resolution + uncertainty)) <= 1e-12` on bin-quantized probabilities and `<= C * (1 / (2 * n_bins) + 1 / (4 * n_bins**2)) + 1e-10` on continuous probabilities.
- `LinearGLMModel` & `fit_glm_map`: exact closed-form Ridge (regression) and L-BFGS-B strictly convex MAP logistic/softmax solver (classification) with MacKay Bayesian logit tempering `raw / sqrt(1 + (pi / 8) * ep_var)` when `temper=True` and `task_spec.is_classification`.
- `ContextualArmModel` & `fit_contextual_arm_model`: exact closed-form disjoint per-arm Ridge solver with intercept penalty floor `max(l2 * 0.1, 1e-4)` and feature penalty floor `max(l2, 1e-4)`.
- `RandomFourierProjection`: `[X, sqrt(2/D) * cos(X_std @ W + b)]`.

### 3.2 `core/drift.py`
- `BOCPDMonitor`: Truncated `O(R_max)` Adams & MacKay (2007) Student-t Normal-Inverse-Gamma BOCPD with bounded non-collapsing standardizer (`estimated_std >= 0.05`) and `clip(z, -8.0, 8.0)`.
- `CovariateShiftDetector`: Non-negative RMS KL proxy over online EMA reference mean/variance (`var >= 1e-4`).
- `BidirectionalTransferConflict` & `bandit_bidirectional_transfer_conflict`: 2-fold OOS cross-fitted degradation (`old_loss_by_new - old_loss_by_old`) AND improvement (`new_loss_by_old - new_loss_by_new`), triggering iff BOTH exceed `tau` with paired `z > z_threshold`. Returns non-trigger `(False, 0, 0, 0, inf)` when either slice has `< 4` rows.

### 3.3 `core/memory.py`
- `NonDeadlockingDelayQueue[T]`: Min-heap keyed by `(t_decision, seq)` ascending; `pop_ready(max_t)` drains all items with `t_decision <= max_t` in strict ascending `t_decision` order (FIFO tie-breaking), tracking `out_of_order_arrivals` and never deadlocking on skipped/dropped `t_decision` IDs.
- `HistoricalStore` / `BanditHistoricalStore`: Ring-capped contiguous history partitioned into immutable coarse eras (`min_era_size`) enforcing the Anti-Recency Firewall (`include_unfinalized_tail=False` by default).
- `RegimeBank` / `BanditRegimeBank`: Dynamic specialist pool with 0%-traffic shadow incubation (`step_incubation`), bounded-lag EMA + pointer hysteresis (`_select_with_hysteresis`), capacity eviction, dormancy culling (never dropping below 1 mature specialist), and Empirical-Bayes frame-consistent `compute_invariant_map_prior`.

### 3.4 `core/ope.py`
- `effective_sample_size`: Kish ESS `(sum w)^2 / sum(w^2)` (`0.0` if `sum(w^2) <= 1e-15`).
- `ips_estimate`, `snips_estimate`, `dm_estimate`, `dr_estimate`, `switch_dr_estimate(tau_switch=10.0)`: Exact unbiased/doubly-robust estimators returning `OPEResult(value, se, ess, switch_fraction)`.

---

## 4. Unified Adaptive Engine (`theseus.engine`)

Unifies `TheseusProdEngine` and `TheseusV2Engine` into a single, modular `TheseusEngine` parameterized by `AdaptiveConfig`.

### 4.1 Promoted Proven v5 Defaults in `AdaptiveConfig`
All proven Stage D1/D2/E winners are promoted to defaults in `AdaptiveConfig`:
- `backbone_type: BackboneType = "auto"`
- `link_type: LinkType = "logit"` (1-step IRLS logit link for supervised classification)
- `bandit_sparse_binary_logit: bool = True` (IRLS logit residual for zero-inflated `{0,1}` rewards with `p_pos < 0.10`)
- `use_fast_auto: bool = True` (single-active-expert Hot Path + chosen-arm shadow evaluation)
- `use_pending_hallucination: bool = True` (`PendingGramTracker` in-flight leverage inflation)
- `use_dof_halflife: bool = True` with `dof_ref: float = 64.0`
- `use_oos_lev_ucb: bool = True` (`oos_beta=1.5`, `oos_tau=2.0`, `oos_ratio_min=3.0`, `oos_idle_min_rows=400.0`)
- `candidate_relative_mode: CandidateRelativeMode = "mean"` (strictly $S_K$-permutation-equivariant within-slate centering)
- `guard_sparse_binary_wolf: bool = True` (`sparse_binary_hl_cap=8.0`)
- `auto_binary_cv_deviance: bool = True` (decoupled from `guard_sparse_binary_wolf`; resets CV EMAs cleanly when transitioning MSE <-> deviance)
- `auto_allow_leaf_embeddings: bool = True` (`leaf_embed_dim=8`)
- `use_firewall: bool = True`, `firewall_lag_batches: int = 2`
- `use_online_residual: bool = True`, `residual_l2: float = 1.0`, `residual_halflife_rows: float = 80.0`, `shift_halflife_rows: float = 20.0`
- `use_wolf: bool = True`, `wolf_c: float = 3.5`, `clamp_sigma_mult: float = 4.0`
- `use_lag_gate: bool = True`, `gate_halflife_rows: float = 120.0`, `gate_prior_weight: float = 10.0`, `gate_init: float = 0.7`
- `ucb_beta: float = 0.15`, `exploration_mode: ExplorationMode = "deterministic"` (propensity `== 1.0` default; opt-in `"eps_greedy"`, `"boltzmann"`, and `"igw"` with `igw_gamma_mult: float = 2.5`), `anneal_ucb: bool = False`, `backbone_gamma: float = 1.0`, `backbone_cp_forget: bool = False`, `tree_residual_only: bool = False`
- `bocpd_hazard: float = 1.0 / 60.0`, `bocpd_max_run_length: int = 250`
- `holdout_frac: float = 0.0` (`0.0 <= holdout_frac <= 0.5`), `holdout_salt: str = "theseus-prod-holdout"`
- Opt-in specialists: `use_imm_bank: bool = False`, `use_immune_memory: bool = False`, `immune_bf_threshold: float = 20.0`, `use_leaf_embeddings: bool = False`
- Promoted Path B presets:
  - `AdaptiveConfig.for_bounded_margin(...)`: `"igw"`, `igw_gamma_mult=4.0`, `anneal_ucb=True`
  - `AdaptiveConfig.for_research(...)`: `"igw"`, `igw_gamma_mult=2.5`, `anneal_ucb=True`, `backbone_gamma=0.996`, `backbone_cp_forget=True`
  - `AdaptiveConfig.for_sparse_ctr(...)`: `"deterministic"`, `anneal_ucb=True`, `tree_residual_only=True`, with sparse-logit IRLS conditioned on empirical positive rate `>= 0.01` (`_use_sparse_logit()`).

### 4.2 Bug Fixes & Strict Engine Contracts
1. **`PendingGramTracker` Eviction & Duplicate-Key Fix (`engine/residual.py`):**
   - Uses `collections.OrderedDict[int, tuple[FloatArray, FloatArray, FloatArray | None]]` instead of parallel `dict + deque`.
   - `push(pend_id, g_b, g_r, g_r_nl)`:
     - If `pend_id` already exists in `_pending`, MUST subtract its previous `(old_b, old_r, old_nl)` from `_pend_base_gram`, `_pend_res_gram`, `_pend_res_nl_gram` BEFORE adding the new matrices (preventing silent gram inflation).
     - Moves/appends `pend_id` to the back; if `len > max_queue`, calls `popitem(last=False)` and subtracts the evicted entry's matrices from all running totals cleanly (zero silent gram drift!).
   - `pop(pend_id)`: removes `pend_id` in O(1), subtracts its grams, zeroes buffers if empty, and runs exact `_recompute_sums()` every 256 pops to prevent floating-point drift.
   - `initialize`: validates `p_base >= 1`, `p_res >= 1`, `internal_arms >= 1`.
2. **`CrossMerchantPrior` Dual-Shape Support (`engine/config.py` + `engine/residual.py`):**
   - `prior_precision` supports BOTH 3D `(num_arms, p, p)` symmetric PSD precision matrices AND 2D `(num_arms, p)` (or `(num_arms, p-1)`) diagonal precision vectors.
   - `_validate_prior` verifies finite values, `num_arms`, `feature_dim >= 1`, `residual_sigma2 > 0`, and positive diagonals / PSD symmetry.
   - `warm_start_prior` / `init_from_prior` preserves exact PSD floor (`eigvalsh >= min(l2, max(0.25*l2, 1e-4))`) and syncs `sigma2_ema` across all active residual models (`_residual`, `_residual_lgbm`, `_residual_nl`).
3. **1.5% LGBM CV Promotion & Constant-Arm Guard (`engine/backbone.py`):**
   - Per-arm 2-fold OOS CV promotes LightGBM iff `lgbm_cv < 0.985 * ridge_cv` (MSE for continuous/dense, weighted logloss for sparse binary).
   - Arms with `< backbone_min_arm_rows` or `var(y_a) <= 1e-12` MUST NOT promote LightGBM (any existing booster on that arm is demoted to `None`).
   - `GBDTLeafProjector.fit_from_boosters` returns `True` when transitioning from `fitted -> all None` (booster demotion) so callers increment `_leaf_gen` and reset NL pending grams.
4. **Exact Same-Generation Re-Anchoring Isolation (`engine/adaptive.py`):**
   - When a subset of arms `changed_arms` updates its slow backbone (`g_b -> g_b + 1`), ONLY `changed_arms` reset and replay buffered unconfirmed rows against the new backbone; unchanged arms' sufficient statistics (`_lam[a]`, `_b[a]`, `_delta[a]`) and `_sigma2_ema` remain **100% bit-identical**.
5. **Exact Additive `DecisionExplanation` (`engine/explain.py` & `engine/adaptive.py`):**
   - `base_score + recent_shift_delta == predicted_value` (within `1e-10`).
   - When `use_online_residual=True`, `all_shift_drivers` sums to `recent_shift_delta` (within `1e-10`) via proportional `clip_ratio = recent_shift_delta / unclamped` scaling (or exact residual adjustment on the first driver), and includes `"tree_interaction_shift"` when `lgbm+leaf` is active.
   - `guardrail_applied` is `True` iff the unconstrained UCB argmax was blocked by the effective mask (`constraint_filter` reason if `constraint_filter` blocked it, `"valid_mask_override"` if `valid_mask` blocked it).
6. **Hard `ActionMask` Enforcement & Permutation Equivariance:**
   - Both `select_actions` and `select_candidate_actions` always intersect `constraint_filter.get_mask(...)` with `valid_mask` (raises `ValueError` if any row is all-False).
   - `select_candidate_actions` is strictly $S_K$-permutation equivariant: permuting `Z_candidates` and `valid_mask` by `perm` permutes `pred_base`, `pred_fast_raw`, `pred_shift_delta`, `pred_full`, `pred_std` by `perm` (within `1e-10`), and uses sorted canonical order when updating `OnlineFeatureScaler`.
7. **Durable Persistence (`to_state_dict` / `from_state_dict` on `TheseusEngine`):**
   - `engine.to_state_dict() -> dict[str, Any]` returns a JSON-serializable dictionary (`schema_version = 1`) capturing `config` (serialized fields + optional `prior`), `_scaler`, `_backbone` (Ridge matrices + `booster.model_to_string()` + `_res_boosters` residual trees), `_leaf_proj`, `_cv`, `_residual` / `_residual_lgbm` / `_residual_nl`, `_gate`, `_immune`, `bocpd`, `_pending`, `delay_queue` snapshots/rewards, `_holdout`, `_r_scale_ema`/`_r_scale_n`, `_explore_rng.bit_generator.state`, and all step/firewall/reward counters.
   - `TheseusEngine.from_state_dict(state, constraint_filter=None) -> TheseusEngine` reconstructs an instance whose subsequent `select_actions` / `select_candidate_actions` / `predict_supervised` / `observe_*` calls are numerically equivalent (`atol <= 1e-12`) to the un-serialized engine.

---

## 5. Multi-Specialist Loops (`theseus.loops`)

- **`loops/supervised.py` (`TheseusLoop`):** Phase 1A prequential loop with `InvariantAnchorAgent` (stateless, anti-recency firewalled over finalized coarse eras, optional GroupDRO/V-REx), `RegimePoolAgent` & mature bank pool (`use_mature_bank_pool`), `FastResidualScoutAgent` (BOCPD-windowed joint variance-tempered deltas, `tempered_delta=True`), global & RFF anchors (`use_global_anchors`, `rff_dim=48`, `rff_gamma=0.30`), Learn++.NSE batch pool (`use_nse_pool`), firewalled `lgbm_nl` (`use_lgbm_specialist`), `MetaArbiter` (probability-space Fixed-Share mixture `use_prob_mixture=True`, conservative weight onboarding, `fixed_share_eta=9.0`, `fixed_share_alpha=0.005`, `kl_inertia=0.04`), `DecomposedCritic` (paired LOO attributions + Murphy Brier decomposition), and delayed-feedback `run_stream(..., label_delay_batches=...)`.
- **`loops/bandit.py` (`TheseusBanditLoop`):** Phase 1B interactive contextual bandit loop with `CorralArbiter` (exact `brentq` log-barrier OMD + Switch-DR/IPS + `on_regime_switch()` penalty reset), `ActiveProbeAgent`, `BanditRegimeBank`, and `NonDeadlockingDelayQueue`.
- **`loops/mdp.py` (`TheseusMDPQAgent`):** Multi-step non-stationary RL (`gamma > 0`) wrapping `TheseusEngine` with Double-Q target evaluation (`argmax Q_online`, evaluated on Polyak-smoothed `Q_target` clipped to `[-reward_clip, reward_clip]`) and hard target sync when `changepoint_prob >= bocpd_sync_thresh`.

---

## 6. Strict Baseline Fairness Protocol & Evaluation (`theseus.eval`)

To prevent apples-to-oranges benchmarking or baseline handicapping, EVERY benchmark evaluation in `theseus.eval` MUST obey:

1. **Zero-Leakage Causal Hyperparameter Tuning:**
   - **Real chronological streams (`elec2`, `insects`, `uci_*`, `zozo_*`):** Tune baseline grids strictly on the chronological prefix `batches[:n_dev]` (`<= 20%–35%` of stream). Reported metrics MUST evaluate strictly post-prefix on `batches[n_dev:]` (zero overlap between tuning and evaluation).
   - **Synthetic streams:** Tune baseline grids strictly on a held-out dev seed (`seed = 100`), never on evaluation seeds `0..seeds-1`.
2. **Identical Environment & Common Random Numbers (CRN):**
   - All methods on seed `s` face identical `X`, identical `valid_mask` / `ConstraintFilter`, identical feedback delay `label_delay_batches` / `delay_batches`, and CRN-paired `realized_rewards`.
3. **Matched Delay Alignment & Action Masks:**
   - Every baseline (classic, SOTA 2020–2025, shared-candidate, commerce, RL) receives and obeys the exact `ActionMask` (`0` violations permitted) and receives delayed feedback via a matching `label_delay_batches` FIFO/delay queue.
4. **Statistical Significance & Uncertainty:**
   - Paired comparisons use `exact_sign_permutation_p` (exact enumeration for `n <= 12` when `2^n <= n_perms`, Monte Carlo otherwise) and `paired_bootstrap_total_ci` (circular moving-block bootstrap for 1D time series, hierarchical seed+block bootstrap for 2D `(seeds, T)`).
5. **ZOZOTOWN Causal Schema & `n_eff` Rule:**
   - `onehot` encoding vocabulary is constructed strictly from the causal warmup prefix with an explicit `__OOV__` bucket per categorical column (`uf0`–`uf3`), and `logging_ctr` is computed over the exact `n_eff = (total // batch_size) * batch_size` retained rows.

---

## 7. Whitelisted Differential Oracles (`legacy_ref/`)

Stage 1B property/differential tests MAY cross-check pure mathematical kernels against these quarantined reference implementations (strictly excluding `PendingGramTracker` and `prod.py`'s 3D `CrossMerchantPrior` bug):

1. `legacy_ref/v1_clean_src/math.py`: `softmax`, `log_softmax`, `probs_to_logits`, `per_sample_loss`, `murphy_brier_decomposition`, `fit_glm_map`, `fit_contextual_arm_model`.
2. `legacy_ref/v1_clean_src/bandit.py`: `ips_estimate`, `snips_estimate`, `dm_estimate`, `dr_estimate`, `switch_dr_estimate`, `log_barrier_omd_update`.
3. `legacy_ref/v1_clean_src/drift.py`: `BOCPDMonitor`, `CovariateShiftDetector`, `BidirectionalTransferConflict`.
4. `legacy_ref/v1_clean_src/memory.py`: `NonDeadlockingDelayQueue`, `HistoricalStore`, `RegimeBank`, `BanditHistoricalStore`, `BanditRegimeBank`.
5. `legacy_ref/v1_clean_src/prod.py`: `paired_bootstrap_total_ci`, `_HoldoutStats` Welch t-test (`IncrementalityProof`), `DecisionExplanation` additive invariants.
6. `legacy_ref/research_src/research/`: `OnlineResidualModel`, `IMMMultiTimescaleBank`, `DormantImmuneMemory`, `LagCalibrationGate`, `GBDTLeafProjector`, `AutoCVController`.

---

## 8. Open Questions for Human Ratification (Before Spec Lock)

1. **Unified Default Hyperparameters (`prod` vs `research` v5 reconciliation):**
   - `AdaptiveConfig` promotes v5 research defaults (`residual_l2=1.0`, `residual_halflife_rows=80.0`, `shift_halflife_rows=20.0`, `ucb_beta=0.15`, `gate_halflife_rows=120.0`, `gate_prior_weight=10.0`, `gate_init=0.7`, `backbone_n_estimators=60`, `backbone_num_leaves=15`) while keeping `use_firewall=True` (`firewall_lag_batches=2`) and `bocpd_hazard=1/60` from `prod` (with `AdaptiveConfig.for_research(...)` setting `use_firewall=False`, `bocpd_hazard=1/50`, `link_type="logit"`, and `AdaptiveConfig.for_bounded_margin(...)` using `residual_l2=2.0`, `residual_halflife_rows=240.0`, `ucb_beta=0.12`). Confirm this split is desired vs making `use_firewall=False` global default.
2. **`PendingGramTracker` Capacity Behavior:**
   - When `len(_pending) >= max_queue` (default `64`), should `PendingGramTracker.push` evict the oldest key while subtracting its grams from `_pend_*_gram` (silent-drift-free FIFO eviction, matching bounded-memory production safety), or raise `RuntimeError`? Current spec chooses drift-free FIFO eviction with subtraction.
3. **`to_state_dict()` Serialization Format:**
   - Spec mandates JSON-safe primitives (`list`/`float`/`int`/`str`/`bool`/`None` + `booster.model_to_string()`) with `schema_version: int = 1` so snapshots store cleanly in PostgreSQL JSONB or Redis without `pickle`. Confirm JSON-safe dict is preferred over raw `ndarray` inside `state_dict`.
4. **`TheseusEngine` Supervised Input Contract:**
   - Should `predict_supervised(..., task_type="classification")` return calibrated probabilities in `probs` via `softmax` (when `link_type="identity"`) vs `_sigmoid(logit(base) + g_lag * delta)` normalized across classes (v5 `link_type="logit"`), and should `regression` return `probs == pred_full`? Spec preserves exact v5 `link_type="logit"` normalized simplex behavior.
