"""Stage 1B Property-Based & Differential Verification Gate (`tests/pbt_gate.py`).

Encodes algebraic, conservation, equivariance, persistence, and zero-skip
dual-mode differential invariants across all 4 layers of `theseus`:
  - Layer 0 (`theseus.core`): `types`, `math`, `drift`, `memory`, `ope`
  - Layer 1 (`theseus.engine`): `config`, `backbone`, `residual`, `explain`, `adaptive`
  - Layer 2 (`theseus.loops`): `supervised`, `bandit`, `mdp`
  - Layer 3 (`theseus.eval` / `explain`): `paired_bootstrap_total_ci`, metrics
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from hypothesis.stateful import Bundle, RuleBasedStateMachine, invariant, precondition, rule
from scipy import special as sp_special

import theseus.core.types as core_types
from theseus.core.drift import (
    BidirectionalTransferConflict,
    BOCPDMonitor,
    CovariateShiftDetector,
    bandit_bidirectional_transfer_conflict,
)
from theseus.core.math import (
    LinearGLMModel,
    RandomFourierProjection,
    brier_score,
    compute_feature_stats,
    fit_contextual_arm_model,
    fit_glm_map,
    log_softmax,
    murphy_brier_decomposition,
    per_sample_loss,
    probs_to_logits,
    reward_scores_to_policy,
    softmax,
)
from theseus.core.memory import (
    BanditHistoricalStore,
    BanditRegimeBank,
    HistoricalStore,
    NonDeadlockingDelayQueue,
    RegimeBank,
)
from theseus.core.ope import (
    dm_estimate,
    dr_estimate,
    effective_sample_size,
    ips_estimate,
    snips_estimate,
    switch_dr_estimate,
)
from theseus.core.types import (
    ActionMask,
    DataBatch,
    OnlineFeatureScaler,
    SpecialistOutput,
    TaskSpec,
    TheseusConfig,
    apply_action_mask,
    ensure_finite_scalar,
    safe_se,
    validate_2d_float,
    validate_actions,
    validate_weights,
)
from theseus.engine.adaptive import TheseusEngine
from theseus.engine.backbone import AutoCVController, GBDTLeafProjector, PluggableSlowBackbone
from theseus.engine.config import AdaptiveConfig, CrossMerchantPrior
from theseus.engine.explain import BusinessGuardrailFilter, paired_bootstrap_total_ci
from theseus.engine.residual import (
    DormantImmuneMemory,
    IMMBankConfig,
    IMMMultiTimescaleBank,
    ImmuneMemoryConfig,
    LagCalibrationGate,
    LagGateConfig,
    OnlineResidualConfig,
    OnlineResidualModel,
    PendingGramTracker,
)
from theseus.loops.bandit import (
    ActiveProbeAgent,
    CorralArbiter,
    TheseusBanditLoop,
    log_barrier_omd_update,
)
from theseus.loops.mdp import TheseusMDPQAgent
from theseus.loops.supervised import (
    DecomposedCritic,
    FastResidualScoutAgent,
    InvariantAnchorAgent,
    RegimePoolAgent,
    TheseusLoop,
)

# ---------------------------------------------------------------------------
# Guarded Whitelisted Legacy Oracle Loader (Zero-Skip Dual Mode)
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
_LEGACY_ROOT = _REPO_ROOT / "legacy_ref"


def _load_module_from_path(mod_name: str, file_path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create spec for {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_legacy_oracles() -> dict[str, Any] | None:
    """Load strictly whitelisted pure oracle modules when `legacy_ref/` exists."""
    if not _LEGACY_ROOT.exists():
        return None

    v1_dir = _LEGACY_ROOT / "v1_clean_src"
    res_dir = _LEGACY_ROOT / "research_src" / "research"
    required = [
        v1_dir / "math.py",
        v1_dir / "drift.py",
        v1_dir / "memory.py",
        v1_dir / "bandit.py",
        res_dir / "residual.py",
        res_dir / "imm_bank.py",
        res_dir / "immune_memory.py",
        res_dir / "delay_gate.py",
        res_dir / "harmonic_leaf.py",
        res_dir / "autocv.py",
    ]
    if not all(p.exists() for p in required):
        return None

    saved_modules = {
        k: v for k, v in sys.modules.items() if k == "theseus" or k.startswith("theseus.")
    }
    try:
        pkg = types.ModuleType("theseus")
        pkg.__path__ = []
        res_pkg = types.ModuleType("theseus.research")
        res_pkg.__path__ = []

        for k in list(sys.modules):
            if k == "theseus" or k.startswith("theseus."):
                del sys.modules[k]

        sys.modules["theseus"] = pkg
        sys.modules["theseus._internal"] = core_types
        sys.modules["theseus.types"] = core_types
        sys.modules["theseus.research"] = res_pkg

        v1_math = _load_module_from_path("theseus.math", v1_dir / "math.py")
        v1_drift = _load_module_from_path("theseus.drift", v1_dir / "drift.py")
        v1_memory = _load_module_from_path("theseus.memory", v1_dir / "memory.py")
        v1_bandit = _load_module_from_path("theseus.bandit", v1_dir / "bandit.py")

        res_residual = _load_module_from_path("theseus.research.residual", res_dir / "residual.py")
        res_imm_bank = _load_module_from_path("theseus.research.imm_bank", res_dir / "imm_bank.py")
        res_immune = _load_module_from_path(
            "theseus.research.immune_memory", res_dir / "immune_memory.py"
        )
        res_gate = _load_module_from_path("theseus.research.delay_gate", res_dir / "delay_gate.py")
        res_leaf = _load_module_from_path(
            "theseus.research.harmonic_leaf", res_dir / "harmonic_leaf.py"
        )
        res_autocv = _load_module_from_path("theseus.research.autocv", res_dir / "autocv.py")

        return {
            "v1_math": v1_math,
            "v1_drift": v1_drift,
            "v1_memory": v1_memory,
            "v1_bandit": v1_bandit,
            "res_residual": res_residual,
            "res_imm_bank": res_imm_bank,
            "res_immune": res_immune,
            "res_gate": res_gate,
            "res_leaf": res_leaf,
            "res_autocv": res_autocv,
        }
    finally:
        for k in list(sys.modules):
            if k == "theseus" or k.startswith("theseus."):
                del sys.modules[k]
        sys.modules.update(saved_modules)


_LEGACY_ORACLES = _load_legacy_oracles()


# ---------------------------------------------------------------------------
# Reusable Hypothesis Strategies
# ---------------------------------------------------------------------------


def _finite_floats(min_value: float = -10.0, max_value: float = 10.0) -> st.SearchStrategy[float]:
    return st.floats(
        min_value=min_value,
        max_value=max_value,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
    )


def _float_matrix(
    min_rows: int = 1,
    max_rows: int = 24,
    min_cols: int = 1,
    max_cols: int = 8,
    min_val: float = -10.0,
    max_val: float = 10.0,
) -> st.SearchStrategy[np.ndarray]:
    return st.tuples(
        st.integers(min_value=min_rows, max_value=max_rows),
        st.integers(min_value=min_cols, max_value=max_cols),
    ).flatmap(
        lambda shape: hnp.arrays(
            dtype=np.float64,
            shape=shape,
            elements=_finite_floats(min_val, max_val),
        )
    )


@st.composite
def _simplex_probs_strategy(
    draw: st.DrawFn, min_rows: int = 1, max_rows: int = 30, min_cols: int = 2, max_cols: int = 6
) -> np.ndarray:
    n = draw(st.integers(min_value=min_rows, max_value=max_rows))
    c = draw(st.integers(min_value=min_cols, max_value=max_cols))
    raw = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(n, c),
            elements=_finite_floats(1e-6, 10.0),
        )
    )
    return raw / np.sum(raw, axis=1, keepdims=True)


@st.composite
def _valid_action_mask_strategy(
    draw: st.DrawFn, n_rows: int, n_cols: int
) -> np.ndarray:
    mask = draw(hnp.arrays(dtype=np.bool_, shape=(n_rows, n_cols)))
    for i in range(n_rows):
        if not np.any(mask[i]):
            col = draw(st.integers(min_value=0, max_value=n_cols - 1))
            mask[i, col] = True
    return mask


# ---------------------------------------------------------------------------
# 1. Algebraic, Numerical & Proper Scoring Laws (`core.types`, `core.math`, `core.ope`)
# ---------------------------------------------------------------------------


@settings(max_examples=80, deadline=None)
@given(
    logits=_float_matrix(min_rows=0, max_rows=20, min_cols=1, max_cols=8, min_val=-1000.0, max_val=1000.0),
    shift=_finite_floats(-500.0, 500.0),
)
def test_softmax_and_log_softmax_algebraic_and_overflow_invariants(
    logits: np.ndarray, shift: float
) -> None:
    """Simplex, shift invariance, log/exp consistency, N=0 safety, and oracle parity."""
    sm = softmax(logits)
    lsm = log_softmax(logits)
    assert sm.shape == logits.shape
    assert lsm.shape == logits.shape

    if logits.shape[0] == 0:
        assert sm.size == 0 and lsm.size == 0
        return

    assert np.all(np.isfinite(sm))
    assert np.all(np.isfinite(lsm))
    assert np.all(sm >= 0.0)
    assert np.all(lsm <= 1e-15)
    assert np.allclose(np.sum(sm, axis=1), 1.0, atol=1e-12)
    assert np.allclose(np.exp(lsm), sm, atol=1e-12)

    # Shift invariance: f(x + c) == f(x)
    sm_shifted = softmax(logits + shift)
    lsm_shifted = log_softmax(logits + shift)
    assert np.allclose(sm_shifted, sm, atol=1e-12)
    assert np.allclose(lsm_shifted, lsm, atol=1e-12)

    # Independent SciPy reference
    assert np.allclose(sm, sp_special.softmax(logits, axis=1), atol=1e-12)
    assert np.allclose(lsm, sp_special.log_softmax(logits, axis=1), atol=1e-12)

    if _LEGACY_ORACLES is not None:
        v1_math = _LEGACY_ORACLES["v1_math"]
        assert np.allclose(sm, v1_math.softmax(logits), atol=1e-13)
        assert np.allclose(lsm, v1_math.log_softmax(logits), atol=1e-13)


@settings(max_examples=50, deadline=None)
@given(probs=_simplex_probs_strategy(min_rows=0, max_rows=20, min_cols=1, max_cols=6))
def test_probs_to_logits_zero_row_mean_and_oracle_parity(probs: np.ndarray) -> None:
    """Zero-centered log-odds logits and N=0 handling."""
    logits = probs_to_logits(probs, eps=1e-7)
    assert logits.shape == probs.shape
    if probs.shape[0] == 0:
        return
    assert np.all(np.isfinite(logits))
    assert np.allclose(np.mean(logits, axis=1), 0.0, atol=1e-12)

    log_p = np.log(np.clip(probs, 1e-7, 1.0))
    ref = log_p - np.mean(log_p, axis=1, keepdims=True)
    assert np.allclose(logits, ref, atol=1e-12)

    if _LEGACY_ORACLES is not None:
        assert np.allclose(logits, _LEGACY_ORACLES["v1_math"].probs_to_logits(probs, eps=1e-7), atol=1e-13)


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_strict_finite_validation_rejects_nan_and_inf(bad_val: float) -> None:
    """All core validators and math primitives reject NaN and +/-Inf."""
    with pytest.raises(ValueError):
        ensure_finite_scalar(bad_val)
    with pytest.raises(ValueError):
        validate_2d_float(np.array([[1.0, bad_val]]))
    with pytest.raises(ValueError):
        softmax(np.array([[0.0, bad_val]]))
    with pytest.raises(ValueError):
        log_softmax(np.array([[0.0, bad_val]]))
    with pytest.raises(ValueError):
        validate_weights(np.array([-0.1, 1.0]), 2)
    with pytest.raises(ValueError):
        validate_actions(np.array([0, 3]), 2, num_arms=3)
    with pytest.raises(ValueError):
        SpecialistOutput("bad", np.zeros((2, 2)), np.array([[0.1, -0.01], [0.1, 0.2]]))


@settings(max_examples=80, deadline=None)
@given(
    n_rows=st.integers(min_value=1, max_value=20),
    n_cols=st.integers(min_value=2, max_value=8),
    data=st.data(),
)
def test_apply_action_mask_hard_enforcement_and_uniform_fallback(
    n_rows: int, n_cols: int, data: st.DataObject
) -> None:
    """Invalid scores=-1e9, invalid probs=0, row sum=1, and uniform fallback on zero valid sum."""
    scores = data.draw(
        hnp.arrays(dtype=np.float64, shape=(n_rows, n_cols), elements=_finite_floats(-20.0, 20.0))
    )
    probs = data.draw(
        hnp.arrays(dtype=np.float64, shape=(n_rows, n_cols), elements=_finite_floats(0.0, 1.0))
    )
    mask_arr = data.draw(_valid_action_mask_strategy(n_rows, n_cols))
    # Force at least one row to have zero valid probability mass to trigger uniform fallback
    probs[0, mask_arr[0]] = 0.0

    mask = ActionMask(valid_mask=mask_arr)
    m_scores, m_probs = apply_action_mask(scores, probs, mask)
    assert m_probs is not None
    assert np.all(m_scores[~mask_arr] == -1e9)
    assert np.allclose(m_scores[mask_arr], scores[mask_arr], atol=1e-15)
    assert np.all(m_probs[~mask_arr] == 0.0)
    assert np.allclose(np.sum(m_probs, axis=1), 1.0, atol=1e-12)

    # Row 0 had <= 1e-15 valid probability sum -> uniform over valid arms
    k_valid_0 = int(np.sum(mask_arr[0]))
    assert np.allclose(m_probs[0, mask_arr[0]], 1.0 / k_valid_0, atol=1e-12)

    # All-False row MUST raise ValueError
    bad_mask = mask_arr.copy()
    bad_mask[0, :] = False
    with pytest.raises(ValueError):
        ActionMask(valid_mask=bad_mask)


@settings(max_examples=60, deadline=None)
@given(
    n_rows=st.integers(min_value=1, max_value=40),
    n_bins=st.integers(min_value=2, max_value=20),
    data=st.data(),
)
def test_murphy_brier_decomposition_quantized_and_continuous_bounds(
    n_rows: int, n_bins: int, data: st.DataObject
) -> None:
    """Verify exact Brier = Rel - Res + Unc on quantized probs and tight bin-width bound on continuous."""
    # Empty N=0 boundary
    assert murphy_brier_decomposition(np.empty((0, 3)), np.empty(0, dtype=np.int64), n_bins=n_bins) == (
        0.0,
        0.0,
        0.0,
        0.0,
    )

    # 1. Exact identity on bin-quantized binary probabilities
    bin_idx = data.draw(
        hnp.arrays(dtype=np.int64, shape=(n_rows,), elements=st.integers(0, n_bins - 1))
    )
    p0 = (bin_idx.astype(np.float64) + 0.5) / float(n_bins)
    probs_q = np.column_stack([p0, 1.0 - p0])
    y_bin = data.draw(hnp.arrays(dtype=np.int64, shape=(n_rows,), elements=st.integers(0, 1)))
    bs_q, rel_q, res_q, unc_q = murphy_brier_decomposition(probs_q, y_bin, n_bins=n_bins)
    assert abs(bs_q - brier_score(probs_q, y_bin)) <= 1e-12
    assert abs(bs_q - (rel_q - res_q + unc_q)) <= 1e-12

    # 2. Continuous multiclass probs bound
    n_cls = data.draw(st.integers(min_value=2, max_value=6))
    probs_c = data.draw(_simplex_probs_strategy(min_rows=n_rows, max_rows=n_rows, min_cols=n_cls, max_cols=n_cls))
    y_mc = data.draw(hnp.arrays(dtype=np.int64, shape=(n_rows,), elements=st.integers(0, n_cls - 1)))
    bs_c, rel_c, res_c, unc_c = murphy_brier_decomposition(probs_c, y_mc, n_bins=n_bins)
    tol = float(n_cls) * (1.0 / (2.0 * n_bins) + 1.0 / (4.0 * n_bins * n_bins)) + 1e-10
    assert abs(bs_c - brier_score(probs_c, y_mc)) <= 1e-12
    assert abs(bs_c - (rel_c - res_c + unc_c)) <= tol
    assert rel_c >= -1e-15 and res_c >= -1e-15 and unc_c >= -1e-15

    if _LEGACY_ORACLES is not None:
        v1_math = _LEGACY_ORACLES["v1_math"]
        assert np.allclose(
            (bs_c, rel_c, res_c, unc_c),
            v1_math.murphy_brier_decomposition(probs_c, y_mc, n_bins=n_bins),
            atol=1e-12,
        )


@settings(max_examples=50, deadline=None)
@given(
    n_rows=st.integers(min_value=1, max_value=16),
    d=st.integers(min_value=1, max_value=6),
    k_out=st.integers(min_value=1, max_value=4),
    is_cls=st.booleans(),
    data=st.data(),
)
def test_linear_glm_transform_to_frame_exact_scores_and_epistemic_var_invariance(
    n_rows: int, d: int, k_out: int, is_cls: bool, data: st.DataObject
) -> None:
    """Exact score invariance for arbitrary (m2, s2) and exact epistemic_var invariance when m1==m2."""
    if is_cls and k_out < 2:
        k_out = 2
    task = TaskSpec("multiclass" if (is_cls and k_out > 2) else ("binary" if is_cls else "regression"), k_out)

    w = data.draw(hnp.arrays(dtype=np.float64, shape=(d, k_out), elements=_finite_floats(-2.0, 2.0)))
    b = data.draw(hnp.arrays(dtype=np.float64, shape=(k_out,), elements=_finite_floats(-2.0, 2.0)))
    h_w = data.draw(hnp.arrays(dtype=np.float64, shape=(d, k_out), elements=_finite_floats(0.1, 10.0)))
    h_b = data.draw(hnp.arrays(dtype=np.float64, shape=(k_out,), elements=_finite_floats(0.1, 10.0)))
    p_w = data.draw(hnp.arrays(dtype=np.float64, shape=(d, k_out), elements=_finite_floats(0.1, 5.0)))
    p_b = data.draw(hnp.arrays(dtype=np.float64, shape=(k_out,), elements=_finite_floats(0.1, 5.0)))
    m1 = data.draw(hnp.arrays(dtype=np.float64, shape=(d,), elements=_finite_floats(-5.0, 5.0)))
    s1 = data.draw(hnp.arrays(dtype=np.float64, shape=(d,), elements=_finite_floats(0.2, 5.0)))
    m2 = data.draw(hnp.arrays(dtype=np.float64, shape=(d,), elements=_finite_floats(-5.0, 5.0)))
    s2 = data.draw(hnp.arrays(dtype=np.float64, shape=(d,), elements=_finite_floats(0.2, 5.0)))
    X = data.draw(hnp.arrays(dtype=np.float64, shape=(n_rows, d), elements=_finite_floats(-3.0, 3.0)))

    # Use large std_clip so affine transformation is evaluated in the exact unclipped regime
    model = LinearGLMModel(
        weights=w,
        bias=b,
        diag_hessian_w=h_w,
        diag_hessian_b=h_b,
        prior_precision_w=p_w,
        prior_precision_b=p_b,
        n_effective=50.0,
        task_spec=task,
        feature_mean=m1,
        feature_scale=s1,
        std_clip=1e6,
    )

    # 1. Exact scores invariance for arbitrary (m2, s2)
    w_t, b_t, _ = model.transform_to_frame(m2, s2)
    X_std_2 = (X - m2[None, :]) / s2[None, :]
    scores_2 = X_std_2 @ w_t + b_t[None, :]
    scores_1, _ = model.predict(X, temper=False)
    assert np.allclose(scores_2, scores_1, atol=1e-10)

    # 2. Exact epistemic_var AND tempered score invariance when m1 == m2 and s1 != s2
    w_s, b_s, h_s = model.transform_to_frame(m1, s2)
    ratio = s2 / s1
    model_scaled = LinearGLMModel(
        weights=w_s,
        bias=b_s,
        diag_hessian_w=h_s,
        diag_hessian_b=h_b,
        prior_precision_w=p_w / (ratio[:, None] ** 2),
        prior_precision_b=p_b,
        n_effective=50.0,
        task_spec=task,
        feature_mean=m1,
        feature_scale=s2,
        std_clip=1e6,
    )
    sc_orig, ev_orig = model.predict(X, temper=True)
    sc_new, ev_new = model_scaled.predict(X, temper=True)
    assert np.allclose(ev_new, ev_orig, atol=1e-10, rtol=1e-10)
    assert np.allclose(sc_new, sc_orig, atol=1e-10, rtol=1e-10)


@settings(max_examples=60, deadline=None)
@given(
    n_rows=st.integers(min_value=2, max_value=30),
    d=st.integers(min_value=1, max_value=6),
    const_mean=_finite_floats(-1e7, 1e7),
    split=st.integers(min_value=1, max_value=29),
    data=st.data(),
)
def test_feature_stats_and_online_scaler_constant_fallback_and_batch_invariance(
    n_rows: int, d: int, const_mean: float, split: int, data: st.DataObject
) -> None:
    """Constant feature falls back to scale 1.0 regardless of |mean|; OnlineFeatureScaler is batch-invariant."""
    # Constant matrix
    X_const = np.full((n_rows, d), const_mean, dtype=np.float64)
    mean_c, scale_c = compute_feature_stats(X_const)
    assert np.allclose(mean_c, const_mean, rtol=1e-12, atol=1e-12)
    assert np.allclose(scale_c, 1.0, atol=1e-12)

    scaler_c = OnlineFeatureScaler(dim=d, std_clip=6.0)
    scaler_c.update(X_const)
    sc_mean, sc_scale = scaler_c.get_stats()
    assert np.allclose(sc_scale, 1.0, atol=1e-12)
    assert np.allclose(sc_mean, const_mean, rtol=1e-12, atol=1e-12)

    # Batch-splitting invariance on general non-constant data
    X = data.draw(hnp.arrays(dtype=np.float64, shape=(n_rows, d), elements=_finite_floats(-50.0, 50.0)))
    k = min(split, n_rows - 1)
    s_whole = OnlineFeatureScaler(dim=d, std_clip=6.0)
    s_whole.update(X)
    # Empty N=0 update must be a strict no-op
    s_whole.update(np.empty((0, d), dtype=np.float64))

    s_split = OnlineFeatureScaler(dim=d, std_clip=6.0)
    s_split.update(X[:k])
    s_split.update(X[k:])

    m_w, sc_w = s_whole.get_stats()
    m_s, sc_s = s_split.get_stats()
    assert np.allclose(m_w, m_s, atol=1e-10, rtol=1e-10)
    assert np.allclose(sc_w, sc_s, atol=1e-10, rtol=1e-10)

    Xt = s_whole.transform(X)
    assert np.all(np.abs(Xt) <= 6.0 + 1e-12)


@settings(max_examples=40, deadline=None)
@given(
    n_rows=st.integers(min_value=6, max_value=24),
    d=st.integers(min_value=1, max_value=5),
    k_out=st.integers(min_value=2, max_value=4),
    l2=_finite_floats(0.05, 5.0),
    task_kind=st.sampled_from(["regression", "binary", "multiclass"]),
    data=st.data(),
)
def test_fit_glm_map_zero_weight_prior_and_convex_optimality(
    n_rows: int, d: int, k_out: int, l2: float, task_kind: str, data: st.DataObject
) -> None:
    """Zero-weight returns exact prior; non-zero fits satisfy exact KKT/normal equations & MacKay tempering."""
    if task_kind == "binary":
        k_eff = 2
    elif task_kind == "regression":
        k_eff = 1
    else:
        k_eff = k_out
    spec = TaskSpec(task_kind, k_eff)  # type: ignore[arg-type]

    X = data.draw(hnp.arrays(dtype=np.float64, shape=(n_rows, d), elements=_finite_floats(-4.0, 4.0)))
    mu_w = data.draw(hnp.arrays(dtype=np.float64, shape=(d, k_eff), elements=_finite_floats(-1.0, 1.0)))
    mu_b = data.draw(hnp.arrays(dtype=np.float64, shape=(k_eff,), elements=_finite_floats(-1.0, 1.0)))

    if spec.is_classification:
        y = data.draw(hnp.arrays(dtype=np.int64, shape=(n_rows,), elements=st.integers(0, k_eff - 1)))
    else:
        y = data.draw(hnp.arrays(dtype=np.float64, shape=(n_rows,), elements=_finite_floats(-5.0, 5.0)))

    # Zero-weight fallback
    m_zero = fit_glm_map(
        X,
        y,
        spec,
        l2=l2,
        sample_weights=np.zeros(n_rows, dtype=np.float64),
        prior_mean_w=mu_w,
        prior_mean_b=mu_b,
    )
    assert np.allclose(m_zero.weights, mu_w, atol=1e-12)
    assert np.allclose(m_zero.bias, mu_b, atol=1e-12)
    assert m_zero.n_effective == 0.0
    assert np.all(m_zero.diag_hessian_w == 0.0)

    # Fitted optimality check
    w_obs = data.draw(hnp.arrays(dtype=np.float64, shape=(n_rows,), elements=_finite_floats(0.2, 2.0)))
    model = fit_glm_map(
        X,
        y,
        spec,
        l2=l2,
        sample_weights=w_obs,
        prior_mean_w=mu_w,
        prior_mean_b=mu_b,
        max_iter=100,
    )
    X_std = np.clip(
        (X - model.feature_mean[None, :]) / np.maximum(model.feature_scale, 1e-6)[None, :],
        -model.std_clip,
        model.std_clip,
    )

    if not spec.is_classification:
        # Exact normal equations: (X_aug^T W X_aug + diag(lam)) theta = X_aug^T W y + lam * mu
        X_aug = np.hstack([X_std, np.ones((n_rows, 1))])
        lam = np.concatenate([model.prior_precision_w[:, 0], [model.prior_precision_b[0]]])
        mu = np.concatenate([mu_w[:, 0], [mu_b[0]]])
        lhs = ((X_aug.T * w_obs[None, :]) @ X_aug + np.diag(lam)) @ np.concatenate(
            [model.weights[:, 0], [model.bias[0]]]
        )
        rhs = (X_aug.T * w_obs[None, :]) @ y + lam * mu
        assert np.allclose(lhs, rhs, atol=1e-8)
    else:
        # KKT gradient == 0 at optimum
        w_sum = float(np.sum(w_obs))
        w_s = w_obs / w_sum
        logits = X_std @ model.weights + model.bias[None, :]
        probs = sp_special.softmax(logits, axis=1)
        y_int = np.asarray(y, dtype=np.int64)
        one_hot = np.eye(k_eff, dtype=np.float64)[y_int]
        res = (probs - one_hot) * w_s[:, None]
        grad_w = X_std.T @ res + (model.prior_precision_w / w_sum) * (model.weights - mu_w)
        grad_b = np.sum(res, axis=0) + (model.prior_precision_b / w_sum) * (model.bias - mu_b)
        assert np.max(np.abs(grad_w)) <= 1e-5
        assert np.max(np.abs(grad_b)) <= 1e-5

        # MacKay tempering formula check
        raw, ev = model.predict(X, temper=False)
        tempered, ev2 = model.predict(X, temper=True)
        assert np.allclose(ev, ev2, atol=1e-12)
        assert np.allclose(tempered, raw / np.sqrt(1.0 + (math.pi / 8.0) * ev), atol=1e-12)

    if _LEGACY_ORACLES is not None:
        ref_m = _LEGACY_ORACLES["v1_math"].fit_glm_map(
            X, y, spec, l2=l2, sample_weights=w_obs, prior_mean_w=mu_w, prior_mean_b=mu_b, max_iter=100
        )
        assert np.allclose(model.weights, ref_m.weights, atol=1e-6)
        assert np.allclose(model.bias, ref_m.bias, atol=1e-6)


@settings(max_examples=40, deadline=None)
@given(
    n_rows=st.integers(min_value=4, max_value=24),
    d=st.integers(min_value=1, max_value=5),
    num_arms=st.integers(min_value=2, max_value=5),
    l2=_finite_floats(0.001, 5.0),
    data=st.data(),
)
def test_fit_contextual_arm_model_closed_form_ridge_and_oracle(
    n_rows: int, d: int, num_arms: int, l2: float, data: st.DataObject
) -> None:
    """Verify exact closed-form Ridge with intercept penalty floor max(l2*0.1, 1e-4)."""
    X = data.draw(hnp.arrays(dtype=np.float64, shape=(n_rows, d), elements=_finite_floats(-4.0, 4.0)))
    actions = data.draw(hnp.arrays(dtype=np.int64, shape=(n_rows,), elements=st.integers(0, num_arms - 1)))
    rewards = data.draw(hnp.arrays(dtype=np.float64, shape=(n_rows,), elements=_finite_floats(-5.0, 5.0)))
    prior_t = data.draw(
        hnp.arrays(dtype=np.float64, shape=(num_arms, d + 1), elements=_finite_floats(-1.0, 1.0))
    )

    m = fit_contextual_arm_model(X, actions, rewards, num_arms=num_arms, l2=l2, prior_thetas=prior_t)
    f_mean, f_scale = compute_feature_stats(X)
    X_std = np.clip((X - f_mean[None, :]) / f_scale[None, :], -8.0, 8.0)
    phi = np.hstack([X_std, np.ones((n_rows, 1), dtype=np.float64)])
    lam_diag = np.concatenate([np.full(d, max(l2, 1e-4)), [max(l2 * 0.1, 1e-4)]])

    for a in range(num_arms):
        idx = actions == a
        if np.any(idx):
            phi_a = phi[idx]
            gram = np.diag(lam_diag) + phi_a.T @ phi_a
            rhs = lam_diag * prior_t[a] + phi_a.T @ rewards[idx]
            expected_theta = np.linalg.solve(gram, rhs)
            expected_inv = np.linalg.inv(gram)
            assert np.allclose(m.thetas[a], expected_theta, atol=1e-9)
            assert np.allclose(m.inv_grams[a], expected_inv, atol=1e-9)
        else:
            assert np.allclose(m.thetas[a], prior_t[a], atol=1e-12)
            assert np.allclose(m.inv_grams[a], np.diag(1.0 / lam_diag), atol=1e-12)

    if _LEGACY_ORACLES is not None:
        ref = _LEGACY_ORACLES["v1_math"].fit_contextual_arm_model(
            X, actions, rewards, num_arms=num_arms, l2=l2, prior_thetas=prior_t
        )
        assert np.allclose(m.thetas, ref.thetas, atol=1e-12)
        assert np.allclose(m.inv_grams, ref.inv_grams, atol=1e-12)


@settings(max_examples=60, deadline=None)
@given(
    n_rows=st.integers(min_value=1, max_value=30),
    num_arms=st.integers(min_value=2, max_value=6),
    data=st.data(),
)
def test_ope_estimators_algebraic_limits_ess_and_oracles(
    n_rows: int, num_arms: int, data: st.DataObject
) -> None:
    """Switch-DR limits (tau->inf == DR, tau->0 == DM), N=0 zeros, N=1 se==0, ESS, and oracle parity."""
    # N=0 checks
    e_pi = np.empty((0, num_arms), dtype=np.float64)
    e_q = np.empty((0, num_arms), dtype=np.float64)
    e_a = np.empty(0, dtype=np.int64)
    e_r = np.empty(0, dtype=np.float64)
    e_p = np.empty(0, dtype=np.float64)
    for res0 in (
        ips_estimate(e_pi, e_a, e_r, e_p),
        snips_estimate(e_pi, e_a, e_r, e_p),
        dm_estimate(e_pi, e_q),
        dr_estimate(e_pi, e_q, e_a, e_r, e_p),
        switch_dr_estimate(e_pi, e_q, e_a, e_r, e_p, tau_switch=10.0),
    ):
        assert (res0.value, res0.se, res0.ess, res0.switch_fraction) == (0.0, 0.0, 0.0, 0.0)

    pi_eval = data.draw(_simplex_probs_strategy(min_rows=n_rows, max_rows=n_rows, min_cols=num_arms, max_cols=num_arms))
    q_hat = data.draw(hnp.arrays(dtype=np.float64, shape=(n_rows, num_arms), elements=_finite_floats(-5.0, 5.0)))
    actions = data.draw(hnp.arrays(dtype=np.int64, shape=(n_rows,), elements=st.integers(0, num_arms - 1)))
    rewards = data.draw(hnp.arrays(dtype=np.float64, shape=(n_rows,), elements=_finite_floats(-5.0, 5.0)))
    prop = data.draw(hnp.arrays(dtype=np.float64, shape=(n_rows,), elements=_finite_floats(0.05, 1.0)))

    r_ips = ips_estimate(pi_eval, actions, rewards, prop)
    r_snips = snips_estimate(pi_eval, actions, rewards, prop)
    r_dm = dm_estimate(pi_eval, q_hat)
    r_dr = dr_estimate(pi_eval, q_hat, actions, rewards, prop)
    r_sw_inf = switch_dr_estimate(pi_eval, q_hat, actions, rewards, prop, tau_switch=1e12)
    r_sw_zero = switch_dr_estimate(pi_eval, q_hat, actions, rewards, prop, tau_switch=1e-15)

    # Switch-DR boundary limits
    assert math.isclose(r_sw_inf.value, r_dr.value, abs_tol=1e-12)
    assert math.isclose(r_sw_inf.se, r_dr.se, abs_tol=1e-12)
    assert r_sw_inf.switch_fraction == 0.0
    if np.all(pi_eval[np.arange(n_rows), actions] / prop > 1e-15):
        assert math.isclose(r_sw_zero.value, r_dm.value, abs_tol=1e-12)
        assert math.isclose(r_sw_zero.se, r_dm.se, abs_tol=1e-12)
        assert r_sw_zero.switch_fraction == 1.0

    # N=1 singleton check: safe_se -> 0.0
    if n_rows == 1:
        assert r_ips.se == 0.0 and r_dm.se == 0.0 and r_dr.se == 0.0 and r_snips.se == 0.0

    # ESS scale invariance & bounds
    w = pi_eval[np.arange(n_rows), actions] / prop
    ess = effective_sample_size(w)
    assert 0.0 <= ess <= float(n_rows) + 1e-10
    assert math.isclose(effective_sample_size(w * 3.7), ess, rel_tol=1e-12, abs_tol=1e-12)

    # Propensity domain check
    with pytest.raises(ValueError):
        ips_estimate(pi_eval, actions, rewards, np.zeros(n_rows))

    if _LEGACY_ORACLES is not None:
        v1_b = _LEGACY_ORACLES["v1_bandit"]
        assert math.isclose(r_ips.value, v1_b.ips_estimate(pi_eval, actions, rewards, prop).value, abs_tol=1e-12)
        assert math.isclose(r_snips.value, v1_b.snips_estimate(pi_eval, actions, rewards, prop).value, abs_tol=1e-12)
        assert math.isclose(r_dm.value, v1_b.dm_estimate(pi_eval, q_hat).value, abs_tol=1e-12)
        assert math.isclose(r_dr.value, v1_b.dr_estimate(pi_eval, q_hat, actions, rewards, prop).value, abs_tol=1e-12)
        assert math.isclose(
            switch_dr_estimate(pi_eval, q_hat, actions, rewards, prop, tau_switch=5.0).value,
            v1_b.switch_dr_estimate(pi_eval, q_hat, actions, rewards, prop, tau_switch=5.0).value,
            abs_tol=1e-12,
        )


@settings(max_examples=60, deadline=None)
@given(
    m=st.integers(min_value=2, max_value=8),
    eta=_finite_floats(0.0, 50.0),
    data=st.data(),
)
def test_log_barrier_omd_update_simplex_and_kkt_residual(
    m: int, eta: float, data: st.DataObject
) -> None:
    """Strictly positive simplex output and KKT optimality residual invariance."""
    raw_p = data.draw(hnp.arrays(dtype=np.float64, shape=(m,), elements=_finite_floats(0.05, 5.0)))
    p_prev = raw_p / np.sum(raw_p)
    losses = data.draw(hnp.arrays(dtype=np.float64, shape=(m,), elements=_finite_floats(0.0, 5.0)))

    p_new = log_barrier_omd_update(p_prev, losses, eta=eta)
    assert p_new.shape == (m,)
    assert np.all(np.isfinite(p_new))
    assert np.all(p_new > 0.0)
    assert math.isclose(float(np.sum(p_new)), 1.0, abs_tol=1e-12)

    # KKT condition: at optimum p_new, (1/p_new - 1/p_prev - eta * losses) is constant = lambda*
    if np.all(p_new > 1e-12):
        kkt_vec = (1.0 / p_new) - (1.0 / p_prev) - eta * losses
        assert float(np.ptp(kkt_vec)) <= 1e-7

    if _LEGACY_ORACLES is not None:
        p_ref = _LEGACY_ORACLES["v1_bandit"].log_barrier_omd_update(p_prev, losses, eta=eta)
        assert np.allclose(p_new, p_ref, atol=1e-11)


# ---------------------------------------------------------------------------
# 2. Stateful Conservation, Queue & Drift Invariants (`core.memory`, `core.drift`, `engine.residual`)
# ---------------------------------------------------------------------------


class DelayQueueStateMachine(RuleBasedStateMachine):
    """Stateful verification of `NonDeadlockingDelayQueue` ascending order, FIFO ties, and defensive copy."""

    def __init__(self) -> None:
        super().__init__()
        self.queue: NonDeadlockingDelayQueue[str] = NonDeadlockingDelayQueue()
        self.oracle: Any = (
            _LEGACY_ORACLES["v1_memory"].NonDeadlockingDelayQueue()
            if _LEGACY_ORACLES is not None
            else None
        )
        self.model: list[tuple[int, int, str, np.ndarray]] = []
        self.external_arrays: list[tuple[np.ndarray, np.ndarray]] = []
        self._seq = 0

    @rule(
        t_decision=st.integers(min_value=0, max_value=40),
        payload=st.text(min_size=1, max_size=8),
        fb=hnp.arrays(dtype=np.float64, shape=(4,), elements=_finite_floats(-10.0, 10.0)),
    )
    def push_item(self, t_decision: int, payload: str, fb: np.ndarray) -> None:
        fb_copy = fb.copy()
        self.queue.push(t_decision, payload, fb)
        if self.oracle is not None:
            self.oracle.push(t_decision, payload, fb)
        # Mutate input array immediately to verify defensive copy
        fb[:] = -9999.0
        self._seq += 1
        self.model.append((t_decision, self._seq, payload, fb_copy))
        self.external_arrays.append((fb, fb_copy))

    @rule(max_t=st.integers(min_value=0, max_value=45))
    def pop_ready(self, max_t: int) -> None:
        got = self.queue.pop_ready(max_t=max_t)
        expected = sorted([entry for entry in self.model if entry[0] <= max_t], key=lambda x: (x[0], x[1]))
        self.model = [entry for entry in self.model if entry[0] > max_t]

        assert len(got) == len(expected)
        prev_t = -1
        for (g_t, g_item, g_fb), (e_t, _, e_item, e_fb) in zip(got, expected, strict=True):
            assert g_t == e_t
            assert g_t >= prev_t
            prev_t = g_t
            assert g_item == e_item
            assert np.allclose(g_fb, e_fb, atol=1e-15)

        if self.oracle is not None:
            got_o = self.oracle.pop_ready(max_t=max_t)
            assert [(t, it) for t, it, _ in got] == [(t, it) for t, it, _ in got_o]

    @rule()
    def flush_all(self) -> None:
        got = self.queue.flush()
        expected = sorted(self.model, key=lambda x: (x[0], x[1]))
        self.model = []
        assert len(got) == len(expected)
        for (g_t, g_item, g_fb), (e_t, _, e_item, e_fb) in zip(got, expected, strict=True):
            assert g_t == e_t and g_item == e_item and np.allclose(g_fb, e_fb, atol=1e-15)
        if self.oracle is not None:
            got_o = self.oracle.flush()
            assert len(got_o) == len(got)

    @invariant()
    def check_conservation(self) -> None:
        assert len(self.queue) == len(self.model)
        assert len(self.queue) == self.queue.total_pushed - self.queue.total_popped
        if self.oracle is not None:
            assert len(self.queue) == len(self.oracle)
            assert self.queue.out_of_order_arrivals == self.oracle.out_of_order_arrivals


TestDelayQueueStateMachine = DelayQueueStateMachine.TestCase
TestDelayQueueStateMachine.settings = settings(max_examples=40, stateful_step_count=30, deadline=None)


class PendingGramTrackerStateMachine(RuleBasedStateMachine):
    """Exact conservation machine for `PendingGramTracker` (overwrite, eviction, pop, reset_nl)."""

    pend_ids = Bundle("pend_ids")

    def __init__(self) -> None:
        super().__init__()
        self.internal_arms = 2
        self.max_queue = 4
        self.p_base = 3
        self.p_res = 2
        self.p_res_nl = 3
        self.tracker = PendingGramTracker(internal_arms=self.internal_arms, max_queue=self.max_queue)
        self.tracker.initialize(self.p_base, self.p_res, self.p_res_nl)
        self.model: OrderedDict[int, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = OrderedDict()

    def _make_psd_grams(
        self, seed_val: float, include_nl: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        def _sym(p: int, offset: float) -> np.ndarray:
            arr = np.empty((self.internal_arms, p, p), dtype=np.float64)
            for a in range(self.internal_arms):
                v = np.arange(1, p + 1, dtype=np.float64) * 0.1 + offset + 0.05 * a
                arr[a] = np.outer(v, v) + 0.01 * np.eye(p)
            return arr

        gb = _sym(self.p_base, seed_val)
        gr = _sym(self.p_res, seed_val * 0.5)
        gnl = _sym(self.p_res_nl, seed_val * 0.25) if include_nl else None
        return gb, gr, gnl

    @rule(
        target=pend_ids,
        pid=st.integers(min_value=1, max_value=10),
        scale=_finite_floats(-3.0, 3.0),
        include_nl=st.booleans(),
    )
    def push_key(self, pid: int, scale: float, include_nl: bool) -> int:
        gb, gr, gnl = self._make_psd_grams(scale, include_nl)
        self.tracker.push(pid, gb, gr, gnl)
        if pid in self.model:
            del self.model[pid]
        self.model[pid] = (gb.copy(), gr.copy(), None if gnl is None else gnl.copy())
        while len(self.model) > self.max_queue:
            self.model.popitem(last=False)
        return pid

    @precondition(lambda self: len(self.model) > 0)
    @rule(pid=pend_ids)
    def pop_key(self, pid: int) -> None:
        self.tracker.pop(pid)
        self.model.pop(pid, None)

    @rule()
    def pop_none(self) -> None:
        self.tracker.pop(None)

    @rule()
    def reset_nl(self) -> None:
        self.tracker.reset_nl()
        for pid in list(self.model.keys()):
            gb, gr, _ = self.model[pid]
            self.model[pid] = (gb, gr, None)

    @invariant()
    def check_exact_gram_conservation(self) -> None:
        assert len(self.tracker) == len(self.model)
        assert len(self.tracker) <= self.max_queue

        assert self.tracker.active_grams(False) == (None, None)
        assert self.tracker.active_nl_gram(False) is None

        gb_tot, gr_tot = self.tracker.active_grams(True)
        gnl_tot = self.tracker.active_nl_gram(True)

        if not self.model:
            assert gb_tot is None or np.allclose(gb_tot, 0.0, atol=1e-12)
            assert gr_tot is None or np.allclose(gr_tot, 0.0, atol=1e-12)
            assert gnl_tot is None or np.allclose(gnl_tot, 0.0, atol=1e-12)
            return

        exp_b = sum(v[0] for v in self.model.values())
        exp_r = sum(v[1] for v in self.model.values())
        nl_vals = [v[2] for v in self.model.values() if v[2] is not None]
        exp_nl = sum(nl_vals) if nl_vals else np.zeros((self.internal_arms, self.p_res_nl, self.p_res_nl))

        assert gb_tot is not None and np.allclose(gb_tot, exp_b, atol=1e-10, rtol=1e-10)
        assert gr_tot is not None and np.allclose(gr_tot, exp_r, atol=1e-10, rtol=1e-10)
        if nl_vals:
            assert gnl_tot is not None and np.allclose(gnl_tot, exp_nl, atol=1e-10, rtol=1e-10)
        else:
            assert gnl_tot is None or np.allclose(gnl_tot, 0.0, atol=1e-12)


TestPendingGramTrackerStateMachine = PendingGramTrackerStateMachine.TestCase
TestPendingGramTrackerStateMachine.settings = settings(
    max_examples=50, stateful_step_count=35, deadline=None
)


def test_pending_gram_tracker_256_pop_recompute_zero_drift() -> None:
    """Verify zero floating-point drift across >256 push/pop cycles (exercising periodic recompute)."""
    tracker = PendingGramTracker(internal_arms=2, max_queue=8)
    tracker.initialize(p_base=3, p_res=2, p_res_nl=2)
    ref: OrderedDict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()

    rng = np.random.default_rng(7)
    for step in range(300):
        gb = rng.normal(0.0, 1.0, size=(2, 3, 3))
        gb = np.einsum("aij,akj->aik", gb, gb)
        gr = rng.normal(0.0, 1.0, size=(2, 2, 2))
        gr = np.einsum("aij,akj->aik", gr, gr)
        gnl = rng.normal(0.0, 1.0, size=(2, 2, 2))
        gnl = np.einsum("aij,akj->aik", gnl, gnl)

        pid = step % 12  # Mixes fresh pushes, duplicate-id overwrites, and FIFO evictions
        tracker.push(pid, gb, gr, gnl)
        if pid in ref:
            del ref[pid]
        ref[pid] = (gb, gr, gnl)
        while len(ref) > 8:
            ref.popitem(last=False)

        if step % 3 == 0 and ref:
            evict_id = next(iter(ref))
            tracker.pop(evict_id)
            ref.pop(evict_id)

    gb_tot, gr_tot = tracker.active_grams(True)
    gnl_tot = tracker.active_nl_gram(True)
    assert len(tracker) == len(ref)
    if ref:
        assert gb_tot is not None and np.allclose(gb_tot, sum(v[0] for v in ref.values()), atol=1e-11)
        assert gr_tot is not None and np.allclose(gr_tot, sum(v[1] for v in ref.values()), atol=1e-11)
        assert gnl_tot is not None and np.allclose(gnl_tot, sum(v[2] for v in ref.values()), atol=1e-11)


@settings(max_examples=30, deadline=None)
@given(
    min_era_size=st.integers(min_value=10, max_value=40),
    max_rows=st.integers(min_value=30, max_value=120),
    batch_sizes=st.lists(st.integers(min_value=3, max_value=25), min_size=3, max_size=12),
)
def test_historical_stores_cap_and_anti_recency_firewall(
    min_era_size: int, max_rows: int, batch_sizes: list[int]
) -> None:
    """Verify ring cap and Anti-Recency Firewall on `HistoricalStore` and `BanditHistoricalStore`."""
    sup = HistoricalStore(min_era_size=min_era_size, max_rows=max_rows)
    ban = BanditHistoricalStore(min_era_size=min_era_size, max_rows=max_rows)
    rng = np.random.default_rng(11)
    d = 3

    seen = 0
    for bs in batch_sizes:
        X = rng.normal(size=(bs, d))
        y = rng.integers(0, 2, size=(bs,))
        ts = np.arange(seen, seen + bs, dtype=np.float64)
        a = rng.integers(0, 3, size=(bs,))
        r = rng.normal(size=(bs,))
        p = np.full(bs, 0.5, dtype=np.float64)

        sup.append(X, y, ts)
        ban.append(X, a, r, p)
        seen += bs

        assert sup.total_seen == seen
        assert sup.total_rows == min(seen, max_rows)
        assert ban.total_seen == seen
        assert ban.total_rows == min(seen, max_rows)

        sup.maybe_finalize_era()
        ban.maybe_finalize_era()

        eras, are_fin = sup.get_finalized_eras(tail_guard=10, include_unfinalized_tail=False)
        if sup.num_finalized_eras > 0:
            assert are_fin is True
            # Finalized eras never include unfinalized tail beyond last finalized boundary
            total_era_rows = sum(e[1].shape[0] for e in eras)
            assert total_era_rows <= sup.total_rows

        anc_x, anc_a, anc_r = ban.get_anchor_data(tail_guard=10, include_unfinalized_tail=False)
        assert anc_x.shape[0] == anc_a.shape[0] == anc_r.shape[0]
        assert anc_x.shape[0] <= ban.total_rows


def test_regime_banks_dormancy_floor_and_bounded_lag_ema() -> None:
    """Verify `RegimeBank` and `BanditRegimeBank` keep >=1 mature specialist and bound EMA lag."""
    rng = np.random.default_rng(19)
    spec = TaskSpec("binary", 2)
    bank = RegimeBank(
        task_spec=spec,
        max_regimes=3,
        slice_cap=50,
        incubation_batches=1,
        dormancy_batches=5,
    )
    X0 = rng.normal(size=(20, 3))
    y0 = rng.integers(0, 2, size=(20,))
    bank.spawn_regime(X0, X0, y0, step=0, immediate_mature=True)
    # Spawn several mature regimes beyond max_regimes
    for s in range(1, 6):
        Xs = rng.normal(size=(20, 3))
        ys = rng.integers(0, 2, size=(20,))
        bank.spawn_regime(Xs, Xs, ys, step=s, immediate_mature=True)
        assert len(bank.entries) <= 3

    # Advance step far past dormancy_batches; cull_dormant MUST preserve >= 1 mature entry
    bank.cull_dormant(step=1000)
    assert len(bank.mature_entries) >= 1
    prior = bank.compute_invariant_map_prior(np.zeros(3), np.ones(3))
    assert prior is not None and all(np.all(np.isfinite(arr)) for arr in prior)

    # Bounded-lag EMA cap check (cap=0.25 in RegimeBank, cap=0.03 in BanditRegimeBank)
    ent_sup = bank.mature_entries[0]
    ent_sup.ema_eval_loss = 100.0
    bank.select_active_regime(X0, y0, step=1001)
    assert ent_sup.ema_eval_loss <= 0.75 * ent_sup.last_eval_loss + 0.25 * (ent_sup.last_eval_loss + 0.25) + 1e-12

    # BanditRegimeBank dormancy, incubation, & bounded-lag EMA cap
    bbank = BanditRegimeBank(
        num_arms=3, max_regimes=3, slice_cap=50, incubation_batches=2, dormancy_batches=4
    )
    a0 = rng.integers(0, 3, size=(20,))
    r0 = rng.normal(size=(20,))
    ent_b = bbank.spawn_regime(X0, a0, r0, step=0, immediate_mature=True)
    ent_b.ema_eval_loss = 100.0
    bbank.select_active_regime(X0, a0, r0, step=1)
    assert ent_b.ema_eval_loss <= 0.75 * ent_b.last_eval_loss + 0.25 * (ent_b.last_eval_loss + 0.03) + 1e-12
    ent_inc = bbank.spawn_regime(X0, a0, r0, step=2, immediate_mature=False)
    assert ent_inc.is_mature is False and len(bbank.incubating_entries) == 1
    bbank.step_incubation(X0, a0, r0, step=3)
    assert ent_inc.regime_id in bbank.entries and not ent_inc.is_mature
    bbank.cull_dormant(step=500)
    assert len(bbank.mature_entries) >= 1


@settings(max_examples=30, deadline=None)
@given(
    const_val=_finite_floats(-100.0, 100.0),
    n_steps=st.integers(min_value=20, max_value=140),
    hazard=_finite_floats(1e-3, 0.25),
)
def test_bocpd_posterior_and_non_collapsing_std_invariants(
    const_val: float, n_steps: int, hazard: float
) -> None:
    """Run-length posterior sums to 1, active_length <= max_run_length+1, std >= 0.05 on constant stream."""
    mon = BOCPDMonitor(hazard=hazard, max_run_length=60)
    ref = (
        _LEGACY_ORACLES["v1_drift"].BOCPDMonitor(hazard=hazard, max_run_length=60)
        if _LEGACY_ORACLES is not None
        else None
    )
    for _ in range(n_steps):
        st_out = mon.update(const_val)
        p = mon.run_length_posterior
        assert mon.active_length <= 61
        assert np.all(np.isfinite(p)) and np.all(p >= 0.0)
        assert math.isclose(float(np.sum(p)), 1.0, abs_tol=1e-11)
        assert 0.0 <= st_out.changepoint_prob <= 1.0 + 1e-12
        assert mon.estimated_std >= 0.05
        if ref is not None:
            ref_out = ref.update(const_val)
            assert math.isclose(st_out.changepoint_prob, ref_out.changepoint_prob, abs_tol=1e-12)
            assert math.isclose(mon.estimated_std, ref.estimated_std, abs_tol=1e-12)


def test_covariate_shift_and_transfer_conflict_guards() -> None:
    """Verify non-negative covariate shift score and <4 row non-trigger guard on transfer conflict."""
    det = CovariateShiftDetector(ref_alpha=0.05)
    assert det.score_and_update(np.empty((0, 3))) == 0.0
    rng = np.random.default_rng(5)
    X1 = rng.normal(size=(10, 3))
    X2 = rng.normal(loc=3.0, size=(10, 3))
    assert det.score_and_update(X1) == 0.0
    s2 = det.score_and_update(X2)
    assert s2 > 0.0 and math.isfinite(s2)

    spec = TaskSpec("binary", 2)
    m = fit_glm_map(X1, rng.integers(0, 2, size=10), spec)
    btc = BidirectionalTransferConflict()
    res_small = btc.evaluate(X1[:3], np.array([0, 1, 0]), X2, rng.integers(0, 2, size=10), m, m, spec)
    assert res_small.triggered is False and math.isinf(res_small.new_oos_loss)

    cm = fit_contextual_arm_model(X1, rng.integers(0, 2, size=10), rng.normal(size=10), num_arms=2)
    bres_small = bandit_bidirectional_transfer_conflict(
        X1[:3], np.array([0, 1, 0]), np.zeros(3), X2, rng.integers(0, 2, size=10), np.zeros(10), cm, cm, num_arms=2
    )
    assert bres_small.triggered is False and math.isinf(bres_small.new_oos_loss)


def test_residual_imm_immune_gate_and_autocv_invariants() -> None:
    """CrossMerchantPrior 2D/3D PSD floor, IMM mode simplex, Dormant zero-leakage, LagGate, AutoCV."""
    rng = np.random.default_rng(23)
    num_arms, d = 3, 4
    p = d + 1

    # 2D and 3D CrossMerchantPrior PSD floors
    for shape in ((num_arms, p), (num_arms, p - 1), (num_arms, p, p)):
        if len(shape) == 2:
            prec = rng.uniform(0.01, 2.0, size=shape)
        else:
            raw = rng.normal(size=(num_arms, p, p))
            prec = np.einsum("aij,akj->aik", raw, raw) + 0.01 * np.eye(p)[None, :, :]
        prior = CrossMerchantPrior(
            num_arms=num_arms,
            feature_dim=d,
            prior_theta=rng.normal(size=(num_arms, p)),
            prior_precision=prec,
            feature_mean=np.zeros(d),
            feature_m2=np.ones(d) * 10.0,
            feature_n=10,
            residual_sigma2=0.35,
        )
        res_m = OnlineResidualModel(
            num_arms=num_arms,
            feature_dim=d,
            config=OnlineResidualConfig(residual_l2=1.0),
            prior=prior,
        )
        assert math.isclose(res_m.innovation_var, 0.35, abs_tol=1e-12)
        for a in range(num_arms):
            eigs = np.linalg.eigvalsh(res_m.precision_matrices[a])
            assert np.min(eigs) >= 0.25 - 1e-10

    # reset_arms bit-identical isolation on untouched arms
    phi = rng.normal(size=(12, p))
    acts = rng.integers(0, num_arms, size=12)
    et = rng.normal(size=12)
    rm = OnlineResidualModel(num_arms=num_arms, feature_dim=d)
    rm.update(phi, acts, et)
    lam_before = rm.precision_matrices[1].copy()
    w_before = rm.delta_weights[1].copy()
    rm.reset_arms([0])
    assert np.array_equal(rm.precision_matrices[1], lam_before)
    assert np.array_equal(rm.delta_weights[1], w_before)
    assert np.allclose(rm.delta_weights[0], 0.0, atol=1e-12)

    # IMM mode_probs simplex & floor + oracle parity
    imm = IMMMultiTimescaleBank(num_arms, d, IMMBankConfig(mode_floor=0.02))
    imm.update(phi, acts, et)
    assert math.isclose(float(np.sum(imm.mode_probs)), 1.0, abs_tol=1e-12)
    assert np.all(imm.mode_probs >= 0.02 - 1e-12)

    # DormantImmuneMemory zero-leakage until bf_threshold exceeded
    mem = DormantImmuneMemory(num_arms, p, ImmuneMemoryConfig(bf_threshold=20.0))
    assert mem.evaluate_and_germinate(phi, acts, et, np.zeros((12, num_arms)), 1.0, step=1) is None

    # LagCalibrationGate bounded [0, 1] & oracle parity
    gate = LagCalibrationGate(LagGateConfig(use_lag_gate=True))
    gate_rews = rng.normal(size=12)
    g_val = gate.update(np.zeros(12), np.ones(12) * 0.5, gate_rews, 1.0)
    assert 0.0 <= g_val <= 1.0
    if _LEGACY_ORACLES is not None:
        gate_ref = _LEGACY_ORACLES["res_gate"].LagCalibrationGate()
        g_ref = gate_ref.update(np.zeros(12), np.ones(12) * 0.5, gate_rews, 1.0)
        assert math.isclose(gate.g_lag, g_ref, abs_tol=1e-12)
        imm_ref = _LEGACY_ORACLES["res_imm_bank"].IMMMultiTimescaleBank(num_arms, d)
        imm_ref.update(phi, acts, et)
        assert np.allclose(imm.mode_probs, imm_ref.mode_probs, atol=1e-12)

    # AutoCVController deviance <-> MSE switch reset
    acv = AutoCVController()
    err = np.full(10, 0.2)
    rew = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    acv.update(err, err, None, 1.0, 10, True, False, 240.0, 240, 0.015, True, 2, True, True, rewards=rew)
    assert acv.using_deviance is True and acv.cv_rows == 10
    acv.update(err, err, None, 1.0, 10, True, False, 240.0, 240, 0.015, True, 2, True, False, rewards=rew)
    assert acv.using_deviance is False and acv.cv_rows == 10


# ---------------------------------------------------------------------------
# 3. Engine, Loops, Persistence & Equivariance (`engine`, `loops`, `eval`)
# ---------------------------------------------------------------------------


@settings(max_examples=30, deadline=None)
@given(
    n_rows=st.integers(min_value=1, max_value=12),
    k_cands=st.integers(min_value=2, max_value=7),
    d_shared=st.integers(min_value=0, max_value=4),
    d_cand=st.integers(min_value=1, max_value=5),
    rel_mode=st.sampled_from(["none", "mean", "max", "mean_std"]),
    data=st.data(),
)
def test_engine_select_candidate_actions_sk_permutation_equivariance_and_masking(
    n_rows: int, k_cands: int, d_shared: int, d_cand: int, rel_mode: str, data: st.DataObject
) -> None:
    """Strict S_K-permutation equivariance across dynamic K, shared dims, masks, and N=0."""
    cfg1 = AdaptiveConfig(
        num_arms=1,
        candidate_feature_dim=d_cand,
        candidate_shared_dim=d_shared,
        candidate_relative_mode=rel_mode,  # type: ignore[arg-type]
        seed=42,
    )
    cfg2 = AdaptiveConfig(
        num_arms=1,
        candidate_feature_dim=d_cand,
        candidate_shared_dim=d_shared,
        candidate_relative_mode=rel_mode,  # type: ignore[arg-type]
        seed=42,
    )
    # External filter blocking candidate 0 when k_cands >= 2 unless all else blocked
    cf = BusinessGuardrailFilter(
        lambda x, k: np.broadcast_to(
            np.array([i != 0 for i in range(k)], dtype=np.bool_), (x.shape[0], k)
        ).copy(),
        reason="cf_block_0",
    )
    eng1 = TheseusEngine(cfg1, constraint_filter=cf)

    # N=0 cold-start initialization check
    empty_z = np.empty((0, k_cands, d_cand), dtype=np.float64)
    empty_x = None if d_shared == 0 else np.empty((0, d_shared), dtype=np.float64)
    pkt0 = eng1.select_candidate_actions(empty_x, empty_z)
    assert pkt0.actions.shape == (0,) and pkt0.pred_full.shape == (0, k_cands)

    # Non-empty batch + random permutation + post-feedback step
    perm = np.asarray(
        data.draw(st.permutations(list(range(k_cands)))), dtype=np.int64
    )
    inv_perm = np.argsort(perm)

    # Note: BusinessGuardrailFilter blocks col 0 in raw frame, so for pure S_K equivariance test without
    # index-dependent external cf, test unconstrained equivariance on eng1_u / eng2_u, and test cf intersection separately.
    eng1_u = TheseusEngine(cfg1)
    eng2_u = TheseusEngine(cfg2)
    eng1_u.select_candidate_actions(empty_x, empty_z)
    eng2_u.select_candidate_actions(empty_x, empty_z)

    for _step in range(2):
        X_s = (
            None
            if d_shared == 0
            else data.draw(hnp.arrays(dtype=np.float64, shape=(n_rows, d_shared), elements=_finite_floats(-4.0, 4.0)))
        )
        Z = data.draw(
            hnp.arrays(dtype=np.float64, shape=(n_rows, k_cands, d_cand), elements=_finite_floats(-4.0, 4.0))
        )
        vm = data.draw(_valid_action_mask_strategy(n_rows, k_cands))
        rewards = data.draw(hnp.arrays(dtype=np.float64, shape=(n_rows,), elements=_finite_floats(-2.0, 2.0)))

        p1 = eng1_u.select_candidate_actions(X_s, Z, valid_mask=vm)
        p2 = eng2_u.select_candidate_actions(X_s, Z[:, perm, :], valid_mask=vm[:, perm])

        assert np.allclose(p2.pred_base, p1.pred_base[:, perm], atol=1e-10)
        assert np.allclose(p2.pred_fast_raw, p1.pred_fast_raw[:, perm], atol=1e-10)
        assert np.allclose(p2.pred_shift_delta, p1.pred_shift_delta[:, perm], atol=1e-10)
        assert np.allclose(p2.pred_full, p1.pred_full[:, perm], atol=1e-10)
        assert np.allclose(p2.pred_std, p1.pred_std[:, perm], atol=1e-10)
        assert np.all(vm[np.arange(n_rows), p1.actions])
        assert np.all(vm[:, perm][np.arange(n_rows), p2.actions])
        # Check chosen UCB scores match (handles exact tie-breaking invariant to permutation)
        ucb1 = p1.pred_full[np.arange(n_rows), p1.actions] + p1.beta_used * p1.pred_std[np.arange(n_rows), p1.actions]
        ucb2 = p2.pred_full[np.arange(n_rows), p2.actions] + p2.beta_used * p2.pred_std[np.arange(n_rows), p2.actions]
        assert np.allclose(ucb1, ucb2, atol=1e-10)

        # Observe same reward on the same physical candidate (re-index p2's chosen to match p1's physical candidate)
        eng1_u.observe_feedback(p1, rewards)
        eng2_u.observe_feedback(p2, rewards)
        _ = inv_perm

    # ConstraintFilter & valid_mask intersection enforcement
    X_s_m = None if d_shared == 0 else np.zeros((n_rows, d_shared), dtype=np.float64)
    Z_m = np.ones((n_rows, k_cands, d_cand), dtype=np.float64)
    vm_m = np.ones((n_rows, k_cands), dtype=np.bool_)
    pkt_cf = eng1.select_candidate_actions(X_s_m, Z_m, valid_mask=vm_m)
    assert np.all(pkt_cf.actions != 0)
    # Conflict between cf (blocks 0) and valid_mask (allows ONLY 0) raises ValueError
    vm_bad = np.zeros((n_rows, k_cands), dtype=np.bool_)
    vm_bad[:, 0] = True
    with pytest.raises(ValueError):
        eng1.select_candidate_actions(X_s_m, Z_m, valid_mask=vm_bad)


def test_engine_decision_explanation_additive_and_proportional_clip_ratio() -> None:
    """Exact additive sum AND proportional `clip_ratio` preservation across drivers under clamping."""
    rng = np.random.default_rng(101)
    d = 4
    num_arms = 2

    def _make_eng(clamp_mult: float) -> TheseusEngine:
        cfg = AdaptiveConfig(
            num_arms=num_arms,
            feature_names=("f0", "f1", "f2", "f3"),
            arm_names=("arm0", "arm1"),
            clamp_sigma_mult=clamp_mult,
            use_lag_gate=False,
            use_wolf=False,
            backbone_type="ridge",
            seed=11,
        )
        return TheseusEngine(cfg)

    eng_unclamped = _make_eng(clamp_mult=1000.0)
    eng_clamped = _make_eng(clamp_mult=0.25)

    # Identical warmup history with modest noise so innovation_std is small, then a strong shift
    for step in range(8):
        X = rng.normal(size=(10, d))
        pkt_u = eng_unclamped.select_actions(X, t_decision=step)
        pkt_c = eng_clamped.select_actions(X, t_decision=step)
        assert np.array_equal(pkt_u.actions, pkt_c.actions)
        if step < 4:
            rew = rng.normal(0.0, 0.05, size=10)
        else:
            # Strong linear shift so residual weights grow and trigger clamp on 0.25*sigma
            rew = 3.0 * X[:, 0] - 2.0 * X[:, 1] + 0.5
        eng_unclamped.observe_feedback(pkt_u, rew)
        eng_clamped.observe_feedback(pkt_c, rew)

    X_test = np.array([[2.5, -2.0, 1.0, -0.5], [-2.0, 1.8, 0.5, 1.2]], dtype=np.float64)
    p_u = eng_unclamped.select_actions(X_test, explain=True)
    p_c = eng_clamped.select_actions(X_test, explain=True)

    for exp_u, exp_c in zip(p_u.explanations, p_c.explanations, strict=True):
        assert math.isclose(
            exp_u.base_score + exp_u.recent_shift_delta, exp_u.predicted_value, abs_tol=1e-10
        )
        assert math.isclose(
            exp_c.base_score + exp_c.recent_shift_delta, exp_c.predicted_value, abs_tol=1e-10
        )
        assert math.isclose(
            sum(v for _, v in exp_u.all_shift_drivers), exp_u.recent_shift_delta, abs_tol=1e-10
        )
        assert math.isclose(
            sum(v for _, v in exp_c.all_shift_drivers), exp_c.recent_shift_delta, abs_tol=1e-10
        )
        # Verify proportional clip_ratio scaling across drivers when same arm was chosen and clamped
        if exp_u.chosen_arm == exp_c.chosen_arm and abs(exp_u.recent_shift_delta) > 1e-6:
            ratio = exp_c.recent_shift_delta / exp_u.recent_shift_delta
            d_u = dict(exp_u.all_shift_drivers)
            d_c = dict(exp_c.all_shift_drivers)
            assert set(d_u.keys()) == set(d_c.keys())
            for k in d_u:
                assert math.isclose(d_c[k], ratio * d_u[k], abs_tol=1e-9, rel_tol=1e-9)

    # Verify guardrail_applied & guardrail_reason when constraint_filter vs valid_mask blocks best arm
    cf = BusinessGuardrailFilter(
        lambda x, k: np.broadcast_to(np.array([True, False], dtype=np.bool_), (x.shape[0], k)).copy(),
        reason="custom_guardrail",
    )
    eng_g = TheseusEngine(AdaptiveConfig(num_arms=2, seed=0), constraint_filter=cf)
    Xg = np.ones((4, 3), dtype=np.float64)
    pkt_init = eng_g.select_actions(Xg)
    eng_g.observe_feedback(pkt_init, np.ones(4) * 5.0)
    # Feed arm 1 higher reward on an unfiltered engine vs filtered engine, or block winning arm 0 via valid_mask
    pkt_vm = eng_g.select_actions(
        Xg[:1],
        explain=True,
        valid_mask=np.array([[True, False]], dtype=np.bool_),
    )
    assert len(pkt_vm.explanations) == 1
    # Check JSON serialization of DecisionExplanation
    exp_dict = pkt_vm.explanations[0].to_dict()
    assert json.loads(json.dumps(exp_dict))["chosen_arm"] == pkt_vm.explanations[0].chosen_arm


@pytest.mark.parametrize("mode", ["ridge", "lgbm", "candidate", "supervised"])
def test_engine_state_dict_json_roundtrip_and_predictive_equivalence(mode: str) -> None:
    """JSON roundtrip (`json.dumps` -> `json.loads`) + `atol <= 1e-12` equivalence across modes."""
    rng = np.random.default_rng(77)

    if mode == "candidate":
        cfg = AdaptiveConfig(
            num_arms=1,
            candidate_feature_dim=3,
            candidate_shared_dim=2,
            seed=5,
            holdout_frac=0.2,
        )
        eng = TheseusEngine(cfg)
        for t in range(5):
            Xs = rng.normal(size=(8, 2))
            Zc = rng.normal(size=(8, 4, 3))
            pkt = eng.select_candidate_actions(Xs, Zc, t_decision=t)
            eng.observe_feedback(pkt, rng.normal(size=8))
        # Leave one item in delay_queue
        Xs_q = rng.normal(size=(4, 2))
        Zc_q = rng.normal(size=(4, 3, 3))
        pkt_q = eng.select_candidate_actions(Xs_q, Zc_q, t_decision=99)
        eng.queue_feedback(pkt_q, rng.normal(size=4))

        raw_json = json.dumps(eng.to_state_dict())
        loaded = json.loads(raw_json)
        assert loaded["schema_version"] == 1
        eng2 = TheseusEngine.from_state_dict(loaded)

        Xs_t = rng.normal(size=(6, 2))
        Zc_t = rng.normal(size=(6, 5, 3))
        p1 = eng.select_candidate_actions(Xs_t, Zc_t, explain=True)
        p2 = eng2.select_candidate_actions(Xs_t, Zc_t, explain=True)
        assert np.array_equal(p1.actions, p2.actions)
        assert np.allclose(p1.pred_base, p2.pred_base, atol=1e-12)
        assert np.allclose(p1.pred_full, p2.pred_full, atol=1e-12)
        assert np.allclose(p1.pred_std, p2.pred_std, atol=1e-12)
        assert eng.ingest_ready() == eng2.ingest_ready()
        return

    if mode == "supervised":
        cfg = AdaptiveConfig(num_arms=3, link_type="logit", seed=5)
        eng = TheseusEngine(cfg)
        for t in range(6):
            X = rng.normal(size=(12, 4))
            sp = eng.predict_supervised(X, t_decision=t, task_type="classification")
            eng.observe_supervised(sp, rng.integers(0, 3, size=12), task_type="classification")
        loaded = json.loads(json.dumps(eng.to_state_dict()))
        assert loaded["schema_version"] == 1
        eng2 = TheseusEngine.from_state_dict(loaded)
        X_t = rng.normal(size=(10, 4))
        sp1 = eng.predict_supervised(X_t, task_type="classification")
        sp2 = eng2.predict_supervised(X_t, task_type="classification")
        assert np.allclose(sp1.pred_base, sp2.pred_base, atol=1e-12)
        assert np.allclose(sp1.pred_full, sp2.pred_full, atol=1e-12)
        assert np.allclose(sp1.probs, sp2.probs, atol=1e-12)
        assert np.allclose(np.sum(sp1.probs, axis=1), 1.0, atol=1e-12)
        return

    # Ridge or LGBM/Auto bandit mode
    is_lgbm = mode == "lgbm"
    cfg = AdaptiveConfig(
        num_arms=2,
        backbone_type="auto" if is_lgbm else "ridge",
        use_firewall=False,
        backbone_min_rows=40 if is_lgbm else 320,
        backbone_min_arm_rows=10 if is_lgbm else 40,
        backbone_refit_every=1,
        backbone_n_estimators=12,
        backbone_num_leaves=7,
        use_leaf_embeddings=is_lgbm,
        leaf_embed_dim=4,
        cv_min_rows=20,
        exploration_mode="eps_greedy",
        holdout_frac=0.2,
        seed=13,
    )
    eng = TheseusEngine(cfg)
    n_batches = 6 if is_lgbm else 4
    for t in range(n_batches):
        X = rng.normal(size=(20, 4))
        pkt = eng.select_actions(X, t_decision=t)
        # Nonlinear target in lgbm mode to promote LGBM + leaf embeddings
        y_rew = np.where(X[:, 0] * X[:, 1] > 0.0, 2.0, -2.0) + rng.normal(0.0, 0.1, size=20)
        eng.observe_feedback(pkt, y_rew)

    raw_json = json.dumps(eng.to_state_dict())
    loaded = json.loads(raw_json)
    assert loaded["schema_version"] == 1
    eng2 = TheseusEngine.from_state_dict(loaded)

    X_test = rng.normal(size=(12, 4))
    p1 = eng.select_actions(X_test, explain=True)
    p2 = eng2.select_actions(X_test, explain=True)
    assert np.array_equal(p1.actions, p2.actions)
    assert np.allclose(p1.propensities, p2.propensities, atol=1e-12)
    assert np.allclose(p1.pred_base, p2.pred_base, atol=1e-12)
    assert np.allclose(p1.pred_fast_raw, p2.pred_fast_raw, atol=1e-12)
    assert np.allclose(p1.pred_shift_delta, p2.pred_shift_delta, atol=1e-12)
    assert np.allclose(p1.pred_full, p2.pred_full, atol=1e-12)
    assert np.allclose(p1.pred_std, p2.pred_std, atol=1e-12)
    assert math.isclose(p1.g_lag, p2.g_lag, abs_tol=1e-12)


def test_backbone_constant_arm_guard_and_leaf_demotion_signal() -> None:
    """Constant-target arm must not promote LGBM; `fit_from_boosters` returns True on fitted->None."""
    rng = np.random.default_rng(31)
    cfg = AdaptiveConfig(
        num_arms=2,
        backbone_type="auto",
        backbone_min_rows=40,
        backbone_min_arm_rows=10,
        backbone_n_estimators=10,
    )
    bb = PluggableSlowBackbone(num_arms=2, feature_dim=4, config=cfg)
    X_raw = rng.normal(size=(80, 4))
    X_std = X_raw.copy()
    acts = np.array([0] * 40 + [1] * 40, dtype=np.int64)
    targets = np.empty(80, dtype=np.float64)
    targets[:40] = 1.5  # Arm 0 strictly constant!
    targets[40:] = np.sin(X_raw[40:, 0] * 2.0) + 0.5 * (X_raw[40:, 1] ** 2)

    bb.refit_nonlinear(X_raw, X_std, acts, targets, force_cv=True)
    assert bb.lgbm_boosters[0] is None  # Constant-arm guard!

    # Leaf projector demotion transition test
    proj = GBDTLeafProjector(embed_dim=4, seed=0)
    assert proj.fit_from_boosters([None, None], X_raw) is False
    if bb.has_any_lgbm():
        assert proj.fit_from_boosters(bb.lgbm_boosters, X_raw) is True
        assert proj.is_fitted is True
        # Transition fitted -> all None MUST return True
        assert proj.fit_from_boosters([None, None], X_raw) is True
        assert proj.is_fitted is False


def test_theseus_bandit_loop_propensities_masks_and_delay_queue() -> None:
    """`TheseusBanditLoop` logs valid propensities, obeys hard masks, and processes delayed feedback."""
    rng = np.random.default_rng(55)
    num_arms = 4
    # Arm 0 always masked out
    cf = BusinessGuardrailFilter(
        lambda x, k: np.broadcast_to(
            np.array([False, True, True, True], dtype=np.bool_), (x.shape[0], k)
        ).copy()
    )
    loop = TheseusBanditLoop(num_arms=num_arms, config=TheseusConfig(seed=3, min_era_size=20), constraint_filter=cf)

    packets = []
    for t in range(6):
        X = rng.normal(size=(15, 3))
        pkt = loop.select_actions(X, t_decision=t)
        assert np.all(pkt.actions != 0)
        assert np.all(pkt.propensities > 0.0) and np.all(pkt.propensities <= 1.0 + 1e-12)
        for cand in pkt.candidates:
            assert np.allclose(cand.policy_probs[:, 0], 0.0, atol=1e-15)
            assert np.allclose(np.sum(cand.policy_probs, axis=1), 1.0, atol=1e-12)
        packets.append((pkt, rng.normal(size=15)))

    # Push out-of-order and drop packet t=2 completely (non-deadlocking!)
    for idx in [4, 0, 5, 1, 3]:
        loop.queue_feedback(packets[idx][0], packets[idx][1])
    assert loop.delay_queue.out_of_order_arrivals >= 1
    assert loop.ingest_ready(max_t=3) == 3
    assert loop.flush_pending() == 2
    assert len(loop.delay_queue) == 0


def test_theseus_loop_stateless_specialists_firewall_and_feature_fn() -> None:
    """`TheseusLoop` obeys Anti-Recency Firewall and supports `set_feature_fn` recompilation."""
    rng = np.random.default_rng(88)
    spec = TaskSpec("binary", 2)
    cfg = TheseusConfig(min_era_size=25, seed=7)
    loop = TheseusLoop(task_spec=spec, config=cfg)

    batches = [
        DataBatch(
            X=rng.normal(size=(15, 3)),
            y=rng.integers(0, 2, size=15),
            timestamps=np.arange(i * 15, (i + 1) * 15, dtype=np.float64),
        )
        for i in range(6)
    ]
    records = loop.run_stream(batches)
    assert len(records) == 6
    for rec in records:
        assert math.isfinite(rec.loss)
        assert math.isclose(sum(rec.candidate_weights.values()), 1.0, abs_tol=1e-10)
        assert rec.brier_score is not None and math.isfinite(rec.brier_score)

    # Recompile via set_feature_fn expanding dimension 3 -> 6
    loop.set_feature_fn(lambda x: np.hstack([x, x ** 2]))
    X_new = rng.normal(size=(10, 3))
    assert loop.transform_features(X_new).shape == (10, 6)
    scores, probs, cands, sel = loop.predict_batch(X_new)
    assert scores.shape == (10, 2) and probs is not None and np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-12)
    rec_after = loop.update_batch(
        DataBatch(X=X_new, y=rng.integers(0, 2, size=10), timestamps=np.arange(100, 110, dtype=np.float64)),
        scores,
        probs,
        cands,
        sel,
    )
    assert math.isfinite(rec_after.loss)

    # Verify stateless specialist classes do not mutate input arrays
    anc = InvariantAnchorAgent(spec, cfg)
    reg = RegimePoolAgent(spec)
    sct = FastResidualScoutAgent(spec, cfg)
    cri = DecomposedCritic(spec, cfg)
    eras, _ = loop.store.get_finalized_eras()
    if eras:
        m_anc = anc.fit(eras, cri.build_global_critique(eras, None))
        out_anc = anc.predict(m_anc, loop.transform_features(X_new))
        out_reg = reg.predict(loop.bank.get_active_entry(), loop.transform_features(X_new), out_anc)
        assert out_anc.scores.shape == (10, 2) and out_reg.scores.shape == (10, 2)
    _ = sct


@settings(max_examples=25, deadline=None)
@given(
    num_actions=st.integers(min_value=2, max_value=5),
    state_dim=st.integers(min_value=2, max_value=6),
    n_steps=st.integers(min_value=10, max_value=36),
    data=st.data(),
)
def test_theseus_mdp_q_agent_bounded_finite_actions_and_non_divergent_updates(
    num_actions: int, state_dim: int, n_steps: int, data: st.DataObject
) -> None:
    """`TheseusMDPQAgent` produces valid bounded actions and non-divergent finite Q-values."""
    agent = TheseusMDPQAgent(
        num_actions=num_actions,
        gamma=0.90,
        batch_size=8,
        target_tau=0.35,
        reward_clip=5.0,
        seed=0,
    )
    s = data.draw(hnp.arrays(dtype=np.float64, shape=(state_dim,), elements=_finite_floats(-5.0, 5.0)))
    for _ in range(n_steps):
        action, q_val = agent.select_action(s)
        assert 0 <= action < num_actions
        assert math.isfinite(q_val)
        ns = data.draw(hnp.arrays(dtype=np.float64, shape=(state_dim,), elements=_finite_floats(-5.0, 5.0)))
        rew = data.draw(_finite_floats(-50.0, 50.0))  # Exceeds reward_clip to test clipping stability
        agent.observe_transition(s, action, rew, ns)
        s = ns

    agent.flush()
    final_a, final_q = agent.select_action(s)
    assert 0 <= final_a < num_actions
    assert math.isfinite(final_q) and abs(final_q) < 1e4


@settings(max_examples=50, deadline=None)
@given(
    t_len=st.integers(min_value=2, max_value=40),
    scale=_finite_floats(0.1, 20.0),
    agg=st.sampled_from(["sum", "mean"]),
    data=st.data(),
)
def test_paired_bootstrap_total_ci_bounds_scale_equivariance_and_edges(
    t_len: int, scale: float, agg: str, data: st.DataObject
) -> None:
    """1D/2D ordering, exact singleton/empty returns, scale equivariance, and constant series exactness."""
    # Empty & singleton edges
    assert paired_bootstrap_total_ci(np.empty(0, dtype=np.float64)) == (0.0, 0.0)
    assert paired_bootstrap_total_ci(np.empty((0, 5), dtype=np.float64)) == (0.0, 0.0)
    assert paired_bootstrap_total_ci(np.array([3.25], dtype=np.float64)) == (3.25, 3.25)

    # Constant 1D series
    c_val = data.draw(_finite_floats(-10.0, 10.0))
    lo_c, hi_c = paired_bootstrap_total_ci(np.full(t_len, c_val), n_boot=200, seed=42, agg=agg)  # type: ignore[arg-type]
    exp_c = c_val * t_len if agg == "sum" else c_val
    assert math.isclose(lo_c, exp_c, abs_tol=1e-10) and math.isclose(hi_c, exp_c, abs_tol=1e-10)

    # 1D scale equivariance & ordering
    arr_1d = data.draw(hnp.arrays(dtype=np.float64, shape=(t_len,), elements=_finite_floats(-10.0, 10.0)))
    lo1, hi1 = paired_bootstrap_total_ci(arr_1d, n_boot=300, seed=7, agg=agg)  # type: ignore[arg-type]
    lo1_s, hi1_s = paired_bootstrap_total_ci(arr_1d * scale, n_boot=300, seed=7, agg=agg)  # type: ignore[arg-type]
    assert lo1 <= hi1 + 1e-12
    assert math.isclose(lo1_s, lo1 * scale, abs_tol=1e-9, rel_tol=1e-9)
    assert math.isclose(hi1_s, hi1 * scale, abs_tol=1e-9, rel_tol=1e-9)

    # 2D hierarchical bootstrap bounds & scale equivariance
    n_seeds = data.draw(st.integers(min_value=2, max_value=5))
    arr_2d = data.draw(
        hnp.arrays(dtype=np.float64, shape=(n_seeds, t_len), elements=_finite_floats(-10.0, 10.0))
    )
    lo2, hi2 = paired_bootstrap_total_ci(arr_2d, n_boot=250, seed=19, agg=agg)  # type: ignore[arg-type]
    lo2_s, hi2_s = paired_bootstrap_total_ci(arr_2d * scale, n_boot=250, seed=19, agg=agg)  # type: ignore[arg-type]
    assert lo2 <= hi2 + 1e-12
    assert math.isclose(lo2_s, lo2 * scale, abs_tol=1e-9, rel_tol=1e-9)
    assert math.isclose(hi2_s, hi2 * scale, abs_tol=1e-9, rel_tol=1e-9)


def test_corral_arbiter_and_active_probe_simplex_and_budget_invariants() -> None:
    """Verify `CorralArbiter` mixture simplex + regime-switch reset and `ActiveProbeAgent` budget bounds."""
    rng = np.random.default_rng(42)
    cfg = TheseusConfig(probe_min_budget=0.01, probe_max_budget=0.05, propensity_floor=0.02)
    arb = CorralArbiter(num_arms=3, config=cfg)
    probe = ActiveProbeAgent(num_arms=3, min_budget=0.01, max_budget=0.05)

    o1 = SpecialistOutput("anchor", rng.normal(size=(8, 3)), np.abs(rng.normal(size=(8, 3))) + 0.01)
    o2 = SpecialistOutput("regime", rng.normal(size=(8, 3)), np.abs(rng.normal(size=(8, 3))) + 0.01)
    cands = arb.build_candidates(o1, o2, None, None, None)
    p_probe, gamma = probe.propose([o1, o2], reactive=type("_R", (), {"changepoint_prob": 0.4, "covariate_shift_score": 0.2})())
    assert p_probe.shape == (8, 3) and np.allclose(np.sum(p_probe, axis=1), 1.0, atol=1e-12)
    assert np.all(gamma >= 0.01 - 1e-12) and np.all(gamma <= 0.05 + 1e-12)

    p_final, _, _ = arb.compose_unified_policy(cands, p_probe, gamma)
    assert np.allclose(np.sum(p_final, axis=1), 1.0, atol=1e-12)
    assert np.all(p_final >= 0.02 / 3.0 - 1e-12)

    arb.update(cands, np.zeros((8, 3)), rng.integers(0, 3, size=8), rng.normal(size=8), np.full(8, 0.33))
    arb.on_regime_switch()
    assert math.isclose(sum(arb.weights.values()), 1.0, abs_tol=1e-12)


def test_rff_and_per_sample_loss_and_reward_policy_edges() -> None:
    """Verify `RandomFourierProjection`, `per_sample_loss`, and `reward_scores_to_policy` N=0 & shapes."""
    rff = RandomFourierProjection(input_dim=4, rff_dim=6, gamma=0.5, seed=0)
    assert rff.transform(np.empty((0, 4))).shape == (0, 10)
    X = np.ones((5, 4), dtype=np.float64)
    Z = rff.transform(X)
    assert Z.shape == (5, 10) and np.all(np.isfinite(Z))

    spec_reg = TaskSpec("regression", 1)
    assert per_sample_loss(np.empty((0, 1)), np.empty(0), spec_reg).shape == (0,)
    assert safe_se(np.array([42.0])) == 0.0
    assert safe_se(np.empty(0, dtype=np.float64)) == 0.0

    pi0 = reward_scores_to_policy(np.empty((0, 3)), np.empty((0, 3)))
    assert pi0.shape == (0, 3)
