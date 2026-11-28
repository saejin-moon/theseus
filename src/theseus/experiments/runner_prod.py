"""Stage 1 + Phase E (`prod` branch) Commerce, Payments, Ad-Routing & Real-Click OPE Runner.

Compares `TheseusProdEngine` (hardened with MAD/20%-trimmed cold-start variance, WoLF-robust
BOCPD signal, `wolf_c=3.5`, `valid_mask` intersection, and Built-In 5% Ghost-Holdout
Incrementality Proof) against BOTH pragmatic SMB baselines AND modern SOTA commerce baselines:
  - SMB Baselines: `StaticRules`, `StaticOfflineLGBM`, `RollingLGBM`, `OnlineDLinUCB`
  - Modern SOTA Baselines: `VWSquareCB`, `DRLearnerLGBM`, `dLinTS`

Benchmarks (P1–P8):
  P1: `uci_online_retail_ii` (2-yr real invoices)
  P2: `shopify_margin_offers` (180d, 3d delay, 15% margin floor)
  P3: `stripe_payment_risk_retry` (180d, 14d delay, VIP never-block, FDR)
  P4: `zozo_open_bandit` (Real ZOZOTOWN Open Bandit clicks + Switch-DR/DR/IPS OPE; `--full` flag)
  P5: `uci_online_shoppers` (12,330 real sessions across 10 months)
  P6: `uci_credit_default` (30,000 real payment default accounts, FDR & slip-through)
  P7: `smb_low_volume_stress` (15 orders/day, 14d delay stress test)
  P8: `ad_creative_landing_routing` (Shopify + Meta/Google Ads, 7d delay, creative fatigue)
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402

from theseus.bandits.ope import dr_estimate, ips_estimate, switch_dr_estimate  # noqa: E402
from theseus.baselines.bandit_baselines import DLinUCBBaseline  # noqa: E402
from theseus.baselines.sota_baselines import (  # noqa: E402
    DelayAdjustedDLinUCBBaseline,
    DiscountedLinTSBaseline,
    DRLearnerUpliftBaseline,
    VWSquareCBBaseline,
)
from theseus.benchmarks.prod_commerce import (  # noqa: E402
    CommerceBenchmark,
    generate_shopify_offer_benchmark,
    generate_stripe_payment_benchmark,
    load_uci_online_retail_benchmark,
)
from theseus.benchmarks.prod_commerce_v3 import (  # noqa: E402
    LoggedBanditOPEBenchmark,
    build_smb_peer_cohort_prior,
    generate_ad_creative_landing_routing_benchmark,
    generate_smb_low_volume_stress_benchmark,
    load_uci_credit_default_benchmark,
    load_uci_online_shoppers_benchmark,
    load_zozo_open_bandit_dataset,
)
from theseus.prod.engine import (  # noqa: E402
    CrossMerchantPrior,
    DecisionExplanation,
    ProdConfig,
    ProdDecisionBatch,
    TheseusProdEngine,
)
from theseus.prod.reporting import (  # noqa: E402
    MerchantROISummary,
    compute_merchant_roi_summary,
    render_merchant_report_md,
)

ALL_COMMERCE_BENCHMARKS = [
    "shopify_margin_offers",
    "stripe_payment_risk_retry",
    "uci_online_retail_ii",
    "uci_online_shoppers",
    "uci_credit_default",
    "smb_low_volume_stress",
    "ad_creative_landing_routing",
]


@dataclass
class ProdRunResult:
    method: str
    benchmark: str
    seed: int
    total_value: float
    mean_regret: float
    peak_fdr: float | None
    chargeback_rate: float | None
    peak_recovery_batches: float | None
    guardrail_violations: int
    mean_hot_ms: float
    mean_delay_confidence: float


class _GuardedOfflineLGBM:
    """Fair SMB baseline: StaticOfflineLGBM (train once) or RollingLGBM (periodic sliding refit)."""

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        rolling_window: int | None = None,
        refit_every: int = 12,
        warmup_rows: int = 320,
    ) -> None:
        self.num_arms = num_arms
        self.feature_dim = feature_dim
        self.seed = seed
        self.rolling_window = rolling_window
        self.refit_every = refit_every
        self.warmup_rows = warmup_rows
        self._boosters: list[Any | None] = [None] * num_arms
        self._X: list[np.ndarray] = []
        self._a: list[np.ndarray] = []
        self._r: list[np.ndarray] = []
        self._rows = 0
        self._fitted_once = False
        self._steps_since_fit = 0
        self._pulls = np.zeros(num_arms, dtype=np.int64)
        self._step = 0
        p = feature_dim + 1
        self._eye = np.eye(p, dtype=np.float64)
        self._eye[-1, -1] = 1e-6
        self._lam = np.array([self._eye.copy() for _ in range(num_arms)])
        self._b = np.zeros((num_arms, p), dtype=np.float64)
        self._theta = np.zeros((num_arms, p), dtype=np.float64)
        self._f_n = 0
        self._f_mean = np.zeros(feature_dim, dtype=np.float64)
        self._f_m2 = np.ones(feature_dim, dtype=np.float64)

    def _phi(self, X: np.ndarray, update: bool) -> np.ndarray:
        if update and X.shape[0] > 0:
            m = X.shape[0]
            bm = np.mean(X, axis=0)
            bm2 = np.sum((X - bm[None, :]) ** 2, axis=0)
            if self._f_n == 0:
                self._f_mean = bm
                self._f_m2 = np.maximum(bm2, 1.0)
                self._f_n = m
            else:
                nn = self._f_n + m
                d = bm - self._f_mean
                self._f_mean = self._f_mean + d * (m / nn)
                self._f_m2 = self._f_m2 + bm2 + (d**2) * (self._f_n * m / nn)
                self._f_n = nn
        scale = np.maximum(np.sqrt(self._f_m2 / max(self._f_n, 1)), 1e-2)
        xs = np.clip((X - self._f_mean) / scale, -8.0, 8.0)
        return np.hstack([xs, np.ones((X.shape[0], 1), dtype=np.float64)])

    def select_actions(self, X: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        self._step += 1
        phi = self._phi(X, update=True)
        preds = phi @ self._theta.T
        if self._fitted_once:
            for a, booster in enumerate(self._boosters):
                if booster is not None:
                    preds[:, a] = np.asarray(booster.predict(X), dtype=np.float64)
        masked = np.where(valid_mask, preds, -np.inf)
        actions = np.argmax(masked, axis=1).astype(np.int64)
        unpulled = np.flatnonzero(self._pulls < 5)
        if unpulled.size > 0:
            for i in range(n):
                vu = [int(a) for a in unpulled if valid_mask[i, int(a)]]
                if vu:
                    actions[i] = vu[(i + self._step) % len(vu)]
        for a in range(self.num_arms):
            self._pulls[a] += int(np.sum(actions == a))
        return actions

    def update(self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray) -> None:
        phi = self._phi(X, update=False)
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                pa = phi[m]
                self._lam[a] += pa.T @ pa
                self._b[a] += pa.T @ rewards[m]
                self._theta[a] = np.linalg.solve(self._lam[a], self._b[a])

        self._X.append(X)
        self._a.append(actions)
        self._r.append(rewards)
        self._rows += X.shape[0]
        self._steps_since_fit += 1

        if self.rolling_window is None and self._fitted_once:
            return
        if self._rows < self.warmup_rows:
            return
        if self._fitted_once and self._steps_since_fit < self.refit_every:
            return

        X_all = np.vstack(self._X)
        a_all = np.concatenate(self._a)
        r_all = np.concatenate(self._r)
        if self.rolling_window is not None and X_all.shape[0] > self.rolling_window:
            X_all = X_all[-self.rolling_window :]
            a_all = a_all[-self.rolling_window :]
            r_all = r_all[-self.rolling_window :]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for a in range(self.num_arms):
                m = a_all == a
                n_a = int(np.sum(m))
                if n_a < 25 or float(np.var(r_all[m])) <= 1e-10:
                    self._boosters[a] = None
                    continue
                clf = LGBMRegressor(
                    n_estimators=50,
                    num_leaves=7,
                    max_depth=4,
                    learning_rate=0.06,
                    min_child_samples=max(12, min(25, n_a // 8)),
                    subsample=0.85,
                    colsample_bytree=0.9,
                    reg_lambda=5.0,
                    random_state=self.seed + a,
                    n_jobs=1,
                    verbose=-1,
                )
                clf.fit(X_all[m], r_all[m])
                self._boosters[a] = clf.booster_
        self._fitted_once = True
        self._steps_since_fit = 0


class _GuardedDLinUCB(DLinUCBBaseline):
    """Fair online linear D-LinUCB enforcing hard business guardrails with innovation-std UCB."""

    def __init__(
        self,
        num_arms: int,
        feature_dim: int,
        seed: int = 0,
        gamma: float = 0.992,
        alpha: float = 0.12,
        prior: CrossMerchantPrior | None = None,
    ) -> None:
        super().__init__(num_arms, feature_dim, seed=seed, gamma=gamma, alpha=alpha)
        p = self.feature_dim + 1
        self._has_prior = prior is not None
        self._V_prior = np.array([np.eye(p, dtype=np.float64) * self.l2 for _ in range(num_arms)])
        self._b_prior = np.zeros((num_arms, p), dtype=np.float64)
        if prior is not None and prior.feature_n > 0:
            n0 = min(int(prior.feature_n), 50)
            peer_var = np.maximum(
                np.asarray(prior.feature_m2, dtype=np.float64) / max(int(prior.feature_n), 1), 1e-8
            )
            self._n_seen = n0
            self._f_mean = np.asarray(prior.feature_mean, dtype=np.float64).copy()
            self._f_m2 = np.maximum(peer_var * n0, 1e-4)
            for a in range(num_arms):
                p_mat = 0.5 * (prior.prior_precision[a] + prior.prior_precision[a].T)
                self._V_prior[a] = self._V_prior[a] + p_mat
                self._b_prior[a] = p_mat @ prior.prior_theta[a]
                self._V[a] = self._V_prior[a].copy()
                self._V_tilde[a] = self._V_prior[a].copy()
                self._b[a] = self._b_prior[a].copy()
            self._sigma2_ema = max(float(prior.residual_sigma2), 1e-8)
            self._sigma2_init = True
        else:
            self._sigma2_ema = 1.0
            self._sigma2_init = False
        self._pulls = np.zeros(num_arms, dtype=np.int64)
        self._step = 0

    def select_guarded(self, X: np.ndarray, valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._step += 1
        phi = self._standardize(X, update_stats=True)
        n = phi.shape[0]
        scale = float(np.sqrt(max(self._sigma2_ema, 1e-8))) if self._sigma2_init else 1.0
        ucb = np.empty((n, self.num_arms), dtype=np.float64)
        for a in range(self.num_arms):
            V_inv = np.linalg.inv(self._V[a])
            theta = V_inv @ self._b[a]
            cov = V_inv @ self._V_tilde[a] @ V_inv
            width = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", phi, cov, phi), 1e-12))
            ucb[:, a] = phi @ theta + self.alpha * scale * width
        masked = np.where(valid_mask, ucb, -np.inf)
        actions = np.argmax(masked, axis=1).astype(np.int64)
        if not self._has_prior:
            unpulled = np.flatnonzero(self._pulls < 5)
            if unpulled.size > 0:
                for i in range(n):
                    vu = [int(a) for a in unpulled if valid_mask[i, int(a)]]
                    if vu:
                        actions[i] = vu[(i + self._step) % len(vu)]
        for a in range(self.num_arms):
            self._pulls[a] += int(np.sum(actions == a))
        return actions, np.ones(n, dtype=np.float64)

    def update(
        self, X: np.ndarray, actions: np.ndarray, rewards: np.ndarray, propensities: np.ndarray
    ) -> None:
        phi = self._standardize(X, update_stats=False)
        n = phi.shape[0]
        if n == 0:
            return
        preds = np.empty(n, dtype=np.float64)
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                theta = np.linalg.solve(self._V[a], self._b[a])
                preds[m] = phi[m] @ theta
        mse = float(np.mean((rewards - preds) ** 2))
        if not self._sigma2_init:
            self._sigma2_ema = max(mse, 1e-8)
            self._sigma2_init = True
        else:
            rho = float(2.0 ** (-n / 200.0))
            self._sigma2_ema = max(rho * self._sigma2_ema + (1.0 - rho) * mse, 1e-8)
        if not self._has_prior:
            super().update(X, actions, rewards, propensities)
            return
        g = self.gamma
        g2 = g * g
        exps = np.arange(n - 1, -1, -1, dtype=np.float64)
        w1 = np.power(g, exps)
        w2 = np.power(g2, exps)
        gn = float(g**n)
        g2n = float(g2**n)
        self._V = gn * self._V + (1.0 - gn) * self._V_prior
        self._V_tilde = g2n * self._V_tilde + (1.0 - g2n) * self._V_prior
        self._b = gn * self._b + (1.0 - gn) * self._b_prior
        for a in range(self.num_arms):
            m = actions == a
            if np.any(m):
                pa = phi[m]
                self._V[a] += (pa.T * w1[m][None, :]) @ pa
                self._V_tilde[a] += (pa.T * w2[m][None, :]) @ pa
                self._b[a] += (pa.T * (w1[m] * rewards[m])[None, :]).sum(axis=1)


def _compute_peak_recovery(batch_regrets: list[float], peak_flags: list[bool]) -> float | None:
    peak_starts = [
        i for i in range(5, len(peak_flags)) if peak_flags[i] and not peak_flags[i - 1]
    ]
    if not peak_starts:
        return None
    recs: list[float] = []
    for st in peak_starts:
        pre = float(np.mean(batch_regrets[max(1, st - 10) : st]))
        thresh = max(pre * 1.25, pre + 0.5)
        horizon = min(15, len(batch_regrets) - st)
        rec = float(horizon)
        for off in range(horizon):
            if batch_regrets[st + off] <= thresh:
                rec = float(off)
                break
        recs.append(rec)
    return float(np.mean(recs))


def _eval_theseus_prod(
    bench: CommerceBenchmark,
    cfg: ProdConfig,
    method_name: str,
    seed: int,
    collect_explanations: bool = False,
    eval_start_batch: int = 1,
) -> tuple[ProdRunResult, list[DecisionExplanation], np.ndarray, dict[str, Any] | None]:
    engine = TheseusProdEngine(cfg, constraint_filter=bench.guardrail_mask_fn)
    pending: list[tuple[int, ProdDecisionBatch, np.ndarray]] = []

    total_val = 0.0
    total_reg = 0.0
    total_rows = 0
    violations = 0
    hot_ms: list[float] = []
    g_vals: list[float] = []
    peak_legit = 0
    peak_false_declines = 0
    total_fraud = 0
    missed_fraud = 0.0
    sample_exps: list[DecisionExplanation] = []
    batch_vals: list[float] = []
    batch_regs: list[float] = []
    peak_flags: list[bool] = []

    for step_idx, b in enumerate(bench.batches):
        want_exp = collect_explanations and (
            step_idx in (len(bench.batches) // 2, len(bench.batches) - 5)
        )
        pkt = engine.select_actions(
            b.X,
            t_decision=step_idx,
            explain=want_exp,
            baseline_actions=b.static_rule_actions if cfg.holdout_frac > 0.0 else None,
        )
        if want_exp and pkt.explanations:
            sample_exps.extend(pkt.explanations[:2])

        idx = np.arange(b.batch_size)
        violations += int(np.sum(~b.valid_mask[idx, pkt.actions]))
        exp_chosen = b.expected_rewards[idx, pkt.actions]
        realized = b.realized_rewards[idx, pkt.actions]
        b_val = float(np.sum(exp_chosen))
        b_reg = float(np.mean(b.optimal_rewards - exp_chosen))
        batch_vals.append(b_val)
        batch_regs.append(b_reg)
        peak_flags.append(b.is_peak_event)

        if step_idx >= eval_start_batch:
            total_val += b_val
            total_reg += float(np.sum(b.optimal_rewards - exp_chosen))
            total_rows += b.batch_size
            hot_ms.append(pkt.hot_ms)
            g_vals.append(pkt.delay_confidence)
            if b.is_legitimate is not None and b.decline_arm_idx is not None:
                is_fraud = ~b.is_legitimate
                total_fraud += int(np.sum(is_fraud))
                if b.fraud_slip_probs is not None:
                    slip_arr = np.asarray(b.fraud_slip_probs, dtype=np.float64)
                    missed_fraud += float(np.sum(slip_arr[pkt.actions[is_fraud]]))
                else:
                    missed_fraud += float(np.sum(is_fraud & (pkt.actions != b.decline_arm_idx)))
                if b.is_peak_event:
                    peak_legit += int(np.sum(b.is_legitimate))
                    peak_false_declines += int(
                        np.sum(b.is_legitimate & (pkt.actions == b.decline_arm_idx))
                    )

        if bench.delay_batches <= 0:
            engine.observe_feedback(pkt, realized)
        else:
            pending.append((step_idx + bench.delay_batches, pkt, realized))
            due: list[tuple[ProdDecisionBatch, np.ndarray]] = []
            while pending and pending[0][0] <= step_idx:
                _, pm, rm = pending.pop(0)
                due.append((pm, rm))
            if due:
                engine.observe_feedback_batch(due)

    if pending:
        engine.observe_feedback_batch([(pm, rm) for _, pm, rm in pending])
        pending.clear()
    engine.flush_pending()
    peak_fdr = (peak_false_declines / peak_legit) if peak_legit > 0 else None
    cb_rate = (missed_fraud / total_fraud) if total_fraud > 0 else None
    inc_dict = engine.incrementality_proof().to_dict() if cfg.holdout_frac > 0.0 else None
    return (
        ProdRunResult(
            method=method_name,
            benchmark=bench.name,
            seed=seed,
            total_value=total_val,
            mean_regret=total_reg / max(total_rows, 1),
            peak_fdr=peak_fdr,
            chargeback_rate=cb_rate,
            peak_recovery_batches=_compute_peak_recovery(
                batch_regs[eval_start_batch:], peak_flags[eval_start_batch:]
            ),
            guardrail_violations=violations,
            mean_hot_ms=float(np.mean(hot_ms)) if hot_ms else 0.0,
            mean_delay_confidence=float(np.mean(g_vals)) if g_vals else 0.0,
        ),
        sample_exps,
        np.asarray(batch_vals[eval_start_batch:], dtype=np.float64),
        inc_dict,
    )


def _eval_smb_baseline(
    bench: CommerceBenchmark,
    method: str,
    seed: int,
    prior: CrossMerchantPrior | None = None,
    params: dict[str, Any] | None = None,
    eval_start_batch: int = 1,
) -> tuple[ProdRunResult, np.ndarray]:
    d = bench.batches[0].X.shape[1]
    hp = params or {}
    lgbm_bl: _GuardedOfflineLGBM | None = None
    dlin_bl: _GuardedDLinUCB | None = None
    sota_bl: (
        VWSquareCBBaseline
        | DRLearnerUpliftBaseline
        | DiscountedLinTSBaseline
        | DelayAdjustedDLinUCBBaseline
        | None
    ) = None

    if method == "StaticOfflineLGBM":
        lgbm_bl = _GuardedOfflineLGBM(bench.num_arms, d, seed=seed, rolling_window=None)
    elif method == "RollingLGBM":
        lgbm_bl = _GuardedOfflineLGBM(
            bench.num_arms,
            d,
            seed=seed,
            rolling_window=int(hp.get("rolling_window", 2400)),
            refit_every=int(hp.get("refit_every", 12)),
        )
    elif method == "OnlineDLinUCB":
        dlin_bl = _GuardedDLinUCB(
            bench.num_arms,
            d,
            seed=seed,
            gamma=float(hp.get("gamma", 0.992)),
            alpha=float(hp.get("alpha", 0.12)),
        )
    elif method == "OnlineDLinUCB-Hierarchical":
        dlin_bl = _GuardedDLinUCB(
            bench.num_arms,
            d,
            seed=seed,
            gamma=float(hp.get("gamma", 0.992)),
            alpha=float(hp.get("alpha", 0.12)),
            prior=prior,
        )
    elif method == "DelayAdjDLinUCB":
        sota_bl = DelayAdjustedDLinUCBBaseline(
            bench.num_arms,
            d,
            seed=seed,
            gamma=float(hp.get("gamma", 0.992)),
            alpha=float(hp.get("alpha", 0.15)),
        )
    elif method == "VWSquareCB":
        sota_bl = VWSquareCBBaseline(
            bench.num_arms,
            d,
            seed=seed,
            gamma_scale=float(hp.get("gamma_scale", 12.0)),
            learning_rate=float(hp.get("learning_rate", 0.2)),
        )
    elif method == "DRLearnerLGBM":
        sota_bl = DRLearnerUpliftBaseline(
            bench.num_arms,
            d,
            seed=seed,
            rolling_window=int(hp.get("rolling_window", 2400)),
            refit_every=12,
            explore_eps=float(hp.get("explore_eps", 0.05)),
        )
    elif method == "dLinTS":
        sota_bl = DiscountedLinTSBaseline(
            bench.num_arms,
            d,
            seed=seed,
            gamma=float(hp.get("gamma", 0.992)),
            v_scale=float(hp.get("v_scale", 0.15)),
        )

    pending: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    total_val = 0.0
    total_reg = 0.0
    total_rows = 0
    violations = 0
    peak_legit = 0
    peak_false_declines = 0
    total_fraud = 0
    missed_fraud = 0.0
    hot_ms: list[float] = []
    batch_vals: list[float] = []
    batch_regs: list[float] = []
    peak_flags: list[bool] = []

    for step_idx, b in enumerate(bench.batches):
        t0 = time.perf_counter()
        if method == "StaticRules":
            actions = b.static_rule_actions
            props = np.ones(b.batch_size, dtype=np.float64)
        elif lgbm_bl is not None:
            actions = lgbm_bl.select_actions(b.X, b.valid_mask)
            props = np.ones(b.batch_size, dtype=np.float64)
        elif dlin_bl is not None:
            actions, props = dlin_bl.select_guarded(b.X, b.valid_mask)
        else:
            assert sota_bl is not None
            actions, props = sota_bl.select_actions(b.X, valid_mask=b.valid_mask)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        idx = np.arange(b.batch_size)
        violations += int(np.sum(~b.valid_mask[idx, actions]))
        exp_chosen = b.expected_rewards[idx, actions]
        realized = b.realized_rewards[idx, actions]
        b_val = float(np.sum(exp_chosen))
        batch_vals.append(b_val)
        batch_regs.append(float(np.mean(b.optimal_rewards - exp_chosen)))
        peak_flags.append(b.is_peak_event)

        if step_idx >= eval_start_batch:
            total_val += b_val
            total_reg += float(np.sum(b.optimal_rewards - exp_chosen))
            total_rows += b.batch_size
            hot_ms.append(elapsed_ms)
            if b.is_legitimate is not None and b.decline_arm_idx is not None:
                is_fraud = ~b.is_legitimate
                total_fraud += int(np.sum(is_fraud))
                if b.fraud_slip_probs is not None:
                    slip_arr = np.asarray(b.fraud_slip_probs, dtype=np.float64)
                    missed_fraud += float(np.sum(slip_arr[actions[is_fraud]]))
                else:
                    missed_fraud += float(np.sum(is_fraud & (actions != b.decline_arm_idx)))
                if b.is_peak_event:
                    peak_legit += int(np.sum(b.is_legitimate))
                    peak_false_declines += int(
                        np.sum(b.is_legitimate & (actions == b.decline_arm_idx))
                    )

        if method != "StaticRules":
            if bench.delay_batches <= 0:
                if lgbm_bl is not None:
                    lgbm_bl.update(b.X, actions, realized)
                elif dlin_bl is not None:
                    dlin_bl.update(b.X, actions, realized, props)
                elif isinstance(sota_bl, VWSquareCBBaseline):
                    sota_bl.update(b.X, actions, realized, props, valid_mask=b.valid_mask)
                elif sota_bl is not None:
                    sota_bl.update(b.X, actions, realized, props)
            else:
                pending.append(
                    (step_idx + bench.delay_batches, b.X, actions, realized, props, b.valid_mask)
                )
                while pending and pending[0][0] <= step_idx:
                    _, xm, am, rm, pm, vm = pending.pop(0)
                    if lgbm_bl is not None:
                        lgbm_bl.update(xm, am, rm)
                    elif dlin_bl is not None:
                        dlin_bl.update(xm, am, rm, pm)
                    elif isinstance(sota_bl, VWSquareCBBaseline):
                        sota_bl.update(xm, am, rm, pm, valid_mask=vm)
                    elif sota_bl is not None:
                        sota_bl.update(xm, am, rm, pm)

    peak_fdr = (peak_false_declines / peak_legit) if peak_legit > 0 else None
    cb_rate = (missed_fraud / total_fraud) if total_fraud > 0 else None
    return (
        ProdRunResult(
            method=method,
            benchmark=bench.name,
            seed=seed,
            total_value=total_val,
            mean_regret=total_reg / max(total_rows, 1),
            peak_fdr=peak_fdr,
            chargeback_rate=cb_rate,
            peak_recovery_batches=_compute_peak_recovery(
                batch_regs[eval_start_batch:], peak_flags[eval_start_batch:]
            ),
            guardrail_violations=violations,
            mean_hot_ms=float(np.mean(hot_ms)) if hot_ms else 0.0,
            mean_delay_confidence=0.0,
        ),
        np.asarray(batch_vals[eval_start_batch:], dtype=np.float64),
    )


def _compute_offline_switch_dr_check(
    bench: CommerceBenchmark, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cfg = ProdConfig(
        num_arms=bench.num_arms,
        feature_names=bench.feature_names,
        arm_names=bench.arm_names,
        seed=seed,
    )
    eng = TheseusProdEngine(cfg, constraint_filter=bench.guardrail_mask_fn)
    pending: list[tuple[int, ProdDecisionBatch, np.ndarray]] = []
    rng = np.random.default_rng(seed + 777)
    pi_eval_list: list[np.ndarray] = []
    q_hat_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    rew_list: list[np.ndarray] = []
    prop_list: list[np.ndarray] = []

    for step_idx, b in enumerate(bench.batches):
        pkt = eng.select_actions(b.X, t_decision=step_idx)
        n = b.batch_size
        pi_e = np.zeros((n, bench.num_arms), dtype=np.float64)
        pi_e[np.arange(n), pkt.actions] = 1.0
        valid_f = b.valid_mask.astype(np.float64)
        unif_v = valid_f / np.maximum(np.sum(valid_f, axis=1, keepdims=True), 1.0)
        pi_rules = np.zeros((n, bench.num_arms), dtype=np.float64)
        pi_rules[np.arange(n), b.static_rule_actions] = 1.0
        pi_log = 0.90 * pi_rules + 0.10 * unif_v
        cdf = np.cumsum(pi_log, axis=1)
        cdf[:, -1] = 1.0
        u = rng.uniform(0.0, 1.0, size=(n, 1))
        a_log = np.argmax(cdf >= u, axis=1).astype(np.int64)
        idx = np.arange(n)
        r_log = b.realized_rewards[idx, a_log]
        p_log = pi_log[idx, a_log]
        if step_idx >= 10:
            pi_eval_list.append(pi_e)
            q_hat_list.append(pkt.pred_full)
            act_list.append(a_log)
            rew_list.append(r_log)
            prop_list.append(p_log)
        realized = b.realized_rewards[idx, pkt.actions]
        if bench.delay_batches <= 0:
            eng.observe_feedback(pkt, realized)
        else:
            pending.append((step_idx + bench.delay_batches, pkt, realized))
            due: list[tuple[ProdDecisionBatch, np.ndarray]] = []
            while pending and pending[0][0] <= step_idx:
                _, pm, rm = pending.pop(0)
                due.append((pm, rm))
            if due:
                eng.observe_feedback_batch(due)
    eng.flush_pending()

    return (
        np.vstack(pi_eval_list),
        np.vstack(q_hat_list),
        np.concatenate(act_list),
        np.concatenate(rew_list),
        np.concatenate(prop_list),
    )


def _tune_zozo_baselines_prefix(
    zozo: LoggedBanditOPEBenchmark,
    seed: int = 0,
    delay_batches: int = 0,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Strictly causal prefix IPS hyperparameter tuning for ZOZO competitors at matched delay."""
    n_batches = len(zozo.batches)
    n_dev = min(max(20, n_batches // 5), 120, max(n_batches // 2, 1))
    dev_batches = zozo.batches[:n_dev]
    dev_warm = min(5, max(n_dev // 3, 1))
    d = dev_batches[0].X.shape[1]
    k = zozo.num_arms

    def _score(
        mk_fn: Any,
        is_dlin: bool = False,
        is_vw: bool = False,
        is_delay: bool = False,
    ) -> float:
        bl = mk_fn()
        pi_l: list[np.ndarray] = []
        a_l: list[np.ndarray] = []
        r_l: list[np.ndarray] = []
        p_l: list[np.ndarray] = []
        pending: list[
            tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        for s_i, b in enumerate(dev_batches):
            n = b.batch_size
            idx = np.arange(n)
            acts = (
                bl.select_guarded(b.X, b.valid_mask)[0]
                if is_dlin
                else bl.select_actions(b.X, valid_mask=b.valid_mask)[0]
            )
            if is_delay and delay_batches > 0:
                bl.replace_last_pending(b.X, b.logged_actions)
            if s_i >= dev_warm:
                pm = np.zeros((n, k), dtype=np.float64)
                pm[idx, acts] = 1.0
                pi_l.append(pm)
                a_l.append(b.logged_actions)
                r_l.append(b.logged_rewards)
                p_l.append(b.logged_propensities)
            if delay_batches <= 0:
                if is_vw:
                    bl.update(
                        b.X,
                        b.logged_actions,
                        b.logged_rewards,
                        b.logged_propensities,
                        valid_mask=b.valid_mask,
                    )
                else:
                    bl.update(b.X, b.logged_actions, b.logged_rewards, b.logged_propensities)
            else:
                pending.append(
                    (
                        s_i + delay_batches,
                        b.X,
                        b.logged_actions,
                        b.logged_rewards,
                        b.logged_propensities,
                        b.valid_mask,
                    )
                )
                while pending and pending[0][0] <= s_i:
                    _, xm, am, rm, pm_prop, vm = pending.pop(0)
                    if is_vw:
                        bl.update(xm, am, rm, pm_prop, valid_mask=vm)
                    else:
                        bl.update(xm, am, rm, pm_prop)
        if not pi_l:
            return 0.0
        return float(
            ips_estimate(
                np.vstack(pi_l), np.concatenate(a_l), np.concatenate(r_l), np.concatenate(p_l)
            ).value
        )

    best: dict[str, dict[str, Any]] = {}
    best["OnlineDLinUCB"] = max(
        [{"gamma": g, "alpha": a} for g in (0.995, 0.998, 0.9995) for a in (0.08, 0.12, 0.25)],
        key=lambda c: _score(lambda c=c: _GuardedDLinUCB(k, d, seed=seed, **c), is_dlin=True),
    )
    best["DelayAdjDLinUCB"] = max(
        [{"gamma": g, "alpha": a} for g in (0.995, 0.998, 0.9995) for a in (0.08, 0.15, 0.25)],
        key=lambda c: _score(
            lambda c=c: DelayAdjustedDLinUCBBaseline(k, d, seed=seed, **c), is_delay=True
        ),
    )
    best["dLinTS"] = max(
        [{"gamma": g, "v_scale": v} for g in (0.995, 0.998, 0.9995) for v in (0.10, 0.15, 0.25)],
        key=lambda c: _score(lambda c=c: DiscountedLinTSBaseline(k, d, seed=seed, **c)),
    )
    best["VWSquareCB"] = max(
        [{"gamma_scale": gs, "learning_rate": lr} for gs, lr in ((12.0, 0.2), (25.0, 0.35), (50.0, 0.5))],
        key=lambda c: _score(lambda c=c: VWSquareCBBaseline(k, d, seed=seed, **c), is_vw=True),
    )
    return best, n_dev


def evaluate_zozo_open_bandit_ope(
    zozo: LoggedBanditOPEBenchmark,
    seed: int = 0,
    delay_batches: int = 0,
    tuned: dict[str, dict[str, Any]] | None = None,
    eval_start_idx: int | None = None,
) -> dict[str, dict[str, float]]:
    """P4: Real-click sequential OPE evaluation on ZOZOTOWN Open Bandit (Switch-DR / DR / IPS).

    Uses 100% REAL logged clicks & exact logging propensities — zero synthetic reward model!
    Strictly excludes the causal baseline tuning prefix (`zozo.batches[:n_dev]`) from evaluated
    OPE metrics, tunes baselines at the matching `delay_batches`, aligns delayed pending state on
    actual `logged_actions`, and computes paired DR differences & SEs.
    """
    from scipy.special import erfc

    d = zozo.batches[0].X.shape[1]
    k = zozo.num_arms
    warmup = 5 if zozo.batches[0].batch_size >= 1000 else 10
    if tuned is None:
        hp, n_dev = _tune_zozo_baselines_prefix(zozo, seed=seed, delay_batches=delay_batches)
    else:
        hp = tuned
        n_dev = (
            eval_start_idx
            if eval_start_idx is not None
            else min(max(20, len(zozo.batches) // 5), 120, max(len(zozo.batches) // 2, 1))
        )
    eval_start = max(warmup, eval_start_idx if eval_start_idx is not None else n_dev)
    if eval_start >= len(zozo.batches):
        eval_start = min(warmup, max(len(zozo.batches) - 1, 0))

    th_eng = TheseusProdEngine(
        ProdConfig(
            num_arms=k,
            feature_names=zozo.feature_names,
            arm_names=zozo.arm_names,
            seed=seed,
        ),
        constraint_filter=zozo.guardrail_mask_fn,
    )
    q_ref_eng = TheseusProdEngine(
        ProdConfig(num_arms=k, backbone_type="ridge", seed=seed),
        constraint_filter=zozo.guardrail_mask_fn,
    )
    bl_dlin = _GuardedDLinUCB(k, d, seed=seed, **hp["OnlineDLinUCB"])
    bl_delay = DelayAdjustedDLinUCBBaseline(k, d, seed=seed, **hp["DelayAdjDLinUCB"])
    bl_ts = DiscountedLinTSBaseline(k, d, seed=seed, **hp["dLinTS"])
    bl_vw = VWSquareCBBaseline(k, d, seed=seed, **hp["VWSquareCB"])

    pi_map: dict[str, list[np.ndarray]] = {
        "TheseusProd": [],
        "DelayAdjDLinUCB": [],
        "OnlineDLinUCB": [],
        "dLinTS": [],
        "VWSquareCB": [],
        "UniformLogging": [],
    }
    q_ref_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    rew_list: list[np.ndarray] = []
    prop_list: list[np.ndarray] = []
    th_hot: list[float] = []
    pending_bl: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for step_idx, b in enumerate(zozo.batches):
        n = b.batch_size
        idx = np.arange(n)
        pkt_ref = q_ref_eng.select_actions(b.X, t_decision=step_idx, valid_mask=b.valid_mask)
        pkt = th_eng.select_actions(b.X, t_decision=step_idx, valid_mask=b.valid_mask)
        a_da, _ = bl_delay.select_actions(b.X, valid_mask=b.valid_mask)
        if delay_batches > 0:
            bl_delay.replace_last_pending(b.X, b.logged_actions)
        a_dl, _ = bl_dlin.select_guarded(b.X, b.valid_mask)
        a_ts, _ = bl_ts.select_actions(b.X, valid_mask=b.valid_mask)
        a_vw, _ = bl_vw.select_actions(b.X, valid_mask=b.valid_mask)

        if step_idx >= eval_start:
            th_hot.append(pkt.hot_ms)
            for name, acts in [
                ("TheseusProd", pkt.actions),
                ("DelayAdjDLinUCB", a_da),
                ("OnlineDLinUCB", a_dl),
                ("dLinTS", a_ts),
                ("VWSquareCB", a_vw),
            ]:
                pi_m = np.zeros((n, k), dtype=np.float64)
                pi_m[idx, acts] = 1.0
                pi_map[name].append(pi_m)
            pi_map["UniformLogging"].append(np.full((n, k), 1.0 / k, dtype=np.float64))
            q_ref_list.append(pkt_ref.pred_full)
            act_list.append(b.logged_actions)
            rew_list.append(b.logged_rewards)
            prop_list.append(b.logged_propensities)

        if delay_batches <= 0:
            th_eng.observe_logged_feedback(pkt, b.logged_actions, b.logged_rewards)
            q_ref_eng.observe_logged_feedback(pkt_ref, b.logged_actions, b.logged_rewards)
            bl_delay.update(b.X, b.logged_actions, b.logged_rewards, b.logged_propensities)
            bl_dlin.update(b.X, b.logged_actions, b.logged_rewards, b.logged_propensities)
            bl_ts.update(b.X, b.logged_actions, b.logged_rewards, b.logged_propensities)
            bl_vw.update(b.X, b.logged_actions, b.logged_rewards, b.logged_propensities, valid_mask=b.valid_mask)
        else:
            th_eng.queue_logged_feedback(pkt, b.logged_actions, b.logged_rewards)
            q_ref_eng.queue_logged_feedback(pkt_ref, b.logged_actions, b.logged_rewards)
            pending_bl.append(
                (step_idx + delay_batches, b.X, b.logged_actions, b.logged_rewards, b.logged_propensities, b.valid_mask)
            )
            if step_idx >= delay_batches:
                th_eng.ingest_ready(max_t=step_idx - delay_batches)
                q_ref_eng.ingest_ready(max_t=step_idx - delay_batches)
            while pending_bl and pending_bl[0][0] <= step_idx:
                _, xm, am, rm, pm, vm = pending_bl.pop(0)
                bl_delay.update(xm, am, rm, pm)
                bl_dlin.update(xm, am, rm, pm)
                bl_ts.update(xm, am, rm, pm)
                bl_vw.update(xm, am, rm, pm, valid_mask=vm)

    q_hat = np.vstack(q_ref_list)
    a_log = np.concatenate(act_list)
    r_log = np.concatenate(rew_list)
    p_log = np.concatenate(prop_list)
    n_eval = int(a_log.shape[0])
    row_idx = np.arange(n_eval)

    def _dr_vec(pi_eval: np.ndarray) -> np.ndarray:
        direct = np.sum(pi_eval * q_hat, axis=1)
        pi_chosen = pi_eval[row_idx, a_log]
        w = np.where(pi_chosen > 0.0, pi_chosen / np.maximum(p_log, 1e-6), 0.0)
        return direct + w * (r_log - q_hat[row_idx, a_log])

    dr_vecs = {name: _dr_vec(np.vstack(pi_blocks)) for name, pi_blocks in pi_map.items()}
    uni_vec = dr_vecs["UniformLogging"]
    th_vec = dr_vecs["TheseusProd"]

    out: dict[str, dict[str, float]] = {}
    print(
        f"\n=== Prod P4 Real-Click OPE Benchmark: {zozo.name} "
        f"(eval_rows={n_eval:,}/{zozo.total_rows:,}, post_prefix={eval_start}, tau={delay_batches}, raw CTR={100*zozo.logging_ctr:.3f}%) ==="
    )
    for name, pi_blocks in pi_map.items():
        pi_eval = np.vstack(pi_blocks)
        sdr_res = switch_dr_estimate(pi_eval, q_hat, a_log, r_log, p_log)
        dr_res = dr_estimate(pi_eval, q_hat, a_log, r_log, p_log)
        ips_res = ips_estimate(pi_eval, a_log, r_log, p_log)

        diff_u = dr_vecs[name] - uni_vec
        mean_du = float(np.mean(diff_u))
        se_du = float(np.std(diff_u, ddof=1) / np.sqrt(max(n_eval, 1))) if n_eval > 1 else 0.0
        p_du = float(erfc(abs(mean_du / max(se_du, 1e-12)) / np.sqrt(2.0))) if se_du > 0.0 else 1.0

        diff_th = th_vec - dr_vecs[name]
        mean_dth = float(np.mean(diff_th))
        se_dth = float(np.std(diff_th, ddof=1) / np.sqrt(max(n_eval, 1))) if n_eval > 1 else 0.0
        p_dth = float(erfc(abs(mean_dth / max(se_dth, 1e-12)) / np.sqrt(2.0))) if se_dth > 0.0 else 1.0

        out[name] = {
            "switch_dr_ctr": float(sdr_res.value),
            "switch_dr_se": float(sdr_res.se),
            "switch_fraction": float(sdr_res.switch_fraction),
            "dr_ctr": float(dr_res.value),
            "ips_ctr": float(ips_res.value),
            "dr_diff_vs_uniform": mean_du,
            "dr_paired_se_vs_uniform": se_du,
            "dr_p_vs_uniform": p_du,
            "dr_diff_vs_theseus": mean_dth,
            "dr_paired_se_vs_theseus": se_dth,
            "dr_p_vs_theseus": p_dth,
            "eval_rows": float(n_eval),
            "mean_hot_ms": float(np.mean(th_hot)) if name == "TheseusProd" else 0.0,
        }
        print(
            f"  {name:<16} | DR={100*dr_res.value:.3f}% (+-{100*sdr_res.se:.3f}%) "
            f"| dUniform={100*mean_du:+.3f}% (+-{100*se_du:.3f}%, p={p_du:.3g}) "
            f"| IPS={100*ips_res.value:.3f}%"
        )
    return out


def _make_commerce_benchmark(b_key: str, seed: int) -> CommerceBenchmark:
    if b_key == "shopify_margin_offers":
        return generate_shopify_offer_benchmark(seed=seed)
    if b_key == "stripe_payment_risk_retry":
        return generate_stripe_payment_benchmark(seed=seed)
    if b_key == "uci_online_retail_ii":
        return load_uci_online_retail_benchmark(seed=seed)
    if b_key == "uci_online_shoppers":
        return load_uci_online_shoppers_benchmark(seed=seed)
    if b_key == "uci_credit_default":
        return load_uci_credit_default_benchmark(seed=seed)
    if b_key == "smb_low_volume_stress":
        return generate_smb_low_volume_stress_benchmark(seed=seed)
    if b_key == "ad_creative_landing_routing":
        return generate_ad_creative_landing_routing_benchmark(seed=seed)
    raise ValueError(f"Unknown prod benchmark: {b_key}")


def _tune_prod_baselines_dev(b_key: str) -> tuple[dict[str, dict[str, Any]], int]:
    """Strictly causal baseline dev tuning (zero future/seed leakage):
    - Real chronological streams (`uci_*`): tune ONLY on the first 20% chronological prefix,
      and return `eval_start_batch = n_dev` so reported benchmarks evaluate strictly post-prefix!
    - Synthetic streams: tune strictly on held-out `seed = 100`, so `eval_start_batch = 1`.
    """
    is_real = b_key.startswith("uci_")
    if is_real:
        full_b = _make_commerce_benchmark(b_key, seed=0)
        n_dev = min(max(30, len(full_b.batches) // 5), max(len(full_b.batches) // 2, 1))
        dev_bench = CommerceBenchmark(
            name=full_b.name,
            num_arms=full_b.num_arms,
            feature_names=full_b.feature_names,
            arm_names=full_b.arm_names,
            unit_label=full_b.unit_label,
            batches=full_b.batches[:n_dev],
            delay_batches=full_b.delay_batches,
            guardrail_reason=full_b.guardrail_reason,
            guardrail_mask_fn=full_b.guardrail_mask_fn,
        )
        dev_seed = 0
    else:
        dev_seed = 100
        full_dev = _make_commerce_benchmark(b_key, seed=dev_seed)
        n_dev = min(max(50, len(full_dev.batches) // 2), len(full_dev.batches))
        dev_bench = CommerceBenchmark(
            name=full_dev.name,
            num_arms=full_dev.num_arms,
            feature_names=full_dev.feature_names,
            arm_names=full_dev.arm_names,
            unit_label=full_dev.unit_label,
            batches=full_dev.batches[:n_dev],
            delay_batches=full_dev.delay_batches,
            guardrail_reason=full_dev.guardrail_reason,
            guardrail_mask_fn=full_dev.guardrail_mask_fn,
        )

    grids: dict[str, list[dict[str, Any]]] = {
        "OnlineDLinUCB": [
            {"gamma": g, "alpha": a}
            for g in (0.992, 0.997, 0.999, 0.9998)
            for a in (0.12, 0.25)
        ],
        "DelayAdjDLinUCB": [
            {"gamma": g, "alpha": a}
            for g in (0.992, 0.997, 0.999, 0.9998)
            for a in (0.15, 0.30)
        ],
        "dLinTS": [
            {"gamma": g, "v_scale": v}
            for g in (0.992, 0.997, 0.999, 0.9998)
            for v in (0.10, 0.15, 0.25)
        ],
        "RollingLGBM": [
            {"rolling_window": rw, "refit_every": 12} for rw in (2400, 8000, 15000)
        ],
        "DRLearnerLGBM": [
            {"rolling_window": rw, "explore_eps": eps}
            for rw in (2400, 8000, 15000)
            for eps in (0.01, 0.05)
        ],
        "VWSquareCB": [
            {"gamma_scale": gs, "learning_rate": lr}
            for gs, lr in ((12.0, 0.2), (25.0, 0.35), (50.0, 0.5))
        ],
    }
    best_cfg: dict[str, dict[str, Any]] = {}
    for m_name, cands in grids.items():
        best_val = -np.inf
        best_c = cands[0]
        for c in cands:
            res, _ = _eval_smb_baseline(dev_bench, m_name, seed=dev_seed, params=c)
            if res.total_value > best_val:
                best_val = res.total_value
                best_c = c
        best_cfg[m_name] = dict(best_c)
    return best_cfg, (n_dev if is_real else 1)


def run_prod_suite(
    benchmarks: list[str],
    seeds: int = 3,
    include_ablations: bool = True,
    include_zozo: bool = True,
    full_zozo: bool = False,
    output_json: Path | None = None,
    output_md: Path | None = None,
) -> list[MerchantROISummary]:
    """Execute full `prod` commerce benchmark suite (P1–P8) and emit JSON + pitch Markdown."""
    summaries: list[MerchantROISummary] = []
    all_raw: list[dict[str, Any]] = []

    for b_key in benchmarks:
        n_seeds = (
            min(seeds, 2)
            if b_key in ("uci_online_retail_ii", "uci_credit_default")
            else seeds
        )
        tuned_baselines, eval_start_batch = _tune_prod_baselines_dev(b_key)
        by_method: dict[str, list[ProdRunResult]] = {}
        sample_exps: list[DecisionExplanation] = []
        batch_deltas_vs_rules: list[np.ndarray] = []
        unit_label = "USD"
        b_name = b_key
        ope_payload: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        inc_proof_s0: dict[str, Any] | None = None

        for seed in range(n_seeds):
            bench = _make_commerce_benchmark(b_key, seed=seed)
            unit_label = bench.unit_label
            b_name = bench.name
            if seed == 0:
                ope_payload = _compute_offline_switch_dr_check(bench, seed=0)

            base_cfg = ProdConfig(
                num_arms=bench.num_arms,
                feature_names=bench.feature_names,
                arm_names=bench.arm_names,
                seed=seed,
            )
            prod_variants: dict[str, ProdConfig] = {"TheseusProd": base_cfg}
            if b_key in (
                "shopify_margin_offers",
                "uci_online_shoppers",
                "ad_creative_landing_routing",
            ):
                prod_variants["TheseusProd-Margin"] = ProdConfig.for_bounded_margin(
                    bench.num_arms,
                    feature_names=bench.feature_names,
                    arm_names=bench.arm_names,
                    seed=seed,
                )
            peer_prior: CrossMerchantPrior | None = None
            if b_key == "smb_low_volume_stress":
                peer_prior = build_smb_peer_cohort_prior(exclude_seed=seed)
                prod_variants["TheseusProd-Hierarchical"] = replace(
                    base_cfg, prior=peer_prior, prior_strength=1.0
                )
            if include_ablations:
                prod_variants.update(
                    {
                        "w/o OfflineBackbone": replace(base_cfg, use_offline_backbone=False),
                        "w/o OnlineResidual": replace(base_cfg, use_online_residual=False),
                        "w/o DelayGate": replace(base_cfg, use_delay_gate=False),
                        "w/o WoLF": replace(base_cfg, use_wolf=False),
                        "w/o Firewall": replace(base_cfg, use_firewall=False),
                    }
                )

            th_bvals: np.ndarray | None = None
            for m_name, cfg in prod_variants.items():
                res, exps, bvals, _ = _eval_theseus_prod(
                    bench,
                    cfg,
                    m_name,
                    seed=seed,
                    collect_explanations=(seed == 0 and m_name == "TheseusProd"),
                    eval_start_batch=eval_start_batch,
                )
                by_method.setdefault(m_name, []).append(res)
                all_raw.append(asdict(res))
                if m_name == "TheseusProd":
                    th_bvals = bvals
                if exps:
                    sample_exps.extend(exps)

            # Live 5% Ghost-Holdout Incrementality Proof run (seed 0)
            if seed == 0:
                holdout_cfg = replace(base_cfg, holdout_frac=0.05)
                _, _, _, inc_proof_s0 = _eval_theseus_prod(
                    bench, holdout_cfg, "TheseusProd (5% Holdout)", seed=seed
                )

            baselines_to_run: list[str] = [
                "StaticRules",
                "StaticOfflineLGBM",
                "RollingLGBM",
                "OnlineDLinUCB",
                "DelayAdjDLinUCB",
                "VWSquareCB",
                "DRLearnerLGBM",
                "dLinTS",
            ]
            if peer_prior is not None:
                baselines_to_run.append("OnlineDLinUCB-Hierarchical")
            for bl_name in baselines_to_run:
                p_bl = (
                    tuned_baselines.get("OnlineDLinUCB")
                    if bl_name == "OnlineDLinUCB-Hierarchical"
                    else tuned_baselines.get(bl_name)
                )
                res, bvals = _eval_smb_baseline(
                    bench,
                    bl_name,
                    seed=seed,
                    prior=peer_prior if bl_name == "OnlineDLinUCB-Hierarchical" else None,
                    params=p_bl,
                    eval_start_batch=eval_start_batch,
                )
                by_method.setdefault(bl_name, []).append(res)
                all_raw.append(asdict(res))
                if bl_name == "StaticRules" and th_bvals is not None:
                    batch_deltas_vs_rules.append(th_bvals - bvals)

        print(f"\n=== Prod Benchmark: {b_name} ({n_seeds} seeds, {unit_label}) ===")
        print(
            f"{'Method':<26} | {'TotalValue':>13} | {'MeanRegret':>10} | "
            f"{'PeakFDR':>8} | {'Viol':>4} | {'Hot(ms)':>7} | {'g_lag':>5}"
        )
        print("-" * 90)
        for meth, rows in by_method.items():
            tv = float(np.mean([r.total_value for r in rows]))
            mr = float(np.mean([r.mean_regret for r in rows]))
            fdrs = [r.peak_fdr for r in rows if r.peak_fdr is not None]
            fdr_str = f"{100 * float(np.mean(fdrs)):7.2f}%" if fdrs else "     —  "
            viol = sum(r.guardrail_violations for r in rows)
            hm = float(np.mean([r.mean_hot_ms for r in rows]))
            gl = float(np.mean([r.mean_delay_confidence for r in rows]))
            print(
                f"{meth:<26} | {tv:13,.1f} | {mr:10.3f} | {fdr_str:>8} | {viol:4d} | {hm:7.2f} | {gl:5.2f}"
            )

        seed_vals = {
            k: [r.total_value for r in by_method[k]]
            for k in (
                "TheseusProd",
                "StaticRules",
                "StaticOfflineLGBM",
                "RollingLGBM",
                "OnlineDLinUCB",
            )
        }
        sota_vals = {
            k: float(np.mean([r.total_value for r in by_method[k]]))
            for k in (
                "DelayAdjDLinUCB",
                "VWSquareCB",
                "DRLearnerLGBM",
                "dLinTS",
                "TheseusProd-Margin",
                "TheseusProd-Hierarchical",
                "OnlineDLinUCB-Hierarchical",
            )
            if k in by_method
        }
        fdr_map = {
            k: (
                float(np.mean([r.peak_fdr for r in by_method[k] if r.peak_fdr is not None]))
                if any(r.peak_fdr is not None for r in by_method[k])
                else None
            )
            for k in ("TheseusProd", "StaticOfflineLGBM", "OnlineDLinUCB")
        }
        th_rows = by_method["TheseusProd"]
        rules_rows = by_method["StaticRules"]
        cb_th = (
            float(np.mean([r.chargeback_rate for r in th_rows if r.chargeback_rate is not None]))
            if any(r.chargeback_rate is not None for r in th_rows)
            else None
        )
        cb_ru = (
            float(np.mean([r.chargeback_rate for r in rules_rows if r.chargeback_rate is not None]))
            if any(r.chargeback_rate is not None for r in rules_rows)
            else None
        )
        rec_vals = [r.peak_recovery_batches for r in th_rows if r.peak_recovery_batches is not None]
        deltas_2d = (
            np.stack(batch_deltas_vs_rules, axis=0)
            if batch_deltas_vs_rules
            else None
        )
        summaries.append(
            compute_merchant_roi_summary(
                benchmark_name=b_name,
                unit_label=unit_label,
                method_seed_values=seed_vals,
                peak_fdr_by_method=fdr_map,
                guardrail_violations=sum(r.guardrail_violations for r in th_rows),
                mean_hot_ms=float(np.mean([r.mean_hot_ms for r in th_rows])),
                mean_delay_confidence=float(np.mean([r.mean_delay_confidence for r in th_rows])),
                batch_lift_vs_rules=deltas_2d,
                chargeback_rate_theseus=cb_th,
                chargeback_rate_rules=cb_ru,
                peak_recovery_batches=float(np.mean(rec_vals)) if rec_vals else None,
                sample_explanations=sample_exps,
                ope_eval_payload=ope_payload,
                sota_values=sota_vals,
                incrementality_proof=inc_proof_s0,
            )
        )

    zozo_results: dict[str, Any] | None = None
    zozo_full_suite: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    if include_zozo:
        if full_zozo:
            for camp in ("men", "women", "all"):
                z_full = load_zozo_open_bandit_dataset(
                    full=True,
                    batch_size=1000,
                    subcampaign=camp,  # type: ignore[arg-type]
                    feature_mode="onehot",
                )
                zozo_full_suite[camp] = {}
                for tau_d in (0, 4):
                    tuned_z, n_dev_z = _tune_zozo_baselines_prefix(
                        z_full, seed=0, delay_batches=tau_d
                    )
                    res_z = evaluate_zozo_open_bandit_ope(
                        z_full,
                        seed=0,
                        delay_batches=tau_d,
                        tuned=tuned_z,
                        eval_start_idx=n_dev_z,
                    )
                    zozo_full_suite[camp][f"tau_{tau_d}"] = res_z
            zozo_results = zozo_full_suite["all"]["tau_0"]
        else:
            zozo_bench = load_zozo_open_bandit_dataset(full=False)
            zozo_results = evaluate_zozo_open_bandit_ope(zozo_bench, seed=0)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(
                {
                    "summaries": [asdict(s) for s in summaries],
                    "zozo_open_bandit_ope": zozo_results,
                    "zozo_open_bandit_full_suite": zozo_full_suite or None,
                    "raw": all_raw,
                },
                indent=2,
            )
        )
        print(f"\nSaved prod results JSON to {output_json}")

    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        md_text = render_merchant_report_md(summaries)
        if zozo_results is not None:
            z_lines = [
                "",
                "## Real-Click Logged Bandit OPE Benchmark — ZOZOTOWN Open Bandit Dataset",
                "",
                "> Evaluated strictly on 100% real logged ZOZOTOWN impressions & clicks using unbiased Switch-DR, DR, and IPS (zero synthetic rewards).",
            ]
            if zozo_full_suite:
                z_lines.append(
                    "> Note: Metrics exclude each slice's causal dev-tuning prefix (`n_dev`), baselines are tuned at matching delay `tau`, and `Switch-DR (tau_switch=10) == DR` here because uniform logging `p=1/3` bounds `w_i <= 3.0 < 10` (`switch_fraction=0%`)."
                )
                for camp in ("men", "women", "all"):
                    for tau_key, res_z in zozo_full_suite[camp].items():
                        eval_n = int(next(iter(res_z.values())).get("eval_rows", 0))
                        z_lines.extend(
                            [
                                "",
                                f"### Full `random/{camp}` One-Hot ({tau_key}, post-dev n={eval_n:,})",
                                "",
                                "| Policy | DR (=Switch-DR) CTR | DR SE | Lift vs Uniform (Paired SE) | IPS CTR | Hot (ms) |",
                                "| :--- | ---: | ---: | ---: | ---: | ---: |",
                            ]
                        )
                        for pol, vals in res_z.items():
                            du = 100.0 * vals.get("dr_diff_vs_uniform", 0.0)
                            sdu = 100.0 * vals.get("dr_paired_se_vs_uniform", 0.0)
                            z_lines.append(
                                f"| **{pol}** | {100 * vals['dr_ctr']:.3f}% | "
                                f"+/-{100 * vals.get('switch_dr_se', 0.0):.3f}% | "
                                f"{du:+.3f}% (+/-{sdu:.3f}%) | "
                                f"{100 * vals['ips_ctr']:.3f}% | "
                                f"{vals.get('mean_hot_ms', 0.0):.2f} |"
                            )
            else:
                z_lines.extend(
                    [
                        "",
                        "| Policy | Switch-DR CTR | Doubly-Robust (DR) CTR | IPS CTR |",
                        "| :--- | ---: | ---: | ---: |",
                    ]
                )
                for pol, vals in zozo_results.items():
                    z_lines.append(
                        f"| **{pol}** | {100 * vals['switch_dr_ctr']:.3f}% | "
                        f"{100 * vals['dr_ctr']:.3f}% | {100 * vals['ips_ctr']:.3f}% |"
                    )
            md_text = md_text + "\n" + "\n".join(z_lines) + "\n"
        output_md.write_text(md_text)
        print(f"Saved merchant executive report to {output_md}")

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Theseus `prod` Commerce Benchmark Suite (P1-P8)")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=ALL_COMMERCE_BENCHMARKS,
    )
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--no-ablations", action="store_true")
    parser.add_argument("--no-zozo", action="store_true")
    parser.add_argument("--full", action="store_true", help="Use full ZOZOTOWN Open Bandit slice")
    parser.add_argument(
        "--output-json", type=Path, default=Path("results/prod_commerce_results.json")
    )
    parser.add_argument(
        "--output-md", type=Path, default=Path("results/prod_merchant_report.md")
    )
    args = parser.parse_args()
    run_prod_suite(
        benchmarks=args.benchmarks,
        seeds=args.seeds,
        include_ablations=not args.no_ablations,
        include_zozo=not args.no_zozo,
        full_zozo=args.full,
        output_json=args.output_json,
        output_md=args.output_md,
    )


if __name__ == "__main__":
    main()
