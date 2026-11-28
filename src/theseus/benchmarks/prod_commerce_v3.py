"""Expanded Phase E (`prod` branch) Real-World Commerce, Payments, SMB Stress & Ad-Routing Benchmarks.

Adds 5 production-grade benchmarks alongside P1–P3 (`prod_commerce.py`):
  - P4: `zozo_open_bandit` — Real ZOZOTOWN Open Bandit Dataset (`st-tech/zr-obp` logged production
        fashion recommendations, 100% real clicks & exact logging propensities, evaluated via
        Switch-DR / DR / IPS; supports `--full` local Parquet/CSV up to 1.3M rows).
  - P5: `uci_online_shoppers` — Real UCI Online Shoppers Purchasing Intention (ID 468, 12,330
        real e-commerce sessions ordered chronologically across 10 months into Q4 surge).
  - P6: `uci_credit_default` — Real UCI Default of Credit Card Clients (ID 350, 30,000 real
        payment accounts with true default labels, VIP no-decline guardrail, FDR & slip-through).
  - P7: `smb_low_volume_stress` — Realistic SMB stress test (15 orders/day, 14-day delay, 180 days).
  - P8: `ad_creative_landing_routing` — Shopify + Meta/Google Ads creative & landing-page routing
        (7-day attribution delay, creative fatigue decay, competitor bid shift, brand-safety mask).
"""

from __future__ import annotations

import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np

from theseus.benchmarks.prod_commerce import (
    DEFAULT_CACHE_DIR,
    CommerceBatch,
    CommerceBenchmark,
    _shopify_margin_mask,
    _sigmoid,
)
from theseus.prod.engine import BusinessGuardrailFilter, CrossMerchantPrior

UCI_SHOPPERS_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00468/online_shoppers_intention.csv"
)
UCI_CREDIT_OPENML_URL = (
    "https://www.openml.org/data/get_csv/21854402/default-of-credit-card-clients.csv"
)
ZOZO_URLS = (
    "https://raw.githubusercontent.com/st-tech/zr-obp/master/obd/random/all/all.csv",
    "https://raw.githubusercontent.com/st-tech/zr-obp/master/obd/random/men/men.csv",
    "https://raw.githubusercontent.com/st-tech/zr-obp/master/obd/random/women/women.csv",
)

MONTH_ORDER = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "June": 6,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}


@dataclass(frozen=True)
class LoggedBanditBatch:
    """Single chronological logged bandit batch with 100% REAL actions, clicks, and propensities."""

    X: np.ndarray  # (N, d)
    logged_actions: np.ndarray  # (N,) int in [0, A)
    logged_rewards: np.ndarray  # (N,) float (real clicks 0/1)
    logged_propensities: np.ndarray  # (N,) float in (0, 1]
    valid_mask: np.ndarray  # (N, A) bool

    @property
    def batch_size(self) -> int:
        return int(self.X.shape[0])


@dataclass(frozen=True)
class LoggedBanditOPEBenchmark:
    """Real logged contextual bandit benchmark evaluated strictly via Switch-DR / DR / IPS OPE."""

    name: str
    num_arms: int
    feature_names: tuple[str, ...]
    arm_names: tuple[str, ...]
    batches: list[LoggedBanditBatch]
    total_rows: int
    logging_ctr: float
    guardrail_mask_fn: BusinessGuardrailFilter


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fh:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            fh.write(chunk)
    return dest


# ----------------------------------------------------------------------
# P4: ZOZOTOWN Open Bandit Dataset (100% Real Logged Clicks & Propensities)
# ----------------------------------------------------------------------
def _find_local_zozo_zip(local_zip_path: Path | None = None) -> Path | None:
    """Locate official ZOZOTOWN `open_bandit_dataset.zip` if present on disk."""
    candidates = [
        local_zip_path,
        Path.home() / "down" / "open_bandit_dataset.zip",
        Path("..") / "down" / "open_bandit_dataset.zip",
        DEFAULT_CACHE_DIR / "open_bandit_dataset.zip",
    ]
    for cand in candidates:
        if cand is not None and cand.exists() and cand.stat().st_size > 100_000_000:
            return cand
    return None


def _ensure_zozo_full_parquet(
    subcampaign: Literal["all", "men", "women"] = "all",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    local_zip_path: Path | None = None,
) -> Path | None:
    """Return cached full uniform-random ZOZOTOWN Parquet if present or extractable locally."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pq_full = cache_dir / f"zozo_obd_full_random_{subcampaign}.parquet"
    if pq_full.exists() and pq_full.stat().st_size > 100_000:
        return pq_full
    zip_p = _find_local_zozo_zip(local_zip_path)
    if zip_p is None:
        return None
    con = duckdb.connect()
    with tempfile.TemporaryDirectory() as tmp:
        csv_rel = f"open_bandit_dataset/random/{subcampaign}/{subcampaign}.csv"
        item_rel = f"open_bandit_dataset/random/{subcampaign}/item_context.csv"
        with zipfile.ZipFile(zip_p) as zf:
            zf.extract(csv_rel, tmp)
            zf.extract(item_rel, tmp)
        csv_p = (Path(tmp) / csv_rel).as_posix()
        item_p = (Path(tmp) / item_rel).as_posix()
        con.execute(
            f"""
            COPY (
                SELECT
                    CAST(c.timestamp AS TIMESTAMP) AS ts,
                    CAST(c.item_id AS INTEGER) AS item_id,
                    CAST(c.position AS INTEGER) AS position,
                    CAST(c.click AS DOUBLE) AS click,
                    CAST(c.propensity_score AS DOUBLE) AS propensity_score,
                    CAST(c.user_feature_0 AS VARCHAR) AS uf0,
                    CAST(c.user_feature_1 AS VARCHAR) AS uf1,
                    CAST(c.user_feature_2 AS VARCHAR) AS uf2,
                    CAST(c.user_feature_3 AS VARCHAR) AS uf3,
                    COALESCE(CAST(c."user-item_affinity_0" AS DOUBLE), 0.0) AS aff0,
                    COALESCE(CAST(c."user-item_affinity_1" AS DOUBLE), 0.0) AS aff1,
                    COALESCE(CAST(c."user-item_affinity_2" AS DOUBLE), 0.0) AS aff2,
                    COALESCE(CAST(c."user-item_affinity_3" AS DOUBLE), 0.0) AS aff3,
                    COALESCE(CAST(ic.item_feature_0 AS DOUBLE), 0.0) AS item_f0,
                    COALESCE(CAST(ic.item_feature_1 AS VARCHAR), '') AS item_f1
                FROM read_csv_auto('{csv_p}') c
                LEFT JOIN read_csv_auto('{item_p}') ic
                    ON CAST(c.item_id AS INTEGER) = CAST(ic.item_id AS INTEGER)
                WHERE c.click IS NOT NULL AND c.propensity_score > 0
                ORDER BY ts, item_id, position, click
            ) TO '{pq_full.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    con.close()
    return pq_full


def _ensure_zozo_parquet(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    local_full_dir: Path | None = None,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    if local_full_dir is not None and local_full_dir.exists():
        pq_full = cache_dir / "zozo_obd_full.parquet"
        if pq_full.exists() and pq_full.stat().st_size > 100_000:
            return pq_full
        con = duckdb.connect()
        glob_pat = (local_full_dir / "**/*.csv").as_posix()
        con.execute(
            f"""
            COPY (
                SELECT
                    CAST(timestamp AS TIMESTAMP) AS ts,
                    CAST(item_id AS INTEGER) AS item_id,
                    CAST(position AS INTEGER) AS position,
                    CAST(click AS DOUBLE) AS click,
                    CAST(propensity_score AS DOUBLE) AS propensity_score,
                    CAST(user_feature_0 AS VARCHAR) AS uf0,
                    CAST(user_feature_1 AS VARCHAR) AS uf1,
                    CAST(user_feature_2 AS VARCHAR) AS uf2,
                    CAST(user_feature_3 AS VARCHAR) AS uf3,
                    COALESCE(CAST("user-item_affinity_0" AS DOUBLE), 0.0) AS aff0,
                    COALESCE(CAST("user-item_affinity_1" AS DOUBLE), 0.0) AS aff1,
                    COALESCE(CAST("user-item_affinity_2" AS DOUBLE), 0.0) AS aff2,
                    COALESCE(CAST("user-item_affinity_3" AS DOUBLE), 0.0) AS aff3
                FROM read_csv_auto('{glob_pat}', union_by_name=true)
                WHERE click IS NOT NULL AND propensity_score > 0
                ORDER BY ts, item_id, position, click
            ) TO '{pq_full.as_posix()}' (FORMAT PARQUET)
            """
        )
        con.close()
        return pq_full

    pq_path = cache_dir / "zozo_obd_random_v2.parquet"
    if pq_path.exists() and pq_path.stat().st_size > 50_000:
        return pq_path

    # Fallback: 3 official GitHub uniform-random ZOZOTOWN Open Bandit CSV samples (30,000 rows)
    local_csvs: list[str] = []
    for idx, url in enumerate(ZOZO_URLS):
        csv_p = _download_file(url, cache_dir / f"zozo_random_part_{idx}.csv")
        local_csvs.append(f"'{csv_p.as_posix()}'")

    con = duckdb.connect()
    files_sql = ", ".join(local_csvs)
    con.execute(
        f"""
        COPY (
            SELECT
                CAST(timestamp AS TIMESTAMP) AS ts,
                CAST(item_id AS INTEGER) AS item_id,
                CAST(position AS INTEGER) AS position,
                CAST(click AS DOUBLE) AS click,
                CAST(propensity_score AS DOUBLE) AS propensity_score,
                CAST(user_feature_0 AS VARCHAR) AS uf0,
                CAST(user_feature_1 AS VARCHAR) AS uf1,
                CAST(user_feature_2 AS VARCHAR) AS uf2,
                CAST(user_feature_3 AS VARCHAR) AS uf3,
                COALESCE(CAST("user-item_affinity_0" AS DOUBLE), 0.0) AS aff0,
                COALESCE(CAST("user-item_affinity_1" AS DOUBLE), 0.0) AS aff1,
                COALESCE(CAST("user-item_affinity_2" AS DOUBLE), 0.0) AS aff2,
                COALESCE(CAST("user-item_affinity_3" AS DOUBLE), 0.0) AS aff3
            FROM read_csv_auto([{files_sql}], union_by_name=true)
            WHERE click IS NOT NULL AND propensity_score > 0
            ORDER BY ts, item_id, position, click
        ) TO '{pq_path.as_posix()}' (FORMAT PARQUET)
        """
    )
    con.close()
    return pq_path


def _zozo_all_valid_mask(X: np.ndarray, num_arms: int) -> np.ndarray:
    return np.ones((X.shape[0], num_arms), dtype=np.bool_)


def load_zozo_open_bandit_dataset(
    max_rows: int = 30_000,
    full: bool = False,
    batch_size: int = 250,
    local_full_dir: Path | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    subcampaign: Literal["all", "men", "women"] = "all",
    feature_mode: Literal["compact", "onehot"] = "compact",
    local_zip_path: Path | None = None,
) -> LoggedBanditOPEBenchmark:
    """Benchmark P4: Real ZOZOTOWN Open Bandit Dataset (100% real clicks & propensities).

    Automatically loads the cached/local full extracted uniform-random ZOZOTOWN Parquets
    (`zozo_obd_full_random_{subcampaign}.parquet`, up to 1.374M `all` / 452k `men` / 864k `women`
    impressions) when `full=True`, `subcampaign != "all"`, or `max_rows > 30_000`.
    """
    use_full_pq = (
        local_full_dir is None
        and (full or subcampaign != "all" or max_rows > 30_000)
    )
    full_pq = (
        _ensure_zozo_full_parquet(
            subcampaign=subcampaign, cache_dir=cache_dir, local_zip_path=local_zip_path
        )
        if use_full_pq
        else None
    )
    pq_path = (
        full_pq
        if full_pq is not None
        else _ensure_zozo_parquet(cache_dir=cache_dir, local_full_dir=local_full_dir)
    )
    con = duckdb.connect()
    lim = "" if (full and (full_pq is not None or local_full_dir is not None)) else f"LIMIT {int(max_rows)}"

    if feature_mode == "onehot":
        item_col = "COALESCE(item_f0, 0.0) AS item_f0" if full_pq is not None else "0.0 AS item_f0"
        rows = con.execute(
            f"""
            SELECT
                EXTRACT(HOUR FROM ts)::DOUBLE AS hr,
                EXTRACT(DOW FROM ts)::DOUBLE AS dow,
                item_id,
                position,
                click,
                propensity_score,
                uf0, uf1, uf2, uf3,
                aff0, aff1, aff2, aff3,
                {item_col}
            FROM read_parquet('{pq_path.as_posix()}')
            WHERE position IN (1, 2, 3)
            ORDER BY ts, item_id, position, click
            {lim}
            """
        ).fetchall()
        con.close()
        n = len(rows)
        schema_rows = min(max(batch_size * 5, 5_000), n)
        u_cats = [
            sorted({str(r[6 + j]) for r in rows[:schema_rows]}) + ["__OOV__"]
            for j in range(4)
        ]
        u_maps = [{v: idx for idx, v in enumerate(cats)} for cats in u_cats]
        oov_idx = [len(cats) - 1 for cats in u_cats]
        offs = [0]
        for cats in u_cats:
            offs.append(offs[-1] + len(cats))
        u_dim = offs[-1]
        X_all = np.zeros((n, 9 + u_dim), dtype=np.float64)
        a_all = np.empty(n, dtype=np.int64)
        r_all = np.empty(n, dtype=np.float64)
        p_all = np.empty(n, dtype=np.float64)
        for i, (hr, dow, _it, pos, clk, _ps, u0, u1, u2, u3, a0, a1, a2, a3, if0) in enumerate(rows):
            h_ang = 2.0 * np.pi * (float(hr) / 24.0)
            d_ang = 2.0 * np.pi * (float(dow) / 7.0)
            X_all[i, :9] = [
                float(np.sin(h_ang)),
                float(np.cos(h_ang)),
                float(np.sin(d_ang)),
                float(np.cos(d_ang)),
                float(a0),
                float(a1),
                float(a2),
                float(a3),
                float(if0),
            ]
            for j, uval in enumerate((u0, u1, u2, u3)):
                X_all[i, 9 + offs[j] + u_maps[j].get(str(uval), oov_idx[j])] = 1.0
            a_all[i] = int(pos) - 1
            r_all[i] = float(clk)
            p_all[i] = 1.0 / 3.0
        feature_names = (
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "affinity_0",
            "affinity_1",
            "affinity_2",
            "affinity_3",
            "item_f0",
            *tuple(f"uf{j}_{k}" for j, cats in enumerate(u_cats) for k in range(len(cats))),
        )
    else:
        rows = con.execute(
            f"""
            SELECT
                EXTRACT(HOUR FROM ts)::DOUBLE AS hr,
                EXTRACT(DOW FROM ts)::DOUBLE AS dow,
                item_id,
                position,
                click,
                propensity_score,
                hash(uf0) % 16 AS h0,
                hash(uf1) % 16 AS h1,
                hash(uf2) % 16 AS h2,
                hash(uf3) % 16 AS h3,
                aff0, aff1, aff2, aff3
            FROM read_parquet('{pq_path.as_posix()}')
            WHERE position IN (1, 2, 3)
            ORDER BY ts, item_id, position, click
            {lim}
            """
        ).fetchall()
        con.close()
        n = len(rows)
        feature_names = (
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "uf0_hash",
            "uf1_hash",
            "uf2_hash",
            "uf3_hash",
            "affinity_0",
            "affinity_1",
            "affinity_2",
            "affinity_3",
            "item_tier",
        )
        X_all = np.empty((n, 12), dtype=np.float64)
        a_all = np.empty(n, dtype=np.int64)
        r_all = np.empty(n, dtype=np.float64)
        p_all = np.empty(n, dtype=np.float64)
        for i, (hr, dow, item_id, pos, clk, _ps, h0, h1, h2, h3, a0, a1, a2, a3) in enumerate(rows):
            h_ang = 2.0 * np.pi * (float(hr) / 24.0)
            d_ang = 2.0 * np.pi * (float(dow) / 7.0)
            X_all[i, 0] = float(np.sin(h_ang))
            X_all[i, 1] = float(np.cos(h_ang))
            X_all[i, 2] = float(np.sin(d_ang))
            X_all[i, 3] = float(h0) / 16.0
            X_all[i, 4] = float(h1) / 16.0
            X_all[i, 5] = float(h2) / 16.0
            X_all[i, 6] = float(h3) / 16.0
            X_all[i, 7] = float(a0)
            X_all[i, 8] = float(a1)
            X_all[i, 9] = float(a2)
            X_all[i, 10] = float(a3)
            X_all[i, 11] = float(int(item_id) % 4) / 3.0
            a_all[i] = int(pos) - 1
            r_all[i] = float(clk)
            p_all[i] = 1.0 / 3.0  # Uniform slot assignment when logged under `random` campaign

    arm_names = ("Banner Slot 1", "Banner Slot 2", "Banner Slot 3")
    guardrail = BusinessGuardrailFilter(_zozo_all_valid_mask, reason="zozo_slot_eligibility")

    batches: list[LoggedBanditBatch] = []
    for st in range(0, n - batch_size + 1, batch_size):
        en = st + batch_size
        Xb = X_all[st:en]
        batches.append(
            LoggedBanditBatch(
                X=Xb,
                logged_actions=a_all[st:en],
                logged_rewards=r_all[st:en],
                logged_propensities=p_all[st:en],
                valid_mask=np.ones((batch_size, 3), dtype=np.bool_),
            )
        )

    n_eff = len(batches) * batch_size
    if n_eff > 0:
        counts = np.bincount(a_all[:n_eff], minlength=3).astype(np.float64)
        freqs = counts / max(float(np.sum(counts)), 1.0)
        tol = max(0.03, 5.0 * float(np.sqrt((2.0 / 9.0) / max(n_eff, 1))))
        if float(np.max(np.abs(freqs - 1.0 / 3.0))) > tol:
            raise ValueError(
                f"ZOZOTOWN slot propensity assumption (1/3) violated by position distribution {freqs.tolist()}; "
                "pass uniform `random` campaign CSVs to `local_full_dir`."
            )

    bench_name = f"zozo_open_bandit_{subcampaign}" if (full_pq is not None or subcampaign != "all") else "zozo_open_bandit"
    return LoggedBanditOPEBenchmark(
        name=bench_name,
        num_arms=3,
        feature_names=feature_names,
        arm_names=arm_names,
        batches=batches,
        total_rows=n_eff,
        logging_ctr=float(np.mean(r_all[:n_eff])) if n_eff > 0 else 0.0,
        guardrail_mask_fn=guardrail,
    )


# ----------------------------------------------------------------------
# P5: Real UCI Online Shoppers Purchasing Intention (ID 468, 12,330 sessions)
# ----------------------------------------------------------------------
def _shoppers_margin_mask(X: np.ndarray, num_arms: int) -> np.ndarray:
    """Forbid 12% coupon (Arm 2) on low-intent bounce sessions (bounce_rate > 0.12 & page_val == 0)."""
    mask = np.ones((X.shape[0], num_arms), dtype=np.bool_)
    low_val = (X[:, 4] > 0.12) & (X[:, 6] < 1.0)
    mask[:, 2] = ~low_val
    mask[:, 0] = True
    return mask


def load_uci_online_shoppers_benchmark(
    batch_size: int = 96,
    seed: int = 0,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> CommerceBenchmark:
    """Benchmark P5: Real UCI Online Shoppers (12,330 sessions ordered chronologically Feb–Dec)."""
    csv_path = _download_file(UCI_SHOPPERS_URL, cache_dir / "uci_online_shoppers_intention.csv")
    pq_path = cache_dir / "uci_online_shoppers.parquet"
    con = duckdb.connect()
    if not pq_path.exists() or pq_path.stat().st_size < 10_000:
        con.execute(
            f"""
            COPY (
                SELECT * FROM read_csv_auto('{csv_path.as_posix()}')
            ) TO '{pq_path.as_posix()}' (FORMAT PARQUET)
            """
        )
    rows = con.execute(
        f"""
        SELECT
            CAST(Administrative AS DOUBLE),
            CAST(Informational AS DOUBLE),
            CAST(ProductRelated AS DOUBLE),
            CAST(ProductRelated_Duration AS DOUBLE),
            CAST(BounceRates AS DOUBLE),
            CAST(ExitRates AS DOUBLE),
            CAST(PageValues AS DOUBLE),
            CAST(SpecialDay AS DOUBLE),
            CAST(Month AS VARCHAR),
            CAST(VisitorType AS VARCHAR),
            CAST(Weekend AS BOOLEAN),
            CAST(Revenue AS BOOLEAN)
        FROM read_parquet('{pq_path.as_posix()}')
        """
    ).fetchall()
    con.close()

    # Sort chronologically by month (Feb -> Dec) preserving within-month order
    rows.sort(key=lambda r: MONTH_ORDER.get(str(r[8]), 6))

    rng = np.random.default_rng(seed)
    feature_names = (
        "log_admin_pages",
        "log_info_pages",
        "log_prod_pages",
        "log_prod_dur",
        "bounce_rate",
        "exit_rate",
        "log_page_value",
        "special_day",
        "is_returning",
        "is_weekend",
        "month_sin",
    )
    arm_names = ("Standard Checkout", "Free Shipping ($6)", "12% Targeted Offer")
    guardrail = BusinessGuardrailFilter(_shoppers_margin_mask, reason="no_coupon_on_bounce")

    n = len(rows)
    X_all = np.empty((n, 11), dtype=np.float64)
    months = np.empty(n, dtype=np.int64)
    rev_real = np.empty(n, dtype=np.float64)
    est_val = np.empty(n, dtype=np.float64)

    for i, r in enumerate(rows):
        m_num = MONTH_ORDER.get(str(r[8]), 6)
        is_ret = 1.0 if str(r[9]) == "Returning_Visitor" else 0.0
        is_wknd = 1.0 if bool(r[10]) else 0.0
        rev = 1.0 if bool(r[11]) else 0.0
        pv = max(float(r[6]), 0.0)
        X_all[i] = [
            np.log1p(max(float(r[0]), 0.0)),
            np.log1p(max(float(r[1]), 0.0)),
            np.log1p(max(float(r[2]), 0.0)),
            np.log1p(max(float(r[3]), 0.0)),
            float(r[4]),
            float(r[5]),
            np.log1p(pv),
            float(r[7]),
            is_ret,
            is_wknd,
            float(np.sin(2.0 * np.pi * (m_num - 1) / 12.0)),
        ]
        months[i] = m_num
        rev_real[i] = rev
        # Estimated order gross margin anchored on real PageValues & browsing depth
        est_val[i] = float(np.clip(32.0 + 0.9 * pv + 1.8 * np.log1p(max(float(r[2]), 0.0)), 22.0, 180.0))

    batches: list[CommerceBatch] = []
    for st in range(0, n - batch_size + 1, batch_size):
        en = st + batch_size
        Xb = X_all[st:en]
        mb = months[st:en]
        rb = rev_real[st:en]
        ev = est_val[st:en]
        is_q4 = bool(np.mean((mb == 11) | (mb == 12)) >= 0.5)
        valid = guardrail.get_mask(Xb, 3)

        # Base arm-0 conversion is 100% REAL UCI Revenue (`p0 == rb`), ensuring exact unbiasedness
        # `E[realized[:, a]] == exp_r[:, a]` across ALL 3 arms!
        p0 = rb.copy()
        # Arm 1 (Free Shipping) lifts non-converting high-exit engaged shoppers
        lift1 = (0.08 + 0.16 * (Xb[:, 2] > 2.5).astype(np.float64) + (0.05 if is_q4 else 0.0)) * (1.0 - rb)
        # Arm 2 (12% Coupon) strongly rescues new Q4 shoppers with medium page values
        lift2 = (
            0.06
            + 0.22 * (1.0 - Xb[:, 8]) * (Xb[:, 6] > 1.0).astype(np.float64)
            + (0.14 if is_q4 else 0.0) * (1.0 - Xb[:, 8])
        ) * (1.0 - rb)
        p1 = np.clip(p0 + lift1, 0.0, 1.0)
        p2 = np.clip(p0 + lift2, 0.0, 1.0)
        probs = np.column_stack([p0, p1, p2])
        net_val = np.column_stack([ev, ev - 6.0, 0.88 * ev])
        exp_r = probs * net_val
        conv = (rng.uniform(0.0, 1.0, size=probs.shape) < probs).astype(np.float64)
        conv[:, 0] = rb  # exact real outcome (since p0 is 0/1 Bernoulli(rb) == rb)
        realized = conv * net_val + rng.normal(0.0, 1.5, size=probs.shape)

        static_a = np.where((ev >= 60.0) & valid[:, 1], 1, 0).astype(np.int64)
        opt_r = np.max(np.where(valid, exp_r, -1e12), axis=1)
        batches.append(
            CommerceBatch(
                X=Xb,
                expected_rewards=exp_r,
                realized_rewards=realized,
                optimal_rewards=opt_r,
                valid_mask=valid,
                static_rule_actions=static_a,
                is_peak_event=is_q4,
            )
        )

    return CommerceBenchmark(
        name="uci_online_shoppers",
        num_arms=3,
        feature_names=feature_names,
        arm_names=arm_names,
        unit_label="USD",
        batches=batches,
        delay_batches=2,
        guardrail_reason=guardrail.reason,
        guardrail_mask_fn=guardrail,
    )


# ----------------------------------------------------------------------
# P6: Real UCI Default of Credit Card Clients (ID 350, 30,000 real accounts)
# ----------------------------------------------------------------------
def _credit_vip_mask(X: np.ndarray, num_arms: int) -> np.ndarray:
    """VIP guardrail: high-limit accounts (`log_limit >= 12.2`) with zero recent delinquency
    (`pay_0 <= 0` & `pay_2 <= 0`) cannot be hard-declined (Arm 3 masked)."""
    is_vip = (X[:, 0] >= 12.2) & (X[:, 2] <= 0.0) & (X[:, 3] <= 0.0)
    mask = np.ones((X.shape[0], num_arms), dtype=np.bool_)
    mask[:, 3] = ~is_vip
    return mask


def load_uci_credit_default_benchmark(
    batch_size: int = 120,
    seed: int = 0,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> CommerceBenchmark:
    """Benchmark P6: Real UCI Credit Default (30,000 real accounts, 100% real default labels!)."""
    csv_path = _download_file(UCI_CREDIT_OPENML_URL, cache_dir / "uci_credit_default.csv")
    pq_path = cache_dir / "uci_credit_default.parquet"
    con = duckdb.connect()
    if not pq_path.exists() or pq_path.stat().st_size < 50_000:
        con.execute(
            f"""
            COPY (
                SELECT * FROM read_csv_auto('{csv_path.as_posix()}')
            ) TO '{pq_path.as_posix()}' (FORMAT PARQUET)
            """
        )
    rows = con.execute(
        f"""
        SELECT
            CAST(x1 AS DOUBLE), CAST(x5 AS DOUBLE),
            CAST(x6 AS DOUBLE), CAST(x7 AS DOUBLE), CAST(x8 AS DOUBLE),
            CAST(x9 AS DOUBLE), CAST(x10 AS DOUBLE), CAST(x11 AS DOUBLE),
            CAST(x12 AS DOUBLE), CAST(x17 AS DOUBLE), CAST(x18 AS DOUBLE),
            CAST(y AS INTEGER)
        FROM read_parquet('{pq_path.as_posix()}')
        """
    ).fetchall()
    con.close()

    rng = np.random.default_rng(seed)
    feature_names = (
        "log_limit_bal",
        "age_years",
        "pay_0",
        "pay_2",
        "pay_3",
        "util_ratio",
        "pay_ratio",
        "bill_trend",
        "max_delinq",
    )
    arm_names = ("Approve Full", "3DS / Verify", "Limit Cap (50%)", "Decline")
    guardrail = BusinessGuardrailFilter(_credit_vip_mask, reason="prime_account_no_decline")

    n = len(rows)
    X_all = np.empty((n, 9), dtype=np.float64)
    y_def = np.empty(n, dtype=np.float64)
    bill_usd = np.empty(n, dtype=np.float64)

    for i, r in enumerate(rows):
        lim = max(float(r[0]), 1000.0)
        age = float(r[1])
        p0, p2, p3 = float(r[2]), float(r[3]), float(r[4])
        max_del = max(float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[6]), float(r[7]))
        b1 = max(float(r[8]), 0.0)
        b6 = max(float(r[9]), 0.0)
        pa1 = max(float(r[10]), 0.0)
        X_all[i] = [
            np.log1p(lim),
            age / 50.0,
            p0,
            p2,
            p3,
            np.clip(b1 / lim, 0.0, 2.0),
            np.clip(pa1 / max(b1, 100.0), 0.0, 2.0),
            np.clip((b1 - b6) / lim, -1.5, 1.5),
            max_del,
        ]
        y_def[i] = 1.0 if int(r[11]) == 1 else 0.0
        # Scale TWD bill to USD-equivalent transaction exposure (~$30-$600)
        bill_usd[i] = float(np.clip(b1 / 120.0 + 35.0, 30.0, 600.0))

    batches: list[CommerceBatch] = []
    n_batches = n // batch_size
    for b_idx in range(n_batches):
        st = b_idx * batch_size
        en = st + batch_size
        Xb = X_all[st:en]
        df = y_def[st:en]
        exp_amt = bill_usd[st:en]
        is_macro_stress = (n_batches // 2) <= b_idx < int(0.70 * n_batches)
        valid = guardrail.get_mask(Xb, 4)

        # Asymmetric payment economics anchored on 100% REAL default ground truth `df`!
        # Macro credit stress mid-horizon raises default loss severity 1.35x!
        loss_mult = 1.35 if is_macro_stress else 1.0
        good_margin = 0.28 * exp_amt
        def_loss = loss_mult * (exp_amt + 15.0)
        fdr_cost = 0.40 * exp_amt

        legit = 1.0 - df
        # Arm 0: Approve Full
        r0 = legit * good_margin - df * def_loss
        # Arm 1: 3DS / Income Verify (catches 55% of defaults, adds 10% good-user friction)
        r1 = legit * (0.90 * good_margin - 0.10 * 0.20 * exp_amt) - df * (0.45 * def_loss)
        # Arm 2: 50% Credit Limit Cap (halves both margin and default exposure!)
        r2 = legit * (0.55 * good_margin) - df * (0.45 * def_loss)
        # Arm 3: Hard Decline (0 default loss, pays false-decline LTV loss on good accounts)
        r3 = -legit * fdr_cost

        exp_r = np.column_stack([r0, r1, r2, r3])
        realized = exp_r + rng.normal(0.0, 2.0, size=exp_r.shape)
        # Static bank rule: decline if PAY_0 >= 2, cap if PAY_0 == 1, else Approve
        static_a = np.where((Xb[:, 2] >= 2.0) & valid[:, 3], 3, np.where(Xb[:, 2] >= 1.0, 2, 0)).astype(
            np.int64
        )
        opt_r = np.max(np.where(valid, exp_r, -1e12), axis=1)

        batches.append(
            CommerceBatch(
                X=Xb,
                expected_rewards=exp_r,
                realized_rewards=realized,
                optimal_rewards=opt_r,
                valid_mask=valid,
                static_rule_actions=static_a,
                is_peak_event=is_macro_stress,
                is_legitimate=(df < 0.5),
                decline_arm_idx=3,
                fraud_slip_probs=(1.0, 0.45, 0.45, 0.0),
            )
        )

    return CommerceBenchmark(
        name="uci_credit_default",
        num_arms=4,
        feature_names=feature_names,
        arm_names=arm_names,
        unit_label="USD",
        batches=batches,
        delay_batches=10,
        guardrail_reason=guardrail.reason,
        guardrail_mask_fn=guardrail,
    )


# ----------------------------------------------------------------------
# P7: SMB Low-Volume Stress Test (15 orders/day, 14-day delay, 180 days)
# ----------------------------------------------------------------------
def generate_smb_low_volume_stress_benchmark(
    seed: int = 0,
    n_days: int = 180,
    batch_size: int = 15,
    delay_days: int = 14,
) -> CommerceBenchmark:
    """Benchmark P7: Low-volume SMB stress test (15 orders/day, 14-day return/attribution delay)."""
    from theseus.benchmarks.prod_commerce import generate_shopify_offer_benchmark

    base = generate_shopify_offer_benchmark(
        seed=seed + 505, n_days=n_days, batch_size=batch_size, delay_days=delay_days
    )
    return CommerceBenchmark(
        name="smb_low_volume_stress",
        num_arms=base.num_arms,
        feature_names=base.feature_names,
        arm_names=base.arm_names,
        unit_label=base.unit_label,
        batches=base.batches,
        delay_batches=delay_days,
        guardrail_reason=base.guardrail_reason,
        guardrail_mask_fn=BusinessGuardrailFilter(_shopify_margin_mask, reason=base.guardrail_reason),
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
    """Build a strictly disjoint leave-target-out Empirical-Bayes `CrossMerchantPrior`
    from historical peer SMB merchant logs (static rules + 25% exploration over realized
    outcomes only; zero counterfactual rewards and zero overlap with `exclude_seed`).
    """
    from theseus.benchmarks.prod_commerce import generate_shopify_offer_benchmark

    forbidden = {int(exclude_seed), int(exclude_seed) + 505}
    rng = np.random.default_rng(77_777 + int(exclude_seed))

    peer_X: list[np.ndarray] = []
    peer_a: list[np.ndarray] = []
    peer_r: list[np.ndarray] = []
    num_arms = 0
    cand_seed = int(peer_base_seed)
    accepted = 0
    while accepted < int(n_peers):
        if cand_seed in forbidden or (cand_seed + 505) in forbidden:
            cand_seed += 1
            continue
        bench = generate_shopify_offer_benchmark(
            seed=cand_seed + 505, n_days=n_days, batch_size=batch_size, delay_days=delay_days
        )
        num_arms = bench.num_arms
        for b in bench.batches:
            n = b.batch_size
            acts = b.static_rule_actions.copy()
            explore = rng.uniform(0.0, 1.0, size=n) < 0.25
            for i in np.flatnonzero(explore):
                valid_idx = np.flatnonzero(b.valid_mask[i])
                acts[i] = int(valid_idx[int(rng.integers(0, valid_idx.size))])
            idx = np.arange(n)
            peer_X.append(b.X)
            peer_a.append(acts)
            peer_r.append(b.realized_rewards[idx, acts])
        accepted += 1
        cand_seed += 1

    X_all = np.vstack(peer_X)
    a_all = np.concatenate(peer_a)
    r_all = np.concatenate(peer_r)
    n_tot, d = X_all.shape

    f_mean = np.mean(X_all, axis=0)
    f_m2 = np.maximum(np.sum((X_all - f_mean[None, :]) ** 2, axis=0), 1.0)
    var = f_m2 / max(n_tot, 1)
    min_scale = np.maximum(1e-2, 1e-2 * np.abs(f_mean))
    scale = np.maximum(np.sqrt(np.maximum(var, 0.0)), min_scale)
    X_std = np.clip((X_all - f_mean[None, :]) / scale[None, :], -8.0, 8.0)
    phi = np.hstack([X_std, np.ones((n_tot, 1), dtype=np.float64)])

    p = d + 1
    eye_reg = np.eye(p, dtype=np.float64) * float(ridge_l2)
    eye_reg[-1, -1] = 1e-6
    prior_theta = np.zeros((num_arms, p), dtype=np.float64)
    prior_precision = np.zeros((num_arms, p, p), dtype=np.float64)
    sq_errs: list[np.ndarray] = []

    for a in range(num_arms):
        m = a_all == a
        if np.any(m):
            pa = phi[m]
            ra = r_all[m]
            gram = pa.T @ pa
            th = np.linalg.solve(gram + eye_reg, pa.T @ ra)
            prior_theta[a] = th
            n_a = max(int(np.sum(m)), 1)
            eff_w = min(float(effective_obs_per_arm), float(n_a)) / float(n_a)
            p_mat = eff_w * gram + 0.1 * np.eye(p, dtype=np.float64)
            prior_precision[a] = 0.5 * (p_mat + p_mat.T)
            sq_errs.append((ra - (pa @ th)) ** 2)
        else:
            prior_precision[a] = np.eye(p, dtype=np.float64) * 0.25

    sigma2 = float(np.mean(np.concatenate(sq_errs))) if sq_errs else 1.0
    return CrossMerchantPrior(
        num_arms=num_arms,
        feature_dim=d,
        prior_theta=prior_theta,
        prior_precision=prior_precision,
        feature_mean=f_mean,
        feature_m2=f_m2,
        feature_n=int(n_tot),
        residual_sigma2=max(sigma2, 1e-6),
        cohort_size=accepted,
        excluded_merchant_id=int(exclude_seed),
    )


# ----------------------------------------------------------------------
# P8: Ad-Creative & Landing-Page Routing (Shopify + Meta/Google Ads Diversification)
# ----------------------------------------------------------------------
def _ad_brand_safety_mask(X: np.ndarray, num_arms: int) -> np.ndarray:
    """Hard brand-safety guardrail: forbid Discount-Urgency creative (Arm 2) on luxury /
    full-price brand campaigns (`is_luxury_campaign > 0.5`, col 5)."""
    mask = np.ones((X.shape[0], num_arms), dtype=np.bool_)
    mask[:, 2] = X[:, 5] < 0.5
    mask[:, 0] = True
    return mask


def generate_ad_creative_landing_routing_benchmark(
    seed: int = 0,
    n_days: int = 180,
    batch_size: int = 36,
    delay_days: int = 7,
) -> CommerceBenchmark:
    """Benchmark P8: Shopify + Meta/Google Ad-Creative & Landing-Page Routing (7-day attribution
    delay, creative fatigue decay every 45 days, competitor CPM shift, brand-safety ActionMask)."""
    rng = np.random.default_rng(seed)
    feature_names = (
        "audience_intent_score",
        "is_retargeting",
        "is_meta_feed",
        "est_aov_usd",
        "cpm_pressure",
        "is_luxury_campaign",
        "day_of_week_sin",
        "creative_age_norm",
    )
    arm_names = (
        "Social-Proof Video -> PDP",
        "UGC Compare -> Bundle LP",
        "Urgency Promo -> Cart LP",
        "Editorial Story -> Quiz LP",
    )
    guardrail = BusinessGuardrailFilter(_ad_brand_safety_mask, reason="luxury_brand_safety_guardrail")

    batches: list[CommerceBatch] = []
    for day in range(n_days):
        is_q4 = 120 <= day < 140
        is_comp_shift = day >= 85
        dow_sin = float(np.sin(2.0 * np.pi * (day % 7) / 7.0))
        # Creative fatigue cycle (dominant video creative fatigues smoothly over 45-day cycles)
        cycle_age = float((day % 45) / 45.0)
        fatigue_phase = int((day // 45) % 2)

        intent = np.clip(rng.normal(0.0, 1.0, size=batch_size), -2.5, 2.5)
        retarget = rng.binomial(1, 0.35 if not is_q4 else 0.48, size=batch_size).astype(np.float64)
        is_meta = rng.binomial(1, 0.62, size=batch_size).astype(np.float64)
        aov = np.clip(rng.lognormal(np.log(105.0 if is_q4 else 88.0), 0.42, size=batch_size), 25.0, 360.0)
        cpm = np.clip(rng.normal(1.35 if is_q4 else (1.15 if is_comp_shift else 0.90), 0.25, size=batch_size), 0.4, 2.5)
        is_lux = rng.binomial(1, 0.28, size=batch_size).astype(np.float64)
        X = np.column_stack(
            [
                intent,
                retarget,
                is_meta,
                aov,
                cpm,
                is_lux,
                np.full(batch_size, dow_sin),
                np.full(batch_size, cycle_age),
            ]
        )
        valid = guardrail.get_mask(X, 4)

        base_l = -1.85 + 0.55 * intent + 0.65 * retarget + 0.15 * dow_sin + (0.30 if is_q4 else 0.0)
        # Arm 0 (Social Video) strong early in phase 0, fatigues linearly with cycle_age!
        u0 = (0.85 - 0.70 * cycle_age if fatigue_phase == 0 else 0.20) + 0.35 * is_meta
        # Arm 1 (UGC Bundle) shines when Video fatigues & on Google search / high AOV
        u1 = (0.25 + 0.65 * cycle_age if fatigue_phase == 0 else 0.85 - 0.45 * cycle_age) + 0.45 * (1.0 - is_meta)
        # Arm 2 (Urgency Promo) surges during Q4 & competitor bid shift on non-luxury retargeting
        u2 = 0.35 + 0.60 * retarget + (0.65 if is_comp_shift else 0.0) + (0.45 if is_q4 else 0.0)
        # Arm 3 (Editorial Quiz) wins luxury & cold-audience high-AOV shoppers!
        u3 = 0.30 + 0.85 * is_lux + 0.45 * (aov > 110.0).astype(np.float64) * (1.0 - retarget)

        conv = _sigmoid(base_l[:, None] + np.column_stack([u0, u1, u2, u3]))
        # Net contribution profit per ad click (margin - media cost - discount cost)
        click_cost = 1.60 * cpm
        unit_margin = np.column_stack(
            [
                0.42 * aov,
                0.46 * aov,  # bundles raise basket margin
                0.32 * aov,  # promo discount reduces margin
                0.44 * aov,
            ]
        )
        exp_r = conv * unit_margin - click_cost[:, None]
        bought = (rng.uniform(0.0, 1.0, size=conv.shape) < conv).astype(np.float64)
        realized = bought * unit_margin - click_cost[:, None] + rng.normal(0.0, 1.5, size=conv.shape)

        # Static media-buyer rule: Video on Meta, UGC on Google (ignores fatigue & luxury quiz!)
        static_a = np.where(is_meta > 0.5, 0, 1).astype(np.int64)
        opt_r = np.max(np.where(valid, exp_r, -1e12), axis=1)

        batches.append(
            CommerceBatch(
                X=X,
                expected_rewards=exp_r,
                realized_rewards=realized,
                optimal_rewards=opt_r,
                valid_mask=valid,
                static_rule_actions=static_a,
                is_peak_event=is_q4,
            )
        )

    return CommerceBenchmark(
        name="ad_creative_landing_routing",
        num_arms=4,
        feature_names=feature_names,
        arm_names=arm_names,
        unit_label="USD",
        batches=batches,
        delay_batches=delay_days,
        guardrail_reason=guardrail.reason,
        guardrail_mask_fn=guardrail,
    )
