"""Stage 1 (`prod` branch) Commerce & Payments Benchmark Suite:
- Benchmark P1: Real-World UCI Online Retail II (2009-2011, 2 full Q4/BFCM seasonal cycles)
  downloaded once via HTTP and cached locally as Parquet via DuckDB.
- Benchmark P2: Shopify Margin-Guarded Dynamic Offer Bandit (180 days, weekly + BFCM surge,
  viral SKU / competitor price-cut paradigm shift, 3-day attribution delay, hard margin-floor ActionMask).
- Benchmark P3: Stripe Smart Payment Recovery & Fraud-Threshold Bandit (180 days, 14-day delayed
  chargebacks, card-testing bot attack, legitimate BFCM velocity surge, VIP never-block ActionMask,
  explicit False Decline Rate tracking).
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from theseus.prod.engine import BusinessGuardrailFilter

UCI_RETAIL_II_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00502/online_retail_II.xlsx"
)
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "theseus" / "commerce"


@dataclass(frozen=True)
class CommerceBatch:
    """Single chronological commerce/payment decision batch with counterfactual economics."""

    X: np.ndarray  # (N, d)
    expected_rewards: np.ndarray  # (N, A) expected net dollar value per arm
    realized_rewards: np.ndarray  # (N, A) realized noisy dollar value per arm (CRN-paired!)
    optimal_rewards: np.ndarray  # (N,) max over valid guardrail-permitted arms
    valid_mask: np.ndarray  # (N, A) hard business guardrail mask
    static_rule_actions: np.ndarray  # (N,) standard merchant rule-based policy actions
    is_peak_event: bool  # True during Black Friday / Cyber Monday / Q4 peak surges
    is_legitimate: np.ndarray | None = None  # (N,) bool for Stripe FDR tracking
    decline_arm_idx: int | None = None  # Arm index representing hard decline/block
    fraud_slip_probs: tuple[float, ...] | None = None  # Per-arm conditional P(chargeback | fraud, arm)

    @property
    def batch_size(self) -> int:
        return int(self.X.shape[0])


@dataclass(frozen=True)
class CommerceBenchmark:
    """Standardized `prod` benchmark bundle with business guardrail filter & metadata."""

    name: str
    num_arms: int
    feature_names: tuple[str, ...]
    arm_names: tuple[str, ...]
    unit_label: str
    batches: list[CommerceBatch]
    delay_batches: int
    guardrail_reason: str
    guardrail_mask_fn: BusinessGuardrailFilter


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def _shopify_margin_mask(X: np.ndarray, num_arms: int) -> np.ndarray:
    """Hard business guardrail: forbid any discount arm that drops gross margin below 15%.
    Column 0 is `cart_value_usd`, column 1 is `sku_margin_rate`.
    Arms: 0=No Discount, 1=Free Shipping ($6), 2=10% Off, 3=20% Off.
    """
    cart = np.maximum(X[:, 0], 1.0)
    margin = X[:, 1]
    mask = np.ones((X.shape[0], num_arms), dtype=np.bool_)
    # Arm 1: Free shipping costs $6 -> effective margin = margin - 6 / cart
    mask[:, 1] = (margin - 6.0 / cart) >= 0.15
    # Arm 2: 10% off -> effective margin = margin - 0.10
    mask[:, 2] = (margin - 0.10) >= 0.15
    # Arm 3: 20% off -> effective margin = margin - 0.20
    mask[:, 3] = (margin - 0.20) >= 0.15
    # Arm 0 (No Discount) is ALWAYS permitted so at least one arm is valid
    mask[:, 0] = True
    return mask


def generate_shopify_offer_benchmark(
    seed: int = 0,
    n_days: int = 180,
    batch_size: int = 32,
    delay_days: int = 3,
) -> CommerceBenchmark:
    """Benchmark P2: Shopify Margin-Guarded Dynamic Checkout Offer Bandit.

    Features (8):
      0: cart_value_usd, 1: sku_margin_rate, 2: is_returning, 3: is_mobile,
      4: cart_items, 5: session_pages, 6: day_of_week_sin, 7: price_sensitivity_idx
    Arms (4):
      0: No Discount (0%), 1: Free Shipping ($6), 2: 10% Off, 3: 20% Off
    Dynamics:
      - Rich nonlinear conversion interactions (cart x returning x mobile x price_sensitivity)
      - Recurring weekly weekend/payday cycle + Q4 Black Friday/Cyber Monday surge (days 120-134)
      - Mid-stream viral SKU + competitor price-cut paradigm shift (days 75-180)
      - 3-day delayed conversion attribution + 12% idiosyncratic shopper noise
      - Hard 15% gross-margin floor `ActionMask`.
    """
    rng = np.random.default_rng(seed)
    feature_names = (
        "cart_value_usd",
        "sku_margin_rate",
        "is_returning",
        "is_mobile",
        "cart_items",
        "session_pages",
        "day_of_week_sin",
        "price_sensitivity_idx",
    )
    arm_names = ("No Discount", "Free Shipping ($6)", "10% Off", "20% Off")
    guardrail = BusinessGuardrailFilter(_shopify_margin_mask, reason="gross_margin_floor_15pct")

    batches: list[CommerceBatch] = []
    for day in range(n_days):
        is_bfcm = 120 <= day < 135
        is_post_shift = day >= 75
        dow_sin = float(np.sin(2.0 * np.pi * (day % 7) / 7.0))
        is_payday = (day % 14) in (0, 1)

        # Covariate surge on BFCM (larger carts, higher mobile share, more browsing)
        cart_loc = 95.0 if is_bfcm else (78.0 if is_post_shift else 68.0)
        cart = np.clip(rng.lognormal(np.log(cart_loc), 0.45, size=batch_size), 18.0, 320.0)
        margin = np.clip(rng.uniform(0.18, 0.62, size=batch_size), 0.18, 0.62)
        returning = rng.binomial(1, 0.42 if not is_bfcm else 0.55, size=batch_size).astype(
            np.float64
        )
        mobile = rng.binomial(1, 0.68 if is_bfcm else 0.58, size=batch_size).astype(np.float64)
        items = np.clip(rng.poisson(2.6 if is_bfcm else 1.9, size=batch_size) + 1, 1, 10).astype(
            np.float64
        )
        pages = np.clip(rng.gamma(3.0, 2.2, size=batch_size), 1.0, 25.0)
        dow_col = np.full(batch_size, dow_sin, dtype=np.float64)
        price_sens = rng.normal(0.35 if is_post_shift else 0.0, 1.0, size=batch_size)

        X = np.column_stack([cart, margin, returning, mobile, items, pages, dow_col, price_sens])
        valid = guardrail.get_mask(X, 4)

        # Base nonlinear conversion logit (offline LightGBM shines on these tree-friendly interactions!)
        high_cart = (cart > 85.0).astype(np.float64)
        engaged = (pages > 6.5).astype(np.float64)
        base_logit = (
            -0.55
            + 0.70 * returning
            + 0.55 * engaged * (1.0 - mobile)
            - 0.45 * high_cart * (1.0 - returning)
            + 0.25 * dow_sin
            + (0.30 if is_payday else 0.0)
            + (0.45 if is_bfcm else 0.0)
        )

        # Arm-specific conversion uplifts & shifts (competitor price cut at day 75 raises discount elasticity;
        # BFCM shoppers respond strongly to 10%-20% promos on big carts while returning buyers convert anyway)
        uplift = np.zeros((batch_size, 4), dtype=np.float64)
        # Arm 1: Free shipping strongly helps low-to-mid carts and mobile buyers
        uplift[:, 1] = 0.45 + 0.55 * (1.0 - high_cart) + 0.35 * mobile
        # Arm 2: 10% off helps price-sensitive & post-competitor-cut shoppers
        uplift[:, 2] = (
            0.55
            + 0.45 * np.maximum(price_sens, 0.0)
            + (0.75 if is_post_shift else 0.0)
            + (0.35 if is_bfcm else 0.0)
        )
        # Arm 3: 20% off strongly rescues price-sensitive new shoppers on high carts after shift/BFCM,
        # but cannibalizes margin on already-loyal returning shoppers!
        uplift[:, 3] = (
            0.75
            + 0.70 * np.maximum(price_sens, 0.0) * (1.0 - returning)
            + (0.95 if is_post_shift else 0.0) * high_cart
            + (0.65 if is_bfcm else 0.0) * (1.0 - returning)
        )

        conv_prob = _sigmoid(base_logit[:, None] + uplift)

        # Net dollar gross profit per arm = P(convert) * net_margin_dollars
        unit_profit = np.column_stack(
            [
                cart * margin,
                cart * margin - 6.0,
                cart * (margin - 0.10),
                cart * (margin - 0.20),
            ]
        )
        exp_r = conv_prob * unit_profit

        # Realized noisy outcomes with 12% idiosyncratic shopper chaos (CRN-paired across methods)
        converted = (rng.uniform(0.0, 1.0, size=conv_prob.shape) < conv_prob).astype(np.float64)
        chaos_scale = (0.12 * np.maximum(cart * margin, 5.0))[:, None]
        chaos = rng.normal(0.0, chaos_scale, size=conv_prob.shape)
        realized = converted * unit_profit + chaos

        # Standard SMB static rule: offer Free Shipping if cart >= $75 (when valid), else No Discount
        static_a = np.where((cart >= 75.0) & valid[:, 1], 1, 0).astype(np.int64)
        masked_exp = np.where(valid, exp_r, -1e12)
        opt_r = np.max(masked_exp, axis=1)

        batches.append(
            CommerceBatch(
                X=X,
                expected_rewards=exp_r,
                realized_rewards=realized,
                optimal_rewards=opt_r,
                valid_mask=valid,
                static_rule_actions=static_a,
                is_peak_event=is_bfcm,
            )
        )

    return CommerceBenchmark(
        name="shopify_margin_offers",
        num_arms=4,
        feature_names=feature_names,
        arm_names=arm_names,
        unit_label="USD",
        batches=batches,
        delay_batches=delay_days,
        guardrail_reason=guardrail.reason,
        guardrail_mask_fn=guardrail,
    )


def _stripe_vip_mask(X: np.ndarray, num_arms: int) -> np.ndarray:
    """Hard business guardrail: Verified VIP repeat customers (account_age_days >= 180 and
    prior_chargebacks == 0) cannot be auto-blocked (Arm 3 masked out).
    Column 2 is `account_age_days`, column 5 is `prior_disputes`.
    """
    is_vip = (X[:, 2] >= 180.0) & (X[:, 5] < 0.5)
    mask = np.ones((X.shape[0], num_arms), dtype=np.bool_)
    mask[:, 3] = ~is_vip
    return mask


def generate_stripe_payment_benchmark(
    seed: int = 0,
    n_days: int = 180,
    batch_size: int = 36,
    delay_days: int = 14,
) -> CommerceBenchmark:
    """Benchmark P3: Stripe Smart Payment Recovery & Fraud-Threshold Bandit.

    Features (8):
      0: amount_usd, 1: velocity_24h, 2: account_age_days, 3: geo_bin_mismatch,
      4: soft_decline_risk, 5: prior_disputes, 6: device_trust_score, 7: hour_sin
    Arms (4):
      0: Approve Immediately, 1: 3DS Step-Up Challenge, 2: Smart Delayed Retry, 3: Block / Decline
    Dynamics:
      - 14-day delayed chargebacks (realistic Stripe dispute window!)
      - Legitimate Black Friday / Cyber Monday velocity surge (days 115-134): velocity_24h jumps
        3x for REAL buyers -> naive static/over-reactive models spike False Decline Rate!
      - Card-testing bot attack paradigm shift (days 65-95): sudden burst of small-ticket geo-mismatch
        fraud that recedes afterward, plus a persistent shift in soft-decline retry recovery (days 95+)
      - Asymmetric dollar payoff: approved legit = +0.35*amount, false decline = -0.55*amount (LTV loss),
        missed fraud = -(amount + $15 Stripe dispute fee).
    """
    rng = np.random.default_rng(seed)
    feature_names = (
        "amount_usd",
        "velocity_24h",
        "account_age_days",
        "geo_bin_mismatch",
        "soft_decline_risk",
        "prior_disputes",
        "device_trust_score",
        "hour_sin",
    )
    arm_names = ("Approve", "3DS Step-Up", "Smart Retry", "Block")
    guardrail = BusinessGuardrailFilter(_stripe_vip_mask, reason="vip_never_block")

    batches: list[CommerceBatch] = []
    for day in range(n_days):
        is_bot_attack = 65 <= day < 95
        is_bfcm = 115 <= day < 135
        hour_sin = float(np.sin(2.0 * np.pi * (day % 7) / 7.0))

        # Transaction covariates
        amount = np.clip(
            rng.lognormal(np.log(92.0 if is_bfcm else 75.0), 0.65, size=batch_size), 12.0, 500.0
        )
        # During BFCM, legitimate gift shoppers have high 24h velocity!
        vel_base = 4.2 if is_bfcm else (2.5 if is_bot_attack else 1.4)
        velocity = np.clip(rng.gamma(2.0, vel_base / 2.0, size=batch_size), 0.1, 20.0)
        age_days = np.clip(rng.exponential(160.0, size=batch_size), 0.0, 900.0)
        geo_mis = rng.binomial(1, 0.28 if is_bot_attack else 0.14, size=batch_size).astype(
            np.float64
        )
        soft_dec = np.clip(rng.beta(1.5, 5.0, size=batch_size), 0.0, 1.0)
        disputes = rng.binomial(1, 0.07, size=batch_size).astype(np.float64)
        dev_trust = np.clip(
            rng.beta(4.5 if is_bfcm else 3.5, 2.0 if not is_bot_attack else 3.2, size=batch_size),
            0.0,
            1.0,
        )
        h_col = np.full(batch_size, hour_sin, dtype=np.float64)

        X = np.column_stack(
            [amount, velocity, age_days, geo_mis, soft_dec, disputes, dev_trust, h_col]
        )
        valid = guardrail.get_mask(X, 4)

        # True nonlinear fraud probability:
        # Notice velocity is ONLY risky when device_trust is low & account is new (NOT on BFCM legit buyers!)
        new_acct = (age_days < 30.0).astype(np.float64)
        low_trust = (dev_trust < 0.45).astype(np.float64)
        fraud_logit = (
            -3.1
            + 2.3 * geo_mis * low_trust
            + 1.8 * new_acct * low_trust
            + 2.0 * disputes
            + (1.4 * (velocity > 3.5).astype(np.float64) * low_trust)
            + (1.35 * (amount < 45.0).astype(np.float64) * low_trust if is_bot_attack else 0.0)
            - (0.9 * (dev_trust > 0.65).astype(np.float64) if is_bfcm else 0.0)
        )
        p_fraud = _sigmoid(fraud_logit)
        is_legit = rng.uniform(0.0, 1.0, size=batch_size) >= p_fraud

        # Soft-decline issuer retry probability (improves after day 95 with smart retry windows)
        p_issuer_soft_decline = np.clip(soft_dec * (0.95 if not is_bfcm else 0.75), 0.0, 0.85)
        retry_recovery = 0.78 if day >= 95 else 0.58

        # Expected dollar payoff for each of the 4 arms:
        margin_val = 0.35 * amount
        fraud_cost = amount + 15.0  # order loss + Stripe $15 dispute fee
        false_decline_cost = 0.55 * amount  # immediate margin + LTV churn

        # Arm 0: Approve Immediately
        r0 = (1.0 - p_fraud) * (1.0 - p_issuer_soft_decline) * margin_val - p_fraud * fraud_cost
        # Arm 1: 3DS Step-Up (blocks 82% of fraud, adds 14% legit checkout drop-off friction)
        r1 = (
            (1.0 - p_fraud) * (1.0 - p_issuer_soft_decline) * (0.86 * margin_val - 0.14 * 0.25 * amount)
            - (0.18 * p_fraud) * fraud_cost
        )
        # Arm 2: Smart Delayed Retry (recovers soft declines cleanly on legit buyers; small latency friction)
        eff_pass_retry = (1.0 - p_issuer_soft_decline) + p_issuer_soft_decline * retry_recovery
        r2 = (1.0 - p_fraud) * eff_pass_retry * (0.95 * margin_val) - p_fraud * (0.85 * fraud_cost)
        # Arm 3: Block / Decline (0 fraud loss, pays false-decline LTV loss on legit buyers!)
        r3 = -(1.0 - p_fraud) * false_decline_cost

        exp_r = np.column_stack([r0, r1, r2, r3])

        # Realized noisy dollar outcomes (CRN-paired across methods)
        legit_f = is_legit.astype(np.float64)
        fraud_f = 1.0 - legit_f
        soft_hit = (rng.uniform(0.0, 1.0, size=batch_size) < p_issuer_soft_decline).astype(np.float64)
        retry_ok = (rng.uniform(0.0, 1.0, size=batch_size) < retry_recovery).astype(np.float64)
        tds_legit_pass = (rng.uniform(0.0, 1.0, size=batch_size) < 0.86).astype(np.float64)
        tds_fraud_slip = (rng.uniform(0.0, 1.0, size=batch_size) < 0.18).astype(np.float64)

        real_0 = legit_f * (1.0 - soft_hit) * margin_val - fraud_f * fraud_cost
        real_1 = (
            legit_f * (1.0 - soft_hit) * (tds_legit_pass * margin_val - (1.0 - tds_legit_pass) * 0.25 * amount)
            - fraud_f * tds_fraud_slip * fraud_cost
        )
        real_2 = (
            legit_f * ((1.0 - soft_hit) + soft_hit * retry_ok) * (0.95 * margin_val)
            - fraud_f * (0.85 * fraud_cost)
        )
        real_3 = -legit_f * false_decline_cost
        realized = np.column_stack([real_0, real_1, real_2, real_3]) + rng.normal(
            0.0, 2.5, size=(batch_size, 4)
        )

        # Standard SMB static rule: Block if velocity > 4.5 or (geo_mis & age < 30), else 3DS if amount > 150, else Approve
        static_a = np.zeros(batch_size, dtype=np.int64)
        high_risk = (velocity > 4.5) | ((geo_mis > 0.5) & (age_days < 30.0)) | (disputes > 0.5)
        static_a = np.where(high_risk & valid[:, 3], 3, np.where(amount > 150.0, 1, 0)).astype(
            np.int64
        )

        masked_exp = np.where(valid, exp_r, -1e12)
        opt_r = np.max(masked_exp, axis=1)

        batches.append(
            CommerceBatch(
                X=X,
                expected_rewards=exp_r,
                realized_rewards=realized,
                optimal_rewards=opt_r,
                valid_mask=valid,
                static_rule_actions=static_a,
                is_peak_event=is_bfcm,
                is_legitimate=is_legit,
                decline_arm_idx=3,
                fraud_slip_probs=(1.0, 0.18, 0.85, 0.0),
            )
        )

    return CommerceBenchmark(
        name="stripe_payment_risk_retry",
        num_arms=4,
        feature_names=feature_names,
        arm_names=arm_names,
        unit_label="USD",
        batches=batches,
        delay_batches=delay_days,
        guardrail_reason=guardrail.reason,
        guardrail_mask_fn=guardrail,
    )


def _ensure_uci_retail_parquet(cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    """Download UCI Online Retail II once and cache cleaned invoice-level rows (full 2-year
    Dec 2009 - Dec 2011 span, filtering bulk B2B wholesale anomalies at the invoice level)
    as Parquet via DuckDB.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = cache_dir / "uci_online_retail_ii_invoices_v2.parquet"
    if parquet_path.exists() and parquet_path.stat().st_size > 10_000:
        return parquet_path

    xlsx_path = cache_dir / "online_retail_II.xlsx"
    if not xlsx_path.exists() or xlsx_path.stat().st_size < 1_000_000:
        req = urllib.request.Request(UCI_RETAIL_II_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, xlsx_path.open("wb") as fh:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                fh.write(chunk)

    con = duckdb.connect()
    con.execute("LOAD spatial;")
    con.execute(
        f"""
        COPY (
            WITH raw_lines AS (
                SELECT
                    CAST(Invoice AS VARCHAR) AS invoice_id,
                    CAST(InvoiceDate AS TIMESTAMP) AS invoice_ts,
                    TRY_CAST(Quantity AS DOUBLE) AS qty,
                    TRY_CAST(Price AS DOUBLE) AS price,
                    CAST("Customer ID" AS VARCHAR) AS cust_id,
                    CAST(Country AS VARCHAR) AS country
                FROM st_read('{xlsx_path.as_posix()}', layer='Year 2009-2010')
                UNION ALL
                SELECT
                    CAST(Invoice AS VARCHAR) AS invoice_id,
                    CAST(InvoiceDate AS TIMESTAMP) AS invoice_ts,
                    TRY_CAST(Quantity AS DOUBLE) AS qty,
                    TRY_CAST(Price AS DOUBLE) AS price,
                    CAST("Customer ID" AS VARCHAR) AS cust_id,
                    CAST(Country AS VARCHAR) AS country
                FROM st_read('{xlsx_path.as_posix()}', layer='Year 2010-2011')
            ),
            clean_lines AS (
                SELECT *
                FROM raw_lines
                WHERE invoice_id IS NOT NULL
                  AND NOT starts_with(invoice_id, 'C')
                  AND invoice_ts IS NOT NULL
                  AND qty > 0 AND price > 0 AND qty * price <= 2000
            )
            SELECT
                invoice_id,
                MIN(invoice_ts) AS invoice_ts,
                COALESCE(MAX(cust_id), 'guest') AS cust_id,
                CASE WHEN MAX(country) = 'United Kingdom' THEN 1.0 ELSE 0.0 END AS is_uk,
                COUNT(*)::DOUBLE AS line_items,
                SUM(qty)::DOUBLE AS total_units,
                AVG(price)::DOUBLE AS avg_unit_price,
                SUM(qty * price)::DOUBLE AS basket_value,
                EXTRACT(YEAR FROM MIN(invoice_ts))::INT AS year_num,
                EXTRACT(MONTH FROM MIN(invoice_ts))::INT AS month_num,
                EXTRACT(DOW FROM MIN(invoice_ts))::INT AS dow_num,
                EXTRACT(HOUR FROM MIN(invoice_ts))::INT AS hour_num
            FROM clean_lines
            GROUP BY invoice_id
            HAVING SUM(qty * price) BETWEEN 5.0 AND 2000.0
            ORDER BY MIN(invoice_ts), invoice_id
        ) TO '{parquet_path.as_posix()}' (FORMAT PARQUET);
        """
    )
    con.close()
    return parquet_path


def _uci_margin_mask(X: np.ndarray, num_arms: int) -> np.ndarray:
    """Hard guardrail: disallow targeted 12% bundle promo on tiny baskets (< £25 GBP) where
    fulfillment cost erodes gross margin. Column 0 is current invoice `log_est_basket` (GBP).
    """
    est_basket = np.expm1(np.maximum(X[:, 0], 0.0))
    mask = np.ones((X.shape[0], num_arms), dtype=np.bool_)
    mask[:, 2] = est_basket >= 25.0
    mask[:, 0] = True
    return mask


def load_uci_online_retail_benchmark(
    batch_size: int = 160,
    max_invoices: int | None = None,
    seed: int = 0,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> CommerceBenchmark:
    """Benchmark P1: Full 2-Year UCI Online Retail II (Dec 2009 – Dec 2011, spanning BOTH
    Q4 2010 and Q4 2011 post-warmup seasonal cycles!) with a semi-synthetic promotional
    offer-elasticity overlay on real chronological customer invoices and GBP basket values.
    """
    parquet_path = _ensure_uci_retail_parquet(cache_dir=cache_dir)
    con = duckdb.connect()
    lim_sql = f"LIMIT {int(max_invoices)}" if max_invoices is not None else ""
    rows = con.execute(
        f"""
        SELECT
            cust_id, is_uk, line_items, total_units, avg_unit_price,
            basket_value, year_num, month_num, dow_num, hour_num
        FROM read_parquet('{parquet_path.as_posix()}')
        {lim_sql}
        """
    ).fetchall()
    con.close()

    rng = np.random.default_rng(seed)
    feature_names = (
        "log_est_basket",
        "is_uk",
        "log_line_items",
        "log_avg_price",
        "month_sin",
        "month_cos",
        "dow_sin",
        "prior_customer_orders",
    )
    arm_names = ("Standard Price", "Free Shipping (£5)", "12% Bundle Offer")
    guardrail = BusinessGuardrailFilter(_uci_margin_mask, reason="min_basket_bundle_guardrail")

    prior_orders: dict[str, int] = {}
    n_total = len(rows)
    X_all = np.empty((n_total, 8), dtype=np.float64)
    basket_vals = np.empty(n_total, dtype=np.float64)
    years = np.empty(n_total, dtype=np.int64)
    months = np.empty(n_total, dtype=np.int64)
    for i, (cid, is_uk, items, _units, avg_p, bval, yr, mon, dow, _hr) in enumerate(rows):
        p_ord = prior_orders.get(str(cid), 0)
        if str(cid) != "guest":
            prior_orders[str(cid)] = p_ord + 1
        X_all[i, 0] = np.log1p(max(float(bval), 0.0))
        X_all[i, 1] = float(is_uk)
        X_all[i, 2] = np.log1p(max(float(items), 0.0))
        X_all[i, 3] = np.log1p(max(float(avg_p), 0.0))
        X_all[i, 4] = float(np.sin(2.0 * np.pi * (int(mon) - 1) / 12.0))
        X_all[i, 5] = float(np.cos(2.0 * np.pi * (int(mon) - 1) / 12.0))
        X_all[i, 6] = float(np.sin(2.0 * np.pi * int(dow) / 7.0))
        X_all[i, 7] = float(np.log1p(p_ord))
        basket_vals[i] = float(bval)
        years[i] = int(yr)
        months[i] = int(mon)

    batches: list[CommerceBatch] = []
    for start in range(0, n_total - batch_size + 1, batch_size):
        end = start + batch_size
        Xb = X_all[start:end]
        bv = basket_vals[start:end]
        yb = years[start:end]
        mb = months[start:end]
        is_q4_peak = bool(np.mean((mb == 11) | (mb == 12)) >= 0.5)
        is_year2 = (yb >= 2011).astype(np.float64)
        valid = guardrail.get_mask(Xb, 3)

        gross_margin = 0.38 * bv
        is_repeat = (Xb[:, 7] > 0.5).astype(np.float64)
        intl = 1.0 - Xb[:, 1]
        big_basket = (bv > 120.0).astype(np.float64)

        # Year 2 (2011) genuine paradigm shift: higher sensitivity to bundles & international shipping
        base_logit = 0.35 + 0.50 * is_repeat - 0.30 * big_basket + (0.25 if is_q4_peak else 0.0)
        u0 = np.zeros(batch_size, dtype=np.float64)
        u1 = 0.38 + 0.45 * intl + 0.25 * (1.0 - big_basket) + 0.35 * is_year2 * intl
        u2 = (
            0.45
            + 0.55 * big_basket * (1.0 - is_repeat)
            + (0.55 if is_q4_peak else 0.0)
            + 0.70 * is_year2 * big_basket
        )
        probs = _sigmoid(base_logit[:, None] + np.column_stack([u0, u1, u2]))

        net_profits = np.column_stack(
            [
                gross_margin,
                gross_margin - 5.0,
                gross_margin - 0.12 * bv,
            ]
        )
        exp_r = probs * net_profits
        conv = (rng.uniform(0.0, 1.0, size=probs.shape) < probs).astype(np.float64)
        noise_sc = (0.10 * np.maximum(gross_margin, 3.0))[:, None]
        realized = conv * net_profits + rng.normal(0.0, noise_sc, size=probs.shape)

        static_a = np.where(intl > 0.5, 1, 0).astype(np.int64)
        opt_r = np.max(np.where(valid, exp_r, -1e12), axis=1)

        batches.append(
            CommerceBatch(
                X=Xb,
                expected_rewards=exp_r,
                realized_rewards=realized,
                optimal_rewards=opt_r,
                valid_mask=valid,
                static_rule_actions=static_a,
                is_peak_event=is_q4_peak,
            )
        )

    return CommerceBenchmark(
        name="uci_online_retail_ii",
        num_arms=3,
        feature_names=feature_names,
        arm_names=arm_names,
        unit_label="GBP",
        batches=batches,
        delay_batches=2,
        guardrail_reason=guardrail.reason,
        guardrail_mask_fn=guardrail,
    )
