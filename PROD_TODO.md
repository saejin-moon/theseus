# Theseus Production & Commercialization Roadmap (`PROD_TODO.md`)

> **Context:** Core `theseus` focuses on clean, verified non-stationary adaptive learning (research + production engine). This file captures the commercial/B2B service research and future productization backlog so we stay focused on the core library first without losing market findings.

---

## 1. Strategic Commercial Positioning (2025–2026 Market Audit)

**Do NOT market `theseus` as a generic horizontal "contextual bandit API" or a self-serve Shopify SMB discount app:**
- Horizontal bandit APIs are commoditized (Azure Personalizer retired; Statsig bundles Autotune at ~$150/mo; Zigbongo charges €4/1k sessions).
- Self-serve SMB Shopify discount apps suffer from Shop Pay / Buy It Now bypassing cart attributes (~32–46% of orders), missing native COGS in Shopify Discount Functions, high App Store paid CAC (~$200+), entrenched 4.8–5.0★ competitors (Intelligems, Abra, OptiMonk, Rebuy, KeepCart), and insufficient SMB volume for a 5% ghost-holdout to reach statistical significance inside a 30-day trial.

**Monetizable Moat (`$12k–$120k+ ACV`):**
Sub-3ms online decisioning under **(1) delayed/out-of-order feedback**, **(2) sudden regime shifts**, **(3) strict external guardrails (`ActionMask`)**, and **(4) CFO/auditor-grade counterfactual & ghost-holdout proof** (`IncrementalityProof` + exact additive `DecisionExplanation`).

---

## 2. Prioritized Commercial Wedges

### Priority #1: Multi-PSP Routing, Smart Payment Retry & Adaptive 3DS Brain ("Zero-PAN Sidecar")
- **Target ICP:** Mid-market subscription SaaS, digital goods, fintechs, marketplaces ($10M–$250M+ GMV, 250k–10M+ txns/mo) using 2+ PSPs (Stripe + Adyen/Braintree/Checkout.com, or self-hosted **Hyperswitch** / **Evervault**).
- **Why `theseus` wins:**
  - `PendingGram` + `NonDeadlockingDelayQueue` + `g_lag` prevent double-pulling degrading routes across smart-retry, 3DS abandonment, and 15–90 day chargeback delays.
  - `BOCPDMonitor` + `RegimeBank` detect issuer/PSP brownouts in minutes with 0%-traffic shadow incubation.
  - `ActionMask` enforces hard PSD2/SCA and bps-cost guardrails; additive `DecisionExplanation` satisfies risk/compliance audits.
  - Built-in `Ghost-Holdout` `IncrementalityProof` directly answers the #1 buyer objection (*"prove you didn't claim credit for retries Stripe would have recovered anyway"*).
- **Pricing / GTM:** 10–15% rev-share of ghost-holdout-proven recovered/authorized revenue (or $2,000–$5,000/mo + bps), closed via a **free 30-day historical OPE (`SNIPS`/`Switch-DR`) shadow replay** on anonymized transaction metadata (BIN, country, PSP, risk score — **never touch raw PANs** to stay out of PCI-DSS scope).

### Priority #2 (Fastest First Cash): Web-to-App & Subscription Paywall / Trial / Offer API
- **Target ICP:** Consumer subscription apps ($1M–$50M ARR, 50k–2M+ sessions/mo) running Meta/TikTok -> Stripe Web-to-App funnels.
- **Why `theseus` wins:** Handles 3/7/14-day trial-to-paid + refund delays, sparse `<2%` conversion protection, and ad creative/cohort drift without taking a 1% flat tax on total revenue.
- **Pricing / GTM:** Headless JS/Python SDK + Stripe/RevenueCat webhook worker at $999–$1,999/mo (1–3 week close).

### Priority #3: Mid-Market Retail Media & Marketplace Ad Yield Engine
- **Target ICP:** Mid-market marketplaces ($20M–$500M GMV) using Kevel (BYOM) or internal search ad servers, priced out of Moloco/Koddi.
- **Why `theseus` wins:** Sub-3ms ranking at `<1%` CTR with hard budget/brand-safety `ActionMask` and OPE policy validation ($2k–$6k/mo).

### Priority #4 (Later / Partner-Led): Fintech KYC / Underwriting Waterfall Routing
- **Target ICP:** BNPL/lenders routing expensive ($0.50–$5.00/call) KYC/bureau checks with 30–90 day FPD lag; leverage additive `DecisionExplanation` for ECOA adverse-action auditability via Taktile/Alloy partners.

### Explicitly Archived / Low-Priority
- **Shopify App Store SMB Discount Optimizer** (see `shopify` historical notes): Only revisit as a headless API for Shopify Plus CRO agencies (`5,000+ orders/mo` brands), never as a self-serve SMB App Store app.
- **Sports / Prediction-Market Trading (`sports`)**: Dropped from core repo (unverified live CLOB fills/slippage, thin books, high scraper maintenance).

---

## 3. Production Service Engineering Backlog (Post-Core `/ratify`)

Once the unified core `theseus` package is ratified and benchmarked:
- [ ] **Zero-PAN FastAPI / gRPC Decision Sidecar**: `< 5ms` p99 HTTP/gRPC endpoint wrapping the unified adaptive engine with health/readiness probes and fail-open timeouts.
- [ ] **Durable State Persistence**: PostgreSQL / Redis snapshot store backed by `to_state_dict()` / `from_state_dict()` plus idempotent webhook deduplication `(tenant_id, event_id)` for delayed outcome maturation.
- [ ] **Multi-Tenant Concurrency & Worker Isolation**: Single-writer lock / actor queue per tenant engine instance with async batch `ingest_ready()` reconciliation.
- [ ] **Historical OPE Shadow-Audit CLI**: One-command tool that ingests anonymized `(X, action, propensity, reward)` logs and outputs `IPS`/`SNIPS`/`Switch-DR` counterfactual lift + bootstrap CIs for B2B sales proofs.
- [ ] **Open-Core Release Hygiene**: MIT/Apache-2.0 README, 10-line quickstart, and reproducible benchmark reproduction scripts (`theseus.eval`).
