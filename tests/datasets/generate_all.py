"""Generate all 7 test datasets for the synthetic data pipeline."""

import random
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import date, timedelta

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

OUT = Path(__file__).parent


# ─── helpers ──────────────────────────────────────────────────────────────────

def rdate(start: date, end: date) -> date:
    return start + timedelta(days=random.randint(0, (end - start).days))

def seq_id(prefix: str, n: int, width: int = 7) -> list:
    return [f"{prefix}{str(i+1).zfill(width)}" for i in range(n)]


# ══════════════════════════════════════════════════════════════════════════════
# 1. Customer Accounts  (500 rows, 9 cols)
# ══════════════════════════════════════════════════════════════════════════════

def gen_customer_accounts(n=500):
    account_types = ["Savings", "Checking", "Premium", "Business"]
    statuses      = ["Active", "Active", "Active", "Dormant", "Closed", "Suspended"]
    countries     = ["USA", "GBR", "FRA", "DEU", "ESP", "ITA", "NLD"]

    rows = []
    for i in range(n):
        acct_type = random.choice(account_types)
        # Premium requires credit_score >= 700
        if acct_type == "Premium":
            credit_score = random.randint(700, 850)
            balance = round(random.uniform(10_000, 500_000), 2)
        elif acct_type == "Business":
            credit_score = random.randint(600, 850)
            balance = round(random.uniform(5_000, 1_000_000), 2)
        else:
            credit_score = random.randint(300, 850)
            balance = round(random.uniform(0, 50_000), 2)

        rows.append({
            "customer_id":   f"CA-{str(i+1).zfill(7)}",
            "account_type":  acct_type,
            "account_status": random.choice(statuses),
            "balance":        balance,
            "credit_score":   credit_score,
            "age":            random.randint(18, 90),
            "country":        random.choice(countries),
            "num_products":   random.randint(1, 8),
            "months_tenure":  random.randint(1, 360),
        })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 2. Insurance Claims  (1000 rows, 14 cols)
# ══════════════════════════════════════════════════════════════════════════════

def gen_insurance_claims(n=1000):
    claim_types = ["Auto", "Property", "Medical", "Liability", "Life"]
    statuses    = ["Open", "Under Review", "Approved", "Rejected", "Settled"]

    rows = []
    base = date(2022, 1, 1)
    for i in range(n):
        incident_date   = rdate(base, date(2024, 6, 30))
        claim_date      = incident_date + timedelta(days=random.randint(0, 30))
        status          = random.choice(statuses)
        settlement_date = (
            claim_date + timedelta(days=random.randint(1, 365))
            if status == "Settled" else None
        )
        policy_limit = random.choice([50_000, 100_000, 250_000, 500_000, 1_000_000])
        deductible   = random.choice([500, 1_000, 2_500, 5_000])
        claim_amount = round(random.uniform(deductible, min(policy_limit, 300_000)), 2)

        # approved <= claim_amount AND <= (policy_limit - deductible)
        max_approved = min(claim_amount, policy_limit - deductible)
        approved_amount = (
            round(random.uniform(0, max_approved), 2)
            if status in ("Approved", "Settled")
            else 0.0
        )
        days_to_settle = (
            (settlement_date - claim_date).days if settlement_date else None
        )
        rows.append({
            "claim_id":         f"CLM-{str(i+1).zfill(8)}",
            "policy_id":        f"POL-{str(random.randint(1,200)).zfill(6)}",
            "claim_type":       random.choice(claim_types),
            "incident_date":    incident_date.isoformat(),
            "claim_date":       claim_date.isoformat(),
            "settlement_date":  settlement_date.isoformat() if settlement_date else None,
            "policy_limit":     policy_limit,
            "deductible":       deductible,
            "claim_amount":     claim_amount,
            "approved_amount":  approved_amount,
            "status":           status,
            "fraud_score":      round(random.uniform(0, 1), 4),
            "adjuster_id":      f"ADJ-{str(random.randint(1,50)).zfill(4)}",
            "days_to_settle":   days_to_settle,
        })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 3. AML Transaction Monitoring  (1500 rows, 17 cols)
# ══════════════════════════════════════════════════════════════════════════════

def gen_aml_monitoring(n=1500):
    alert_types  = ["Structuring", "Round-Dollar", "Velocity",
                    "Unusual-Geography", "PEP-Related", "Sanctions-Hit"]
    txn_types    = ["Wire", "ACH", "Cash", "SWIFT", "Internal-Transfer"]
    inv_statuses = ["Not Started", "In Progress", "Completed", "Escalated"]
    countries    = ["USA", "GBR", "DEU", "FRA", "UAE", "SGP", "HKG",
                    "RUS", "CHN", "BRA", "MEX", "NGA"]

    rows = []
    base = date(2023, 1, 1)
    for i in range(n):
        alert_type  = random.choice(alert_types)
        txn_date    = rdate(base, date(2024, 12, 31))
        alert_date  = txn_date + timedelta(days=random.randint(0, 5))
        inv_status  = random.choice(inv_statuses)
        days_open   = random.randint(0, 180)

        # Sanctions-Hit requires risk_score >= 75
        if alert_type == "Sanctions-Hit":
            risk_score = random.randint(75, 100)
        else:
            risk_score = random.randint(0, 100)

        # SAR only when investigation Completed
        sar_filed = (inv_status == "Completed") and random.random() < 0.35

        rows.append({
            "alert_id":             f"ALT-{str(i+1).zfill(8)}",
            "transaction_id":       f"TXN-{str(i+1).zfill(9)}",
            "alert_date":           alert_date.isoformat(),
            "transaction_date":     txn_date.isoformat(),
            "customer_id":          f"CUS-{str(random.randint(1,500)).zfill(6)}",
            "transaction_amount":   round(random.uniform(1_000, 5_000_000), 2),
            "transaction_currency": random.choice(["USD", "EUR", "GBP", "AED", "SGD"]),
            "transaction_type":     random.choice(txn_types),
            "originating_country":  random.choice(countries),
            "destination_country":  random.choice(countries),
            "risk_score":           risk_score,
            "alert_type":           alert_type,
            "alert_status":         random.choice(["Open", "Closed", "Escalated"]),
            "investigation_status": inv_status,
            "days_open":            days_open,
            "assigned_analyst":     f"ANA-{str(random.randint(1,30)).zfill(3)}",
            "sar_filed":            sar_filed,
        })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Interest Rate Swap (IRS)  (300 rows, 16 cols)
# ══════════════════════════════════════════════════════════════════════════════

# Currency ↔ floating index mapping
CCY_INDEX = {
    "USD": "SOFR",
    "EUR": "EURIBOR",
    "GBP": "SONIA",
    "JPY": "TONA",
    "CAD": "CORRA",
}
# SOFR standard → Semi-Annual
INDEX_FREQ = {
    "SOFR":    "Semi-Annual",
    "EURIBOR": random.choice(["Quarterly", "Semi-Annual"]),
    "SONIA":   "Quarterly",
    "TONA":    "Semi-Annual",
    "CORRA":   "Quarterly",
}

def gen_irs_trades(n=300):
    desks    = ["Rates-NY", "Rates-LDN", "Rates-PAR", "Rates-HK", "Rates-TKY"]
    entities = ["CACIB-NY", "CACIB-LDN", "CACIB-PAR"]
    statuses = ["LIVE", "LIVE", "LIVE", "MATURED", "CANCELLED", "NOVATED"]
    day_counts = ["ACT/360", "ACT/365", "30/360"]
    tenors   = [1, 2, 3, 5, 7, 10, 15, 20, 30]

    rows = []
    base = date(2020, 1, 1)
    for i in range(n):
        ccy           = random.choice(list(CCY_INDEX.keys()))
        float_idx     = CCY_INDEX[ccy]
        pay_freq      = "Semi-Annual" if float_idx == "SOFR" else random.choice(["Quarterly", "Semi-Annual", "Annual"])
        tenor_y       = random.choice(tenors)
        trade_date    = rdate(base, date(2024, 6, 30))
        effective     = trade_date + timedelta(days=random.randint(0, 5))
        maturity      = date(effective.year + tenor_y, effective.month, effective.day)

        rows.append({
            "trade_id":             f"IRS-{str(i+1).zfill(8)}",
            "trade_date":           trade_date.isoformat(),
            "effective_date":       effective.isoformat(),
            "maturity_date":        maturity.isoformat(),
            "notional_amount":      round(random.uniform(1_000_000, 500_000_000), -3),
            "currency":             ccy,
            "fixed_rate":           round(random.uniform(0.001, 0.08), 5),
            "floating_index":       float_idx,
            "payment_frequency":    pay_freq,
            "day_count_convention": random.choice(day_counts),
            "counterparty_id":      f"CTR-{str(random.randint(1,200)).zfill(6)}",
            "internal_desk":        random.choice(desks),
            "direction":            random.choice(["PAY", "RECEIVE"]),
            "status":               random.choice(statuses),
            "booking_entity":       random.choice(entities),
            "tenor_years":          tenor_y,
        })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 5. Credit Default Swap (CDS)  (300 rows, 15 cols)
# ══════════════════════════════════════════════════════════════════════════════

RATING_SPREAD = {
    "AAA": (5,   50),
    "AA":  (10,  60),
    "A":   (30, 120),
    "BBB": (80, 250),
    "BB":  (200, 500),
    "B":   (350, 800),
    "CCC": (600, 2000),
}
REFERENCE_ENTITIES = [
    "Deutsche Bank AG", "BNP Paribas SA", "Volkswagen AG", "Ford Motor Co",
    "Netflix Inc", "Pemex", "Turkey Republic", "Brazil Federal Govt",
    "Tesco PLC", "ArcelorMittal SA", "Sprint Communications",
    "Lufthansa AG", "Carnival Corp", "WeWork Companies",
]

def gen_cds_trades(n=300):
    restruc_clauses = ["CR", "MR", "MM", "XR"]
    seniorities     = ["Senior Unsecured", "Subordinated", "Senior Secured"]
    currencies      = ["USD", "EUR", "GBP"]
    statuses        = ["LIVE", "LIVE", "MATURED", "CANCELLED"]
    desks           = ["Credit-NY", "Credit-LDN", "Credit-PAR"]

    party_pool = [f"CTR-{str(i).zfill(6)}" for i in range(1, 101)]

    rows = []
    base = date(2020, 1, 1)
    for i in range(n):
        rating      = random.choice(list(RATING_SPREAD.keys()))
        lo, hi      = RATING_SPREAD[rating]
        spread_bps  = random.randint(lo, hi)
        trade_date  = rdate(base, date(2024, 6, 30))
        effective   = trade_date + timedelta(days=2)
        # min tenor 1Y
        tenor_months = random.choice([12, 24, 36, 60, 84, 120])
        maturity    = date(
            effective.year + tenor_months // 12,
            effective.month,
            effective.day
        )
        # protection_buyer ≠ protection_seller
        buyer, seller = random.sample(party_pool, 2)
        notional    = round(random.randint(2, 400) * 500_000, 0)

        rows.append({
            "trade_id":            f"CDS-{str(i+1).zfill(8)}",
            "trade_date":          trade_date.isoformat(),
            "effective_date":      effective.isoformat(),
            "maturity_date":       maturity.isoformat(),
            "reference_entity":    random.choice(REFERENCE_ENTITIES),
            "reference_obligation": f"ISIN-{random.randint(100000,999999)}",
            "credit_rating":       rating,
            "spread_bps":          spread_bps,
            "notional_amount":     notional,
            "currency":            random.choice(currencies),
            "protection_buyer":    buyer,
            "protection_seller":   seller,
            "restructuring_clause": random.choice(restruc_clauses),
            "seniority":           random.choice(seniorities),
            "status":              random.choice(statuses),
        })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 6. Total Return Swap (TRS)  (300 rows, 15 cols)
# ══════════════════════════════════════════════════════════════════════════════

ASSET_ID_MAP = {
    "Bond":  lambda: f"{''.join(random.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ',k=2))}{random.randint(1000000000,9999999999)}",
    "Loan":  lambda: f"LN-{random.randint(100000,999999)}",
    "Index": lambda: f"IDX-{''.join(random.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ',k=random.randint(3,6)))}",
}

def gen_trs_trades(n=300):
    asset_types    = ["Bond", "Loan", "Index"]
    funding_indices = ["SOFR", "EURIBOR", "SONIA"]
    reset_freqs    = ["Monthly", "Quarterly"]
    currencies     = ["USD", "EUR", "GBP"]
    statuses       = ["LIVE", "LIVE", "MATURED", "TERMINATED"]
    desks          = ["StructFin-NY", "StructFin-LDN", "StructFin-PAR"]
    party_pool     = [f"PTY-{str(i).zfill(5)}" for i in range(1, 80)]

    rows = []
    base = date(2021, 1, 1)
    for i in range(n):
        asset_type    = random.choice(asset_types)
        asset_id      = ASSET_ID_MAP[asset_type]()
        trade_date    = rdate(base, date(2024, 6, 30))
        effective     = trade_date + timedelta(days=random.randint(0, 3))
        # max 5Y tenor
        tenor_months  = random.choice([6, 12, 24, 36, 48, 60])
        maturity = effective + timedelta(days=tenor_months * 30)
        ret_payer, fund_payer = random.sample(party_pool, 2)

        rows.append({
            "trade_id":          f"TRS-{str(i+1).zfill(8)}",
            "trade_date":        trade_date.isoformat(),
            "effective_date":    effective.isoformat(),
            "maturity_date":     maturity.isoformat(),
            "reference_asset_type": asset_type,
            "reference_asset_id":   asset_id,
            "notional_amount":   round(random.uniform(5_000_000, 1_000_000_000), -3),
            "currency":          random.choice(currencies),
            "trs_spread_bps":    random.randint(-50, 200),
            "funding_rate_index": random.choice(funding_indices),
            "reset_frequency":   random.choice(reset_freqs),
            "return_leg_payer":  ret_payer,
            "funding_leg_payer": fund_payer,
            "initial_price":     round(random.uniform(50, 150), 4),
            "status":            random.choice(statuses),
        })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 7. Equity Swap  (300 rows, 14 cols)
# ══════════════════════════════════════════════════════════════════════════════

INDEX_UNDERLYINGS   = ["SPX", "SX5E", "UKX", "NKY", "HSI", "DAX", "CAC"]
SINGLE_NAME_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "JPM", "BAC",
    "LVMH", "SAP", "SAN", "AXA", "BNP", "DBK", "HSBA",
]

def gen_equity_swaps(n=300):
    underlying_types = ["Single-Name", "Index", "Basket"]
    reset_freqs      = ["Monthly", "Quarterly", "Annual"]
    funding_indices  = ["SOFR", "EURIBOR", "SONIA"]
    currencies       = ["USD", "EUR", "GBP"]
    statuses         = ["LIVE", "LIVE", "MATURED", "TERMINATED"]
    party_pool       = [f"CTR-{str(i).zfill(6)}" for i in range(1, 150)]

    rows = []
    base = date(2021, 6, 1)
    for i in range(n):
        u_type = random.choice(underlying_types)

        if u_type == "Index":
            u_id  = random.choice(INDEX_UNDERLYINGS)
            div_t = "Excluded"          # index → no pass-through
        elif u_type == "Single-Name":
            u_id  = random.choice(SINGLE_NAME_TICKERS)
            div_t = random.choice(["Pass-Through", "Excluded"])
        else:  # Basket
            u_id  = f"BSK-{str(random.randint(1,50)).zfill(4)}"
            div_t = "Excluded"

        trade_date = rdate(base, date(2024, 6, 30))
        effective  = trade_date + timedelta(days=random.randint(0, 3))
        # 3 months to 3 years
        tenor_days = random.randint(90, 1095)
        maturity   = effective + timedelta(days=tenor_days)

        rows.append({
            "trade_id":            f"EQS-{str(i+1).zfill(8)}",
            "trade_date":          trade_date.isoformat(),
            "effective_date":      effective.isoformat(),
            "maturity_date":       maturity.isoformat(),
            "underlying_type":     u_type,
            "underlying_id":       u_id,
            "equity_leg_direction": random.choice(["Long", "Short"]),
            "notional_amount":     round(random.uniform(500_000, 200_000_000), -3),
            "currency":            random.choice(currencies),
            "dividend_treatment":  div_t,
            "reset_frequency":     random.choice(reset_freqs),
            "funding_rate_index":  random.choice(funding_indices),
            "counterparty_id":     random.choice(party_pool),
            "status":              random.choice(statuses),
        })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

DATASETS = [
    ("customer_accounts", gen_customer_accounts),
    ("insurance_claims",  gen_insurance_claims),
    ("aml_monitoring",    gen_aml_monitoring),
    ("irs_trades",        gen_irs_trades),
    ("cds_trades",        gen_cds_trades),
    ("trs_trades",        gen_trs_trades),
    ("equity_swap_trades",gen_equity_swaps),
]

if __name__ == "__main__":
    for folder, fn in DATASETS:
        df = fn()
        out_path = OUT / folder / "data.csv"
        df.to_csv(out_path, index=False)
        print(f"  {folder:25s} {len(df):5d} rows  {len(df.columns):2d} cols → {out_path}")
    print("Done.")
