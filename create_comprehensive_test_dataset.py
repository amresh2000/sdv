#!/usr/bin/env python3
"""
Create comprehensive test dataset with violations for 20+ constraints.
Designed to test all new Phase 1 constraints plus existing ones.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def create_comprehensive_banking_dataset():
    """Create a comprehensive banking dataset with intentional constraint violations."""

    np.random.seed(42)
    random.seed(42)

    print("Creating comprehensive banking test dataset...")

    # Base configuration
    n_rows = 200  # Larger dataset for complex testing
    n_branches = 12  # More branches for group constraints
    n_customers = 180  # Intentionally wrong for GROUP_CARDINALITY violations

    # Branch configuration with regional mapping
    branches = [
        # North Region (should have 4 branches)
        "NYC-001", "NYC-002", "NYC-003",
        "CHI-001", "CHI-002",
        # South Region (should have 3 branches)
        "MIA-001", "MIA-002", "ATL-001",
        # West Region (should have 3 branches)
        "LA-001", "LA-002", "SF-001",
        # East Region (should have 2 branches)
        "BOS-001", "DC-001"
    ]

    # Account types with proportions (will be violated)
    account_types = ["checking", "savings", "credit", "investment", "business", "student"]

    # Create base dataframe
    data = {
        "account_id": [f"ACC-{str(i).zfill(6)}" for i in range(1, n_rows + 1)],
        "customer_id": [f"CUST-{str(i % n_customers + 1).zfill(5)}" for i in range(n_rows)],
        "branch_id": [random.choice(branches) for _ in range(n_rows)],
        "account_type": np.random.choice(account_types, n_rows, p=[0.45, 0.25, 0.15, 0.08, 0.05, 0.02]),  # Violates proportions
    }

    df = pd.DataFrame(data)

    # Add region mapping (with some violations)
    def get_region(branch_id):
        if branch_id.startswith(("NYC", "CHI")):
            return "North"
        elif branch_id.startswith(("MIA", "ATL")):
            return "South"
        elif branch_id.startswith(("LA", "SF")):
            return "West"
        elif branch_id.startswith(("BOS", "DC")):
            return "East"
        return "Unknown"

    df["region"] = df["branch_id"].apply(get_region)

    # Introduce region violations (10% wrong mappings)
    violation_mask = np.random.random(len(df)) < 0.1
    wrong_regions = np.random.choice(["North", "South", "East", "West"], violation_mask.sum())
    df.loc[violation_mask, "region"] = wrong_regions

    # Add status with violations for GROUP_EXISTS_IN_SET
    def get_status(account_type):
        if account_type == "credit":
            # Credit accounts should only be 'active' or 'suspended'
            # But we'll add violations
            return np.random.choice(["active", "suspended", "pending", "closed"], p=[0.6, 0.2, 0.1, 0.1])
        else:
            return np.random.choice(["active", "inactive", "pending", "closed"])

    df["status"] = df["account_type"].apply(get_status)

    # Add balance (for PRECISION_STEP violations)
    df["balance"] = np.random.normal(5000, 2000, n_rows)
    # Add precision violations - some balances with too many decimal places
    precision_violation_mask = np.random.random(n_rows) < 0.15
    df.loc[precision_violation_mask, "balance"] = df.loc[precision_violation_mask, "balance"] * 1.234567

    # Add interest_rate (for DIFFERENCE_BOUND violations)
    df["base_rate"] = np.random.uniform(0.01, 0.05, n_rows)
    df["applied_rate"] = df["base_rate"] + np.random.uniform(-0.002, 0.01, n_rows)  # Should be within bounds
    # Add violations where difference is too large
    diff_violation_mask = np.random.random(n_rows) < 0.1
    df.loc[diff_violation_mask, "applied_rate"] = df.loc[diff_violation_mask, "base_rate"] + np.random.uniform(0.02, 0.05, diff_violation_mask.sum())

    # Add account opening and closing dates (for TIME_GAP_RANGE violations)
    start_date = datetime(2020, 1, 1)
    df["account_opened"] = [start_date + timedelta(days=random.randint(0, 1000)) for _ in range(n_rows)]

    # Add account_closed with some violations
    def get_close_date(open_date):
        if random.random() < 0.3:  # 30% closed accounts
            days_open = random.randint(1, 1200)  # Some will violate min/max gap
            return open_date + timedelta(days=days_open)
        return None

    df["account_closed"] = df["account_opened"].apply(get_close_date)

    # Add binary columns for AT_LEAST_ONE_TRUE and AT_MOST_ONE_TRUE violations
    df["has_online_banking"] = np.random.choice([True, False], n_rows, p=[0.8, 0.2])
    df["has_mobile_app"] = np.random.choice([True, False], n_rows, p=[0.7, 0.3])
    df["has_phone_support"] = np.random.choice([True, False], n_rows, p=[0.9, 0.1])

    # Add violations where no services are enabled (violates AT_LEAST_ONE_TRUE)
    no_service_mask = np.random.random(n_rows) < 0.05
    df.loc[no_service_mask, ["has_online_banking", "has_mobile_app", "has_phone_support"]] = False

    # Add exclusive service flags for AT_MOST_ONE_TRUE
    df["is_premium"] = np.random.choice([True, False], n_rows, p=[0.15, 0.85])
    df["is_vip"] = np.random.choice([True, False], n_rows, p=[0.05, 0.95])
    df["is_corporate"] = np.random.choice([True, False], n_rows, p=[0.08, 0.92])

    # Add violations where multiple exclusive flags are true
    multi_flag_mask = np.random.random(n_rows) < 0.08
    df.loc[multi_flag_mask, ["is_premium", "is_vip"]] = True

    # Add account_number with LENGTH_PATTERN violations
    def generate_account_number():
        if random.random() < 0.12:  # 12% violations
            # Wrong length or missing prefix
            return f"{random.randint(100000, 999999)}"
        else:
            # Correct format: ACC-XXXXXX
            return f"ACC-{random.randint(100000, 999999)}"

    df["account_number"] = [generate_account_number() for _ in range(n_rows)]

    # Add blacklisted values for VALUE_NOT_IN_SET
    risk_categories = ["LOW", "MEDIUM", "HIGH", "CRITICAL", "BLACKLISTED", "SANCTIONED"]
    df["risk_category"] = np.random.choice(risk_categories[:4], n_rows, p=[0.4, 0.35, 0.2, 0.05])
    # Add violations with blacklisted values
    blacklist_mask = np.random.random(n_rows) < 0.03
    df.loc[blacklist_mask, "risk_category"] = np.random.choice(["BLACKLISTED", "SANCTIONED"], blacklist_mask.sum())

    # Add compliance fields for FIXED_NULL_COMBINATIONS
    df["compliance_flag"] = np.random.choice([True, False, None], n_rows, p=[0.7, 0.1, 0.2])
    df["kyc_verified"] = np.random.choice([True, False, None], n_rows, p=[0.7, 0.1, 0.2])
    # Add violations where null patterns don't match
    null_violation_mask = np.random.random(n_rows) < 0.15
    df.loc[null_violation_mask, "compliance_flag"] = df.loc[null_violation_mask, "compliance_flag"].fillna(True)
    # Keep kyc_verified as null to create mismatch

    # Add duplicate account IDs for UNIQUE/DUPLICATE_POLICY violations
    duplicate_mask = np.random.random(n_rows) < 0.02
    if duplicate_mask.sum() > 0:
        duplicate_accounts = df.loc[duplicate_mask, "account_id"].tolist()[:5]
        for i, dup_id in enumerate(duplicate_accounts):
            if i < len(duplicate_accounts) - 1:
                df.iloc[np.where(duplicate_mask)[0][i+1], df.columns.get_loc("account_id")] = dup_id

    # Add transaction volume for MONOTONIC_WITHIN_GROUP violations
    df["transaction_sequence"] = df.groupby("customer_id").cumcount() + 1
    df["transaction_amount"] = np.random.uniform(10, 1000, n_rows)

    # Add violations where amounts are not monotonic within customer
    monotonic_violation_mask = np.random.random(n_rows) < 0.1
    df.loc[monotonic_violation_mask, "transaction_amount"] = df.loc[monotonic_violation_mask, "transaction_amount"] * 0.5

    # Add GROUP_QUOTA violations for account types per branch
    # Some branches will have too many of certain account types

    # Add GROUP_ALL_DIFFERENT violations
    # Some customers will have identical profiles across multiple accounts
    profile_violation_customers = df["customer_id"].unique()[:10]
    for customer in profile_violation_customers:
        customer_mask = df["customer_id"] == customer
        if customer_mask.sum() > 1:
            # Make all accounts for this customer identical in risk_category and status
            first_risk = df.loc[customer_mask, "risk_category"].iloc[0]
            first_status = df.loc[customer_mask, "status"].iloc[0]
            df.loc[customer_mask, "risk_category"] = first_risk
            df.loc[customer_mask, "status"] = first_status

    print(f"✅ Created dataset with {len(df)} rows and {len(df.columns)} columns")
    print(f"   Branches: {df['branch_id'].nunique()} unique")
    print(f"   Customers: {df['customer_id'].nunique()} unique")
    print(f"   Account types: {df['account_type'].nunique()} unique")
    print(f"   Regions: {df['region'].unique()}")

    # Add violation summary
    print(f"\n📊 Intentional violations summary:")
    print(f"   • Customer cardinality per branch: {df.groupby('branch_id')['customer_id'].nunique().describe()}")
    print(f"   • Account type proportions: {df['account_type'].value_counts(normalize=True).round(3).to_dict()}")
    print(f"   • Status violations in credit accounts: {df[(df['account_type'] == 'credit') & (~df['status'].isin(['active', 'suspended']))].shape[0]}")
    print(f"   • Precision violations (>2 decimal places): {(df['balance'] % 0.01 > 0.001).sum()}")
    pattern = r'ACC-\d{6}'
    print(f"   • Account number format violations: {(~df['account_number'].str.match(pattern)).sum()}")
    print(f"   • Blacklisted risk categories: {df['risk_category'].isin(['BLACKLISTED', 'SANCTIONED']).sum()}")
    print(f"   • Null pattern mismatches: {(df['compliance_flag'].isnull() != df['kyc_verified'].isnull()).sum()}")
    print(f"   • Duplicate account IDs: {df['account_id'].duplicated().sum()}")
    print(f"   • No service access: {((~df['has_online_banking']) & (~df['has_mobile_app']) & (~df['has_phone_support'])).sum()}")
    print(f"   • Multiple exclusive flags: {((df['is_premium']) & (df['is_vip'])).sum()}")

    return df

if __name__ == "__main__":
    # Create the dataset
    test_df = create_comprehensive_banking_dataset()

    # Save to CSV
    output_path = "comprehensive_banking_test_dataset.csv"
    test_df.to_csv(output_path, index=False)
    print(f"\n💾 Dataset saved to: {output_path}")

    print(f"\n🔍 Sample data:")
    print(test_df.head())

    print(f"\n📈 Dataset info:")
    print(test_df.info())