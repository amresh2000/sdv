#!/usr/bin/env python3
"""
Create Phase 3 test dataset with violations for new constraints:
- SUM_EQUALS
- GROUP_SUM_EQUALS
- LAG_RELATION_WITHIN_GROUP
- CHAINED_INEQUALITY
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def create_phase3_banking_dataset():
    """Create comprehensive banking dataset with Phase 3 constraint violations."""

    np.random.seed(42)
    random.seed(42)

    print("Creating Phase 3 banking test dataset...")

    # Base configuration
    n_rows = 150
    n_customers = 30  # Each customer will have multiple accounts/transactions

    # Create customer IDs with multiple accounts per customer
    customer_ids = []
    for i in range(n_rows):
        customer_num = (i % n_customers) + 1
        customer_ids.append(f"CUST-{str(customer_num).zfill(3)}")

    # Create base dataframe
    data = {
        "account_id": [f"ACC-{str(i).zfill(6)}" for i in range(1, n_rows + 1)],
        "customer_id": customer_ids,
        "account_type": np.random.choice(["checking", "savings", "credit", "investment"], n_rows),
    }

    df = pd.DataFrame(data)

    # Add branch assignment
    branches = ["NYC-001", "LA-001", "CHI-001", "MIA-001", "BOS-001"]
    df["branch_id"] = np.random.choice(branches, n_rows)

    print(f"✅ Created base dataset: {len(df)} rows, {len(df['customer_id'].unique())} customers")

    # === SUM_EQUALS Violations ===
    # Create individual balance components that should sum to total_balance
    print("\n📊 Adding SUM_EQUALS constraint data...")

    df["checking_balance"] = np.random.uniform(1000, 5000, n_rows)
    df["savings_balance"] = np.random.uniform(500, 3000, n_rows)
    df["investment_balance"] = np.random.uniform(0, 2000, n_rows)

    # Calculate correct total
    correct_total = df["checking_balance"] + df["savings_balance"] + df["investment_balance"]

    # Add violations - make some totals incorrect
    df["total_balance"] = correct_total.copy()
    violation_mask = np.random.random(n_rows) < 0.25  # 25% violations
    df.loc[violation_mask, "total_balance"] = df.loc[violation_mask, "total_balance"] * random.uniform(0.8, 1.3)

    sum_violations = (abs(df["total_balance"] - correct_total) > 1.0).sum()
    print(f"   SUM_EQUALS violations: {sum_violations}")

    # === GROUP_SUM_EQUALS Violations ===
    # Create monthly fees that should sum to annual fees per customer
    print("\n📊 Adding GROUP_SUM_EQUALS constraint data...")

    df["monthly_fee_jan"] = np.random.uniform(10, 50, n_rows)
    df["monthly_fee_feb"] = np.random.uniform(10, 50, n_rows)
    df["monthly_fee_mar"] = np.random.uniform(10, 50, n_rows)

    # Calculate correct annual fees per customer
    monthly_sum = df["monthly_fee_jan"] + df["monthly_fee_feb"] + df["monthly_fee_mar"]
    df["quarterly_fees"] = monthly_sum.copy()

    # Add group violations - make some customer quarterly fees incorrect
    for customer in df["customer_id"].unique():
        customer_mask = df["customer_id"] == customer
        if random.random() < 0.3:  # 30% of customers have violations
            # Make all accounts for this customer have wrong quarterly fees
            df.loc[customer_mask, "quarterly_fees"] = df.loc[customer_mask, "quarterly_fees"] * random.uniform(0.7, 1.4)

    # Count violations
    group_violations = 0
    for customer in df["customer_id"].unique():
        customer_data = df[df["customer_id"] == customer]
        expected = customer_data["monthly_fee_jan"] + customer_data["monthly_fee_feb"] + customer_data["monthly_fee_mar"]
        actual = customer_data["quarterly_fees"]
        group_violations += (abs(expected - actual) > 5.0).sum()

    print(f"   GROUP_SUM_EQUALS violations: {group_violations}")

    # === LAG_RELATION_WITHIN_GROUP Violations ===
    # Create transaction sequence with balance history per account
    print("\n📊 Adding LAG_RELATION_WITHIN_GROUP constraint data...")

    # Add sequence numbers and balance history
    df["transaction_sequence"] = 0
    df["balance_history"] = 0.0

    for customer in df["customer_id"].unique():
        customer_data = df[df["customer_id"] == customer].copy()
        customer_indices = customer_data.index

        # Create transaction sequence
        sequence_numbers = list(range(1, len(customer_data) + 1))
        df.loc[customer_indices, "transaction_sequence"] = sequence_numbers

        # Create balance history - should be non-decreasing (ge)
        base_balance = random.uniform(1000, 3000)
        balance_history = []

        for i in range(len(customer_data)):
            if i == 0:
                balance_history.append(base_balance)
            else:
                # Should increase or stay same, but add violations
                if random.random() < 0.2:  # 20% violations
                    # Decrease (violation)
                    new_balance = balance_history[-1] * random.uniform(0.7, 0.95)
                else:
                    # Increase or stay same (correct)
                    new_balance = balance_history[-1] * random.uniform(1.0, 1.1)
                balance_history.append(new_balance)

        df.loc[customer_indices, "balance_history"] = balance_history

    # Count lag violations
    lag_violations = 0
    for customer in df["customer_id"].unique():
        customer_data = df[df["customer_id"] == customer].sort_values("transaction_sequence")
        if len(customer_data) > 1:
            current = customer_data["balance_history"].iloc[1:]
            previous = customer_data["balance_history"].iloc[:-1].values
            lag_violations += (current.values < previous).sum()

    print(f"   LAG_RELATION_WITHIN_GROUP violations: {lag_violations}")

    # === CHAINED_INEQUALITY Violations ===
    # Create service tier rates that should be in ascending order
    print("\n📊 Adding CHAINED_INEQUALITY constraint data...")

    # Create service tier rates - should be bronze <= silver <= gold <= platinum
    base_rate = np.random.uniform(0.01, 0.03, n_rows)
    df["bronze_rate"] = base_rate
    df["silver_rate"] = base_rate * np.random.uniform(1.0, 1.5, n_rows)
    df["gold_rate"] = df["silver_rate"] * np.random.uniform(1.0, 1.5, n_rows)
    df["platinum_rate"] = df["gold_rate"] * np.random.uniform(1.0, 1.5, n_rows)

    # Add violations - make some chains incorrect
    violation_indices = np.random.choice(df.index, size=int(n_rows * 0.2), replace=False)
    for idx in violation_indices:
        # Randomly shuffle rates to create violations
        rates = [df.loc[idx, "bronze_rate"], df.loc[idx, "silver_rate"],
                df.loc[idx, "gold_rate"], df.loc[idx, "platinum_rate"]]
        random.shuffle(rates)
        df.loc[idx, ["bronze_rate", "silver_rate", "gold_rate", "platinum_rate"]] = rates

    # Count chain violations
    chain_violations = 0
    for idx in df.index:
        rates = [df.loc[idx, "bronze_rate"], df.loc[idx, "silver_rate"],
                df.loc[idx, "gold_rate"], df.loc[idx, "platinum_rate"]]
        is_sorted = all(rates[i] <= rates[i+1] for i in range(len(rates)-1))
        if not is_sorted:
            chain_violations += 1

    print(f"   CHAINED_INEQUALITY violations: {chain_violations}")

    # Add additional standard banking fields
    df["region"] = df["branch_id"].map({
        "NYC-001": "North", "CHI-001": "North",
        "LA-001": "West", "MIA-001": "South", "BOS-001": "East"
    })

    df["account_opened"] = [datetime(2023, 1, 1) + timedelta(days=random.randint(0, 365)) for _ in range(n_rows)]
    df["status"] = np.random.choice(["active", "inactive"], n_rows, p=[0.85, 0.15])

    # Summary
    print(f"\n✅ Phase 3 dataset created:")
    print(f"   Total rows: {len(df)}")
    print(f"   Unique customers: {df['customer_id'].nunique()}")
    print(f"   Constraint violations summary:")
    print(f"     • SUM_EQUALS: {sum_violations} rows")
    print(f"     • GROUP_SUM_EQUALS: {group_violations} rows")
    print(f"     • LAG_RELATION_WITHIN_GROUP: {lag_violations} rows")
    print(f"     • CHAINED_INEQUALITY: {chain_violations} rows")
    print(f"   Total Phase 3 violations: {sum_violations + group_violations + lag_violations + chain_violations}")

    return df

if __name__ == "__main__":
    # Create the dataset
    test_df = create_phase3_banking_dataset()

    # Save to CSV
    output_path = "phase3_banking_test_dataset.csv"
    test_df.to_csv(output_path, index=False)
    print(f"\n💾 Dataset saved to: {output_path}")

    print(f"\n🔍 Sample data:")
    print(test_df.head())

    print(f"\n📈 Dataset info:")
    print(test_df.info())