#!/usr/bin/env python3
"""
Create a comprehensive banking test dataset that will test all 7 high-priority constraints.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def create_banking_test_dataset():
    """Create a banking dataset with intentional violations for all 7 high-priority constraints."""

    print("Creating comprehensive banking test dataset...")

    np.random.seed(42)
    random.seed(42)

    # Define core data parameters
    n_branches = 8
    n_customers_per_branch = 15
    n_accounts_per_customer = 2
    total_rows = n_branches * n_customers_per_branch * n_accounts_per_customer

    data = []

    # Valid reference data
    valid_branches = ['NYC-001', 'NYC-002', 'CHI-001', 'CHI-002', 'LA-001', 'LA-002', 'MIA-001', 'MIA-002']
    valid_regions = ['North', 'South', 'East', 'West']
    valid_account_types = ['checking', 'savings', 'credit', 'investment']
    valid_statuses = ['active', 'inactive', 'suspended', 'closed']

    # Create base dataset
    for branch_idx, branch_id in enumerate(valid_branches):
        # Each branch should have exactly 15 customers (GROUP_CARDINALITY constraint)
        for customer_idx in range(n_customers_per_branch):
            customer_id = f"{branch_id}-C{customer_idx:03d}"

            # Each customer should have exactly 2 accounts
            for account_idx in range(n_accounts_per_customer):
                account_id = f"{customer_id}-A{account_idx}"

                # Create record
                record = {
                    'account_id': account_id,
                    'customer_id': customer_id,
                    'branch_id': branch_id,
                    'region': valid_regions[branch_idx % len(valid_regions)],
                    'account_type': np.random.choice(valid_account_types),
                    'status': np.random.choice(valid_statuses),
                    'balance': np.random.uniform(100, 50000),
                    'credit_limit': np.random.uniform(1000, 10000),
                    'last_transaction_date': datetime.now() - timedelta(days=np.random.randint(1, 365)),
                    'risk_score': np.random.uniform(0.1, 0.9),
                    'compliance_flag': np.random.choice([True, False]),
                    'kyc_verified': np.random.choice([True, False]),
                    'notes': np.random.choice(['', 'VIP customer', 'Under review', None])
                }
                data.append(record)

    df = pd.DataFrame(data)

    print(f"Created base dataset: {len(df)} rows")

    # Now introduce intentional violations for each constraint type
    violations_introduced = 0

    # 1. GROUP_CARDINALITY violations - some branches have wrong number of customers
    print("\n1. Introducing GROUP_CARDINALITY violations...")
    # Add extra customers to first branch
    extra_customers = 3
    for i in range(extra_customers):
        customer_id = f"{valid_branches[0]}-EXTRA{i:03d}"
        for account_idx in range(2):
            account_id = f"{customer_id}-A{account_idx}"
            record = {
                'account_id': account_id,
                'customer_id': customer_id,
                'branch_id': valid_branches[0],
                'region': valid_regions[0],
                'account_type': np.random.choice(valid_account_types),
                'status': np.random.choice(valid_statuses),
                'balance': np.random.uniform(100, 50000),
                'credit_limit': np.random.uniform(1000, 10000),
                'last_transaction_date': datetime.now() - timedelta(days=np.random.randint(1, 365)),
                'risk_score': np.random.uniform(0.1, 0.9),
                'compliance_flag': np.random.choice([True, False]),
                'kyc_verified': np.random.choice([True, False]),
                'notes': np.random.choice(['', 'VIP customer', 'Under review', None])
            }
            df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
            violations_introduced += 1

    # Remove some customers from last branch
    last_branch_mask = df['branch_id'] == valid_branches[-1]
    last_branch_customers = df[last_branch_mask]['customer_id'].unique()
    customers_to_remove = last_branch_customers[:2]  # Remove 2 customers (4 accounts)
    for customer in customers_to_remove:
        df = df[df['customer_id'] != customer]
        violations_introduced += 2  # 2 accounts per customer

    print(f"   Added {extra_customers * 2} extra accounts, removed {len(customers_to_remove) * 2} accounts")

    # 2. CATEGORY_MAP violations - region should map to branch correctly
    print("\n2. Introducing CATEGORY_MAP violations...")
    # NYC branches should be in 'North' region, but we'll add some violations
    nyc_branches_mask = df['branch_id'].str.startswith('NYC')
    violation_indices = df[nyc_branches_mask].sample(10, random_state=42).index
    df.loc[violation_indices, 'region'] = 'South'  # Wrong region for NYC
    violations_introduced += len(violation_indices)
    print(f"   Created {len(violation_indices)} region mapping violations")

    # 3. GLOBAL_PROPORTION_HARD violations - account type distribution should be specific
    print("\n3. Introducing GLOBAL_PROPORTION_HARD violations...")
    # Target: 40% checking, 30% savings, 20% credit, 10% investment
    # But we'll skew it heavily towards checking
    checking_mask = df['account_type'] == 'checking'
    other_mask = ~checking_mask
    # Convert 50% of non-checking to checking
    convert_indices = df[other_mask].sample(int(len(df[other_mask]) * 0.5), random_state=42).index
    df.loc[convert_indices, 'account_type'] = 'checking'
    violations_introduced += len(convert_indices)
    print(f"   Skewed distribution - converted {len(convert_indices)} accounts to checking")

    # 4. COVERAGE_REQUIRED violations - all regions must be represented
    print("\n4. Introducing COVERAGE_REQUIRED violations...")
    # Remove all 'West' region entries
    west_mask = df['region'] == 'West'
    west_count = west_mask.sum()
    df.loc[west_mask, 'region'] = 'North'  # Convert West to North
    violations_introduced += west_count
    print(f"   Removed 'West' region coverage - {west_count} violations")

    # 5. GROUP_EXISTS_IN_SET violations - only certain statuses allowed per account type
    print("\n5. Introducing GROUP_EXISTS_IN_SET violations...")
    # Credit accounts should only have 'active' or 'suspended' status
    credit_mask = df['account_type'] == 'credit'
    violation_indices = df[credit_mask].sample(8, random_state=42).index
    df.loc[violation_indices, 'status'] = 'closed'  # Invalid status for credit accounts
    violations_introduced += len(violation_indices)
    print(f"   Created {len(violation_indices)} invalid status violations for credit accounts")

    # 6. FIXED_NULL_COMBINATIONS violations - specific null patterns required
    print("\n6. Introducing FIXED_NULL_COMBINATIONS violations...")
    # Rule: Either both compliance_flag and kyc_verified are null, or both are not null
    # Create violations where only one is null
    violation_count = 0
    for idx in df.sample(15, random_state=42).index:
        if np.random.choice([True, False]):
            df.at[idx, 'compliance_flag'] = None  # Only compliance_flag is null
            df.at[idx, 'kyc_verified'] = True
        else:
            df.at[idx, 'compliance_flag'] = True
            df.at[idx, 'kyc_verified'] = None   # Only kyc_verified is null
        violation_count += 1
    violations_introduced += violation_count
    print(f"   Created {violation_count} null pattern violations")

    # 7. DUPLICATE_POLICY violations - account_id should be unique
    print("\n7. Introducing DUPLICATE_POLICY violations...")
    # Create duplicate account_ids
    duplicate_count = 8
    existing_accounts = df['account_id'].sample(duplicate_count, random_state=42).tolist()
    for account_id in existing_accounts:
        # Create a duplicate row
        original_row = df[df['account_id'] == account_id].iloc[0].copy()
        original_row['balance'] += 1000  # Slightly different data
        df = pd.concat([df, pd.DataFrame([original_row])], ignore_index=True)
    violations_introduced += duplicate_count
    print(f"   Created {duplicate_count} duplicate account_id violations")

    # Final dataset statistics
    print(f"\n=== DATASET SUMMARY ===")
    print(f"Total rows: {len(df)}")
    print(f"Total violations introduced: {violations_introduced}")
    print(f"Branches: {df['branch_id'].nunique()}")
    print(f"Customers: {df['customer_id'].nunique()}")
    print(f"Account types: {df['account_type'].value_counts().to_dict()}")
    print(f"Regions: {df['region'].value_counts().to_dict()}")
    print(f"Statuses: {df['status'].value_counts().to_dict()}")

    # Check violations
    print(f"\n=== VIOLATION COUNTS ===")

    # 1. GROUP_CARDINALITY: Each branch should have exactly 15 customers
    customers_per_branch = df.groupby('branch_id')['customer_id'].nunique()
    cardinality_violations = (customers_per_branch != 15).sum()
    print(f"1. GROUP_CARDINALITY violations: {cardinality_violations} branches with wrong customer count")

    # 2. CATEGORY_MAP: NYC branches should be in North region
    nyc_region_violations = df[df['branch_id'].str.startswith('NYC') & (df['region'] != 'North')].shape[0]
    print(f"2. CATEGORY_MAP violations: {nyc_region_violations} NYC accounts in wrong region")

    # 3. GLOBAL_PROPORTION_HARD: Target distribution not met
    checking_pct = (df['account_type'] == 'checking').mean()
    print(f"3. GLOBAL_PROPORTION_HARD violations: {checking_pct:.1%} checking (target: 40%)")

    # 4. COVERAGE_REQUIRED: All regions should be present
    missing_regions = set(valid_regions) - set(df['region'].unique())
    print(f"4. COVERAGE_REQUIRED violations: Missing regions: {missing_regions}")

    # 5. GROUP_EXISTS_IN_SET: Credit accounts with invalid status
    invalid_credit_status = df[(df['account_type'] == 'credit') & (~df['status'].isin(['active', 'suspended']))].shape[0]
    print(f"5. GROUP_EXISTS_IN_SET violations: {invalid_credit_status} credit accounts with invalid status")

    # 6. FIXED_NULL_COMBINATIONS: Mismatched null patterns
    compliance_null = df['compliance_flag'].isnull()
    kyc_null = df['kyc_verified'].isnull()
    null_pattern_violations = (compliance_null != kyc_null).sum()
    print(f"6. FIXED_NULL_COMBINATIONS violations: {null_pattern_violations} mismatched null patterns")

    # 7. DUPLICATE_POLICY: Duplicate account_ids
    duplicate_violations = df['account_id'].duplicated().sum()
    print(f"7. DUPLICATE_POLICY violations: {duplicate_violations} duplicate account_ids")

    # Save dataset
    output_file = 'banking_test_dataset_7_constraints.csv'
    df.to_csv(output_file, index=False)
    print(f"\nDataset saved to: {output_file}")

    return df

if __name__ == "__main__":
    dataset = create_banking_test_dataset()
    print("\n✅ Banking test dataset created successfully!")