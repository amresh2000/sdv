#!/usr/bin/env python3
"""
Test individual implementations of the 7 high-priority constraints.
"""

import pandas as pd
import numpy as np
from src.sdv_pipeline.core.post_processor import PostProcessor
from src.sdv_pipeline.core.compiler import EnforcementAction

def test_individual_constraints():
    """Test each of the 7 high-priority constraints individually."""

    print("=" * 60)
    print("TESTING 7 HIGH-PRIORITY CONSTRAINTS INDIVIDUALLY")
    print("=" * 60)

    # Load the test dataset
    df = pd.read_csv('banking_test_dataset_7_constraints.csv')
    print(f"Loaded test dataset: {len(df)} rows, {len(df.columns)} columns")

    post_processor = PostProcessor(seed=42)

    # Test results summary
    test_results = {}

    # 1. Test GROUP_CARDINALITY
    print(f"\n" + "=" * 40)
    print("1. Testing GROUP_CARDINALITY")
    print("=" * 40)

    action = EnforcementAction(
        constraint_name="GROUP_CARDINALITY",
        stage=6,
        implementation="postprocessor",
        action_type="post_processor",
        params={
            "groupby_columns": ["branch_id"],
            "cardinality": 15,
            "id_column": "customer_id"
        }
    )

    # Count violations before
    customers_per_branch_before = df.groupby('branch_id')['customer_id'].nunique()
    violations_before = (customers_per_branch_before != 15).sum()

    result_df, stats = post_processor.enforcer.enforce_group_cardinality(df, action)

    # Count violations after
    customers_per_branch_after = result_df.groupby('branch_id')['customer_id'].nunique()
    violations_after = (customers_per_branch_after != 15).sum()

    print(f"Violations before: {violations_before} branches with wrong cardinality")
    print(f"Violations after: {violations_after} branches with wrong cardinality")
    print(f"Stats: {stats}")

    test_results["GROUP_CARDINALITY"] = {
        "before": violations_before,
        "after": violations_after,
        "stats": stats,
        "success": violations_after == 0
    }

    # 2. Test CATEGORY_MAP
    print(f"\n" + "=" * 40)
    print("2. Testing CATEGORY_MAP")
    print("=" * 40)

    action = EnforcementAction(
        constraint_name="CATEGORY_MAP",
        stage=3,
        implementation="postprocessor",
        action_type="post_processor",
        params={
            "driver_column": "branch_id",
            "dependent_column": "region",
            "category_map": {
                "NYC-001": "North",
                "NYC-002": "North",
                "CHI-001": "North",
                "CHI-002": "North",
                "LA-001": "West",
                "LA-002": "West",
                "MIA-001": "South",
                "MIA-002": "South"
            }
        }
    )

    # Count violations before - NYC branches in wrong region
    nyc_mask = df['branch_id'].str.startswith('NYC')
    violations_before = (df[nyc_mask]['region'] != 'North').sum()

    result_df, stats = post_processor.enforcer.enforce_category_map(df, action)

    # Count violations after
    nyc_mask_after = result_df['branch_id'].str.startswith('NYC')
    violations_after = (result_df[nyc_mask_after]['region'] != 'North').sum()

    print(f"NYC region violations before: {violations_before}")
    print(f"NYC region violations after: {violations_after}")
    print(f"Stats: {stats}")

    test_results["CATEGORY_MAP"] = {
        "before": violations_before,
        "after": violations_after,
        "stats": stats,
        "success": violations_after == 0
    }

    # 3. Test GLOBAL_PROPORTION_HARD
    print(f"\n" + "=" * 40)
    print("3. Testing GLOBAL_PROPORTION_HARD")
    print("=" * 40)

    action = EnforcementAction(
        constraint_name="GLOBAL_PROPORTION_HARD",
        stage=9,
        implementation="postprocessor",
        action_type="post_processor",
        params={
            "column": "account_type",
            "proportions": {
                "checking": 0.4,
                "savings": 0.3,
                "credit": 0.2,
                "investment": 0.1
            },
            "tolerance": 0.05
        }
    )

    # Check proportions before
    proportions_before = df['account_type'].value_counts(normalize=True)
    checking_before = proportions_before.get('checking', 0)

    result_df, stats = post_processor.enforcer.enforce_global_proportion_hard(df, action)

    # Check proportions after
    proportions_after = result_df['account_type'].value_counts(normalize=True)
    checking_after = proportions_after.get('checking', 0)

    print(f"Checking proportion before: {checking_before:.3f} (target: 0.4)")
    print(f"Checking proportion after: {checking_after:.3f} (target: 0.4)")
    print(f"Stats: {stats}")

    proportion_success = abs(checking_after - 0.4) <= 0.05
    test_results["GLOBAL_PROPORTION_HARD"] = {
        "before": checking_before,
        "after": checking_after,
        "stats": stats,
        "success": proportion_success
    }

    # 4. Test COVERAGE_REQUIRED
    print(f"\n" + "=" * 40)
    print("4. Testing COVERAGE_REQUIRED")
    print("=" * 40)

    action = EnforcementAction(
        constraint_name="COVERAGE_REQUIRED",
        stage=9,
        implementation="postprocessor",
        action_type="post_processor",
        params={
            "column": "region",
            "required_values": ["North", "South", "East", "West"],
            "min_coverage": 1.0
        }
    )

    # Check coverage before
    existing_regions_before = set(df['region'].unique())
    required_regions = {"North", "South", "East", "West"}
    missing_before = required_regions - existing_regions_before

    result_df, stats = post_processor.enforcer.enforce_coverage_required(df, action)

    # Check coverage after
    existing_regions_after = set(result_df['region'].unique())
    missing_after = required_regions - existing_regions_after

    print(f"Missing regions before: {missing_before}")
    print(f"Missing regions after: {missing_after}")
    print(f"Stats: {stats}")

    test_results["COVERAGE_REQUIRED"] = {
        "before": len(missing_before),
        "after": len(missing_after),
        "stats": stats,
        "success": len(missing_after) == 0
    }

    # 5. Test GROUP_EXISTS_IN_SET
    print(f"\n" + "=" * 40)
    print("5. Testing GROUP_EXISTS_IN_SET")
    print("=" * 40)

    action = EnforcementAction(
        constraint_name="GROUP_EXISTS_IN_SET",
        stage=5,
        implementation="postprocessor",
        action_type="post_processor",
        params={
            "groupby_columns": ["account_type"],
            "target_column": "status",
            "allowed_values": ["active", "suspended"]  # Only these statuses for credit accounts
        }
    )

    # Check violations before - all credit accounts should have allowed status
    violations_before = (~df['status'].isin(['active', 'suspended'])).sum()

    result_df, stats = post_processor.enforcer.enforce_group_exists_in_set(df, action)

    # Check violations after
    violations_after = (~result_df['status'].isin(['active', 'suspended'])).sum()

    print(f"Invalid status violations before: {violations_before}")
    print(f"Invalid status violations after: {violations_after}")
    print(f"Stats: {stats}")

    test_results["GROUP_EXISTS_IN_SET"] = {
        "before": violations_before,
        "after": violations_after,
        "stats": stats,
        "success": violations_after == 0
    }

    # 6. Test FIXED_NULL_COMBINATIONS
    print(f"\n" + "=" * 40)
    print("6. Testing FIXED_NULL_COMBINATIONS")
    print("=" * 40)

    action = EnforcementAction(
        constraint_name="FIXED_NULL_COMBINATIONS",
        stage=5,
        implementation="postprocessor",
        action_type="post_processor",
        params={
            "columns": ["compliance_flag", "kyc_verified"],
            "null_patterns": [
                [True, True],    # Both null
                [False, False]   # Both not null
            ]
        }
    )

    # Check null pattern violations before
    compliance_null = df['compliance_flag'].isnull()
    kyc_null = df['kyc_verified'].isnull()
    violations_before = (compliance_null != kyc_null).sum()

    result_df, stats = post_processor.enforcer.enforce_fixed_null_combinations(df, action)

    # Check null pattern violations after
    compliance_null_after = result_df['compliance_flag'].isnull()
    kyc_null_after = result_df['kyc_verified'].isnull()
    violations_after = (compliance_null_after != kyc_null_after).sum()

    print(f"Null pattern violations before: {violations_before}")
    print(f"Null pattern violations after: {violations_after}")
    print(f"Stats: {stats}")

    test_results["FIXED_NULL_COMBINATIONS"] = {
        "before": violations_before,
        "after": violations_after,
        "stats": stats,
        "success": violations_after == 0
    }

    # 7. Test DUPLICATE_POLICY
    print(f"\n" + "=" * 40)
    print("7. Testing DUPLICATE_POLICY")
    print("=" * 40)

    action = EnforcementAction(
        constraint_name="DUPLICATE_POLICY",
        stage=10,
        implementation="postprocessor",
        action_type="post_processor",
        params={
            "columns": ["account_id"],
            "policy": "keep_first",
            "max_duplicates": 0
        }
    )

    # Check duplicates before
    violations_before = df['account_id'].duplicated().sum()

    result_df, stats = post_processor.enforcer.enforce_duplicate_policy(df, action)

    # Check duplicates after
    violations_after = result_df['account_id'].duplicated().sum()

    print(f"Duplicate violations before: {violations_before}")
    print(f"Duplicate violations after: {violations_after}")
    print(f"Stats: {stats}")

    test_results["DUPLICATE_POLICY"] = {
        "before": violations_before,
        "after": violations_after,
        "stats": stats,
        "success": violations_after == 0
    }

    # Summary
    print(f"\n" + "=" * 60)
    print("CONSTRAINT TESTING SUMMARY")
    print("=" * 60)

    total_tests = len(test_results)
    successful_tests = sum(1 for result in test_results.values() if result["success"])

    for constraint_name, result in test_results.items():
        status = "✅ PASS" if result["success"] else "❌ FAIL"
        print(f"{constraint_name:<25} {status} ({result['before']} → {result['after']} violations)")

    print(f"\nOverall Success Rate: {successful_tests}/{total_tests} ({successful_tests/total_tests*100:.1f}%)")

    if successful_tests == total_tests:
        print(f"\n🎉 ALL HIGH-PRIORITY CONSTRAINTS WORKING CORRECTLY!")
    else:
        print(f"\n⚠️  {total_tests - successful_tests} constraint(s) need attention")

    return test_results

if __name__ == "__main__":
    results = test_individual_constraints()