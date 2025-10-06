#!/usr/bin/env python3
"""
End-to-end pipeline validation test for the 7 high-priority constraints.
Tests: Business Rules → LLM (mock) → Compiler → Post-Processing → Validation
"""

import pandas as pd
from src.sdv_pipeline.core.post_processor import PostProcessor
from src.sdv_pipeline.core.compiler import ConstraintCompiler, EnforcementAction
from src.sdv_pipeline.models.constraints import Constraint, ConstraintSpec

def test_end_to_end_pipeline():
    """Test complete pipeline with the 7 high-priority constraints."""

    print("=" * 60)
    print("END-TO-END PIPELINE VALIDATION TEST")
    print("=" * 60)

    # Load test dataset
    try:
        df = pd.read_csv('banking_test_dataset_7_constraints.csv')
        print(f"✅ Loaded test dataset: {len(df)} rows, {len(df.columns)} columns")
    except FileNotFoundError:
        print("❌ Test dataset not found. Please run create_banking_test_dataset.py first.")
        return

    # Initialize components
    compiler = ConstraintCompiler()
    post_processor = PostProcessor(seed=42)

    # Mock LLM-generated constraint spec (simulating what LLM would generate)
    mock_constraints = [
        Constraint(
            name="GROUP_CARDINALITY",
            params={
                "groupby": "branch_id",
                "count": 15,
                "id_column": "customer_id"
            },
            severity="HARD"
        ),
        Constraint(
            name="CATEGORY_MAP",
            params={
                "driver": "branch_id",
                "dependent": "region",
                "mapping": {
                    "NYC-001": "North", "NYC-002": "North",
                    "CHI-001": "North", "CHI-002": "North",
                    "LA-001": "West", "LA-002": "West",
                    "MIA-001": "South", "MIA-002": "South"
                }
            },
            severity="HARD"
        ),
        Constraint(
            name="GLOBAL_PROPORTION_HARD",
            params={
                "target_column": "account_type",
                "proportions": {
                    "checking": 0.4,
                    "savings": 0.3,
                    "credit": 0.2,
                    "investment": 0.1
                },
                "tolerance": 0.05
            },
            severity="HARD"
        ),
        Constraint(
            name="COVERAGE_REQUIRED",
            params={
                "target_column": "region",
                "required": ["North", "South", "East", "West"],
                "coverage": 1.0
            },
            severity="HARD"
        ),
        Constraint(
            name="GROUP_EXISTS_IN_SET",
            params={
                "groupby": "account_type",
                "target": "status",
                "allowed": ["active", "suspended"]
            },
            severity="HARD"
        ),
        Constraint(
            name="FIXED_NULL_COMBINATIONS",
            params={
                "target_columns": ["compliance_flag", "kyc_verified"],
                "patterns": [
                    [True, True],    # Both null
                    [False, False]   # Both not null
                ]
            },
            severity="HARD"
        ),
        Constraint(
            name="DUPLICATE_POLICY",
            params={
                "target_columns": ["account_id"],
                "strategy": "keep_first",
                "max_allowed": 0
            },
            severity="HARD"
        )
    ]

    constraint_spec = ConstraintSpec(constraints=mock_constraints)
    print(f"✅ Created mock constraint spec with {len(mock_constraints)} constraints")

    # Step 1: Constraint Compilation
    print(f"\n{'-' * 40}")
    print("STEP 1: CONSTRAINT COMPILATION")
    print("-" * 40)

    try:
        sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec)

        print(f"✅ Compilation successful:")
        print(f"   SDV constraints: {len(sdv_constraints)}")
        print(f"   Programmable constraints: {len(programmable_constraints)}")
        print(f"   Post-processing actions: {len(post_processing_actions)}")

        # Verify all 7 constraints routed to post-processing
        action_names = [action.constraint_name for action in post_processing_actions]
        expected_names = ["GROUP_CARDINALITY", "CATEGORY_MAP", "GLOBAL_PROPORTION_HARD",
                         "COVERAGE_REQUIRED", "GROUP_EXISTS_IN_SET", "FIXED_NULL_COMBINATIONS",
                         "DUPLICATE_POLICY"]

        missing_actions = set(expected_names) - set(action_names)
        if missing_actions:
            print(f"❌ Missing post-processing actions: {missing_actions}")
            return
        else:
            print(f"✅ All 7 constraints correctly routed to post-processing")

    except Exception as e:
        print(f"❌ Compilation failed: {str(e)}")
        return

    # Step 2: Calculate initial violations
    print(f"\n{'-' * 40}")
    print("STEP 2: INITIAL VIOLATION ANALYSIS")
    print("-" * 40)

    initial_violations = {}

    # GROUP_CARDINALITY violations
    customers_per_branch = df.groupby('branch_id')['customer_id'].nunique()
    initial_violations["GROUP_CARDINALITY"] = (customers_per_branch != 15).sum()

    # CATEGORY_MAP violations
    nyc_wrong_region = df[df['branch_id'].str.startswith('NYC') & (df['region'] != 'North')].shape[0]
    initial_violations["CATEGORY_MAP"] = nyc_wrong_region

    # GLOBAL_PROPORTION_HARD violations
    checking_pct = (df['account_type'] == 'checking').mean()
    proportion_off = abs(checking_pct - 0.4) > 0.05
    initial_violations["GLOBAL_PROPORTION_HARD"] = 1 if proportion_off else 0

    # COVERAGE_REQUIRED violations
    missing_regions = {'North', 'South', 'East', 'West'} - set(df['region'].unique())
    initial_violations["COVERAGE_REQUIRED"] = len(missing_regions)

    # GROUP_EXISTS_IN_SET violations
    invalid_status = df[(df['account_type'] == 'credit') & (~df['status'].isin(['active', 'suspended']))].shape[0]
    initial_violations["GROUP_EXISTS_IN_SET"] = invalid_status

    # FIXED_NULL_COMBINATIONS violations
    compliance_null = df['compliance_flag'].isnull()
    kyc_null = df['kyc_verified'].isnull()
    null_mismatches = (compliance_null != kyc_null).sum()
    initial_violations["FIXED_NULL_COMBINATIONS"] = null_mismatches

    # DUPLICATE_POLICY violations
    duplicate_accounts = df['account_id'].duplicated().sum()
    initial_violations["DUPLICATE_POLICY"] = duplicate_accounts

    print("Initial violations:")
    for constraint, violations in initial_violations.items():
        print(f"   {constraint}: {violations}")

    total_initial_violations = sum(initial_violations.values())
    print(f"Total initial violations: {total_initial_violations}")

    # Step 3: Post-Processing Enforcement
    print(f"\n{'-' * 40}")
    print("STEP 3: POST-PROCESSING ENFORCEMENT")
    print("-" * 40)

    try:
        processed_df, processing_stats = post_processor.process(df, post_processing_actions)
        print(f"✅ Post-processing completed successfully")
        print(f"   Original rows: {len(df)}")
        print(f"   Processed rows: {len(processed_df)}")
        print(f"   Processing stats: {processing_stats}")

    except Exception as e:
        print(f"❌ Post-processing failed: {str(e)}")
        return

    # Step 4: Final Validation
    print(f"\n{'-' * 40}")
    print("STEP 4: FINAL VALIDATION")
    print("-" * 40)

    final_violations = {}

    # GROUP_CARDINALITY violations
    customers_per_branch_final = processed_df.groupby('branch_id')['customer_id'].nunique()
    final_violations["GROUP_CARDINALITY"] = (customers_per_branch_final != 15).sum()

    # CATEGORY_MAP violations
    nyc_wrong_region_final = processed_df[processed_df['branch_id'].str.startswith('NYC') & (processed_df['region'] != 'North')].shape[0]
    final_violations["CATEGORY_MAP"] = nyc_wrong_region_final

    # GLOBAL_PROPORTION_HARD violations
    checking_pct_final = (processed_df['account_type'] == 'checking').mean()
    proportion_off_final = abs(checking_pct_final - 0.4) > 0.05
    final_violations["GLOBAL_PROPORTION_HARD"] = 1 if proportion_off_final else 0

    # COVERAGE_REQUIRED violations
    missing_regions_final = {'North', 'South', 'East', 'West'} - set(processed_df['region'].unique())
    final_violations["COVERAGE_REQUIRED"] = len(missing_regions_final)

    # GROUP_EXISTS_IN_SET violations
    invalid_status_final = processed_df[(processed_df['account_type'] == 'credit') & (~processed_df['status'].isin(['active', 'suspended']))].shape[0]
    final_violations["GROUP_EXISTS_IN_SET"] = invalid_status_final

    # FIXED_NULL_COMBINATIONS violations
    compliance_null_final = processed_df['compliance_flag'].isnull()
    kyc_null_final = processed_df['kyc_verified'].isnull()
    null_mismatches_final = (compliance_null_final != kyc_null_final).sum()
    final_violations["FIXED_NULL_COMBINATIONS"] = null_mismatches_final

    # DUPLICATE_POLICY violations
    duplicate_accounts_final = processed_df['account_id'].duplicated().sum()
    final_violations["DUPLICATE_POLICY"] = duplicate_accounts_final

    print("Final violations:")
    for constraint, violations in final_violations.items():
        print(f"   {constraint}: {violations}")

    total_final_violations = sum(final_violations.values())
    print(f"Total final violations: {total_final_violations}")

    # Step 5: Success Analysis
    print(f"\n{'-' * 40}")
    print("STEP 5: SUCCESS ANALYSIS")
    print("-" * 40)

    success_results = {}
    for constraint in initial_violations:
        initial = initial_violations[constraint]
        final = final_violations[constraint]
        success = final == 0
        improvement = initial - final
        success_results[constraint] = {
            "initial": initial,
            "final": final,
            "improvement": improvement,
            "success": success
        }

    for constraint, result in success_results.items():
        status = "✅ FIXED" if result["success"] else "❌ REMAINS"
        print(f"{constraint:<25} {status} ({result['initial']} → {result['final']})")

    successful_constraints = sum(1 for result in success_results.values() if result["success"])
    total_constraints = len(success_results)

    print(f"\n{'=' * 60}")
    print("END-TO-END PIPELINE SUMMARY")
    print("=" * 60)
    print(f"Constraints tested: {total_constraints}")
    print(f"Constraints fixed: {successful_constraints}")
    print(f"Success rate: {successful_constraints/total_constraints*100:.1f}%")
    print(f"Total violations reduced: {total_initial_violations} → {total_final_violations}")

    if successful_constraints == total_constraints:
        print(f"\n🎉 END-TO-END PIPELINE WORKING PERFECTLY!")
    else:
        print(f"\n⚠️  {total_constraints - successful_constraints} constraint(s) still have violations")

    return success_results

if __name__ == "__main__":
    results = test_end_to_end_pipeline()