#!/usr/bin/env python3
"""
Test constraint parameter translation and validation for the 7 high-priority constraints.
This tests the parameter translation pipeline without requiring LLM access.
"""

import json
from src.sdv_pipeline.core.compiler import ConstraintCompiler, EnforcementAction
from src.sdv_pipeline.models.constraints import Constraint, ConstraintSpec

def test_constraint_parameter_translation():
    """Test that constraint parameter translation works for the 7 high-priority constraint types."""

    print("=" * 60)
    print("TESTING CONSTRAINT PARAMETER TRANSLATION")
    print("=" * 60)

    # Initialize compiler
    compiler = ConstraintCompiler()
    print("✅ Constraint compiler initialized successfully")

    # Test cases for each constraint type with LLM-style parameters
    test_cases = [
        {
            "name": "GROUP_CARDINALITY",
            "llm_constraint": Constraint(
                name="GROUP_CARDINALITY",
                params={
                    "groupby": "branch_id",  # LLM style: single string
                    "count": 15,             # LLM style: count
                    "id_column": "customer_id"
                }
            ),
            "expected_translated_params": ["groupby_columns", "cardinality", "id_column"]
        },
        {
            "name": "CATEGORY_MAP",
            "llm_constraint": Constraint(
                name="CATEGORY_MAP",
                params={
                    "driver": "branch_id",       # LLM style: driver
                    "dependent": "region",       # LLM style: dependent
                    "mapping": {                 # LLM style: mapping
                        "NYC-001": "North",
                        "NYC-002": "North",
                        "CHI-001": "North",
                        "LA-001": "West",
                        "MIA-001": "South"
                    }
                }
            ),
            "expected_translated_params": ["driver_column", "dependent_column", "category_map"]
        },
        {
            "name": "GLOBAL_PROPORTION_HARD",
            "llm_constraint": Constraint(
                name="GLOBAL_PROPORTION_HARD",
                params={
                    "target_column": "account_type",  # LLM style: target_column
                    "proportions": {                  # LLM style: proportions
                        "checking": 0.4,
                        "savings": 0.3,
                        "credit": 0.2,
                        "investment": 0.1
                    }
                }
            ),
            "expected_translated_params": ["column", "proportions"]
        },
        {
            "name": "COVERAGE_REQUIRED",
            "llm_constraint": Constraint(
                name="COVERAGE_REQUIRED",
                params={
                    "target_column": "region",                           # LLM style: target_column
                    "required": ["North", "South", "East", "West"],    # LLM style: required
                    "coverage": 1.0                                     # LLM style: coverage
                }
            ),
            "expected_translated_params": ["column", "required_values", "min_coverage"]
        },
        {
            "name": "GROUP_EXISTS_IN_SET",
            "llm_constraint": Constraint(
                name="GROUP_EXISTS_IN_SET",
                params={
                    "groupby": "account_type",             # LLM style: groupby
                    "target": "status",                    # LLM style: target
                    "allowed": ["active", "suspended"]    # LLM style: allowed
                }
            ),
            "expected_translated_params": ["groupby_columns", "target_column", "allowed_values"]
        },
        {
            "name": "FIXED_NULL_COMBINATIONS",
            "llm_constraint": Constraint(
                name="FIXED_NULL_COMBINATIONS",
                params={
                    "target_columns": ["compliance_flag", "kyc_verified"],  # LLM style: target_columns
                    "patterns": [                                           # LLM style: patterns
                        [True, True],    # Both null
                        [False, False]   # Both not null
                    ]
                }
            ),
            "expected_translated_params": ["columns", "null_patterns"]
        },
        {
            "name": "DUPLICATE_POLICY",
            "llm_constraint": Constraint(
                name="DUPLICATE_POLICY",
                params={
                    "target_columns": ["account_id"],   # LLM style: target_columns
                    "strategy": "keep_first",           # LLM style: strategy
                    "max_allowed": 0                    # LLM style: max_allowed
                }
            ),
            "expected_translated_params": ["columns", "policy", "max_duplicates"]
        }
    ]

    # Run tests
    results = []

    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'-' * 40}")
        print(f"{i}. Testing {test_case['name']}")
        print(f"{'-' * 40}")

        try:
            # Test parameter translation
            llm_constraint = test_case['llm_constraint']
            print(f"Original LLM Params: {list(llm_constraint.params.keys())}")
            print(f"Original Values: {llm_constraint.params}")

            # Test parameter translation through compiler
            translated = compiler._translate_llm_parameters(llm_constraint)
            print(f"Translated Params: {list(translated.params.keys())}")
            print(f"Translated Values: {translated.params}")

            # Validate all expected parameters are present in translated version
            missing_params = []
            for expected_param in test_case['expected_translated_params']:
                if expected_param not in translated.params:
                    missing_params.append(expected_param)

            if missing_params:
                print(f"❌ Missing expected params: {missing_params}")
                success = False
            else:
                print(f"✅ All expected parameters present after translation")
                success = True

            # Test that translated constraint can be compiled
            try:
                constraint_spec = ConstraintSpec(constraints=[translated])
                sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec)

                # Should route to post-processing for all our 7 high-priority constraints
                if post_processing_actions:
                    action = post_processing_actions[0]
                    print(f"✅ Compiled to post-processing action: {action.constraint_name}")
                    compilation_success = True
                else:
                    print(f"❌ Failed to compile to post-processing action")
                    compilation_success = False

            except Exception as compile_e:
                print(f"❌ Compilation error: {str(compile_e)}")
                compilation_success = False

            results.append({
                "test": test_case['name'],
                "translation_success": success,
                "compilation_success": compilation_success,
                "overall_success": success and compilation_success,
                "missing_params": missing_params
            })

        except Exception as e:
            print(f"❌ ERROR: {str(e)}")
            results.append({
                "test": test_case['name'],
                "translation_success": False,
                "compilation_success": False,
                "overall_success": False,
                "error": str(e)
            })

    # Summary
    print(f"\n{'=' * 60}")
    print("CONSTRAINT PARAMETER TRANSLATION SUMMARY")
    print("=" * 60)

    total_tests = len(results)
    translation_successful = sum(1 for result in results if result["translation_success"])
    compilation_successful = sum(1 for result in results if result["compilation_success"])
    overall_successful = sum(1 for result in results if result["overall_success"])

    for result in results:
        overall_status = "✅ PASS" if result["overall_success"] else "❌ FAIL"
        translation_status = "✅" if result["translation_success"] else "❌"
        compilation_status = "✅" if result["compilation_success"] else "❌"
        print(f"{result['test']:<25} {overall_status} (translate: {translation_status}, compile: {compilation_status})")

    print(f"\nTranslation Success Rate: {translation_successful}/{total_tests} ({translation_successful/total_tests*100:.1f}%)")
    print(f"Compilation Success Rate: {compilation_successful}/{total_tests} ({compilation_successful/total_tests*100:.1f}%)")
    print(f"Overall Success Rate: {overall_successful}/{total_tests} ({overall_successful/total_tests*100:.1f}%)")

    if overall_successful == total_tests:
        print(f"\n🎉 ALL CONSTRAINT PARAMETER TRANSLATIONS WORKING!")
    else:
        print(f"\n⚠️  {total_tests - overall_successful} constraint(s) need parameter translation fixes")

    return results

if __name__ == "__main__":
    results = test_constraint_parameter_translation()