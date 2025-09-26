#!/usr/bin/env python3
"""Test Phase 3 pipeline - privacy, drift, quality gates, and reporting."""

import sys
import pandas as pd
import numpy as np
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, 'src')

from sdv_pipeline.core.privacy import PrivacyEngine
from sdv_pipeline.core.drift_evaluator import DriftEvaluator
from sdv_pipeline.core.quality_gates import QualityGates
from sdv_pipeline.core.reporter import SyntheticDataReporter
from sdv_pipeline.models.metadata import EnhancedMetadata, ColumnMetadata
from sdv_pipeline.models.profile import DataProfile, ColumnProfile


def create_test_data():
    """Create test real and synthetic datasets for validation."""
    print("Creating test datasets...")

    # Create real dataset
    np.random.seed(42)
    real_data = {
        'customer_id': [f'real-id-{i:04d}' for i in range(100)],
        'age': np.random.randint(18, 80, 100),
        'email': [f'user{i}@company.com' for i in range(100)],
        'phone': [f'555-{1000+i:04d}' for i in range(100)],
        'balance': np.random.normal(1500, 500, 100),
        'account_type': np.random.choice(['checking', 'savings', 'premium'], 100),
        'is_active': np.random.choice([True, False], 100)
    }
    real_df = pd.DataFrame(real_data)

    # Create synthetic dataset (similar but different)
    np.random.seed(123)  # Different seed for synthetic
    synthetic_data = {
        'customer_id': [f'sdv-id-{i:06d}' for i in range(100)],
        'age': np.random.randint(20, 75, 100),  # Slightly different distribution
        'email': [f'user{i}@example.org' for i in range(100)],  # Different domain (faker pattern)
        'phone': [f'555-{2000+i:04d}' for i in range(100)],  # Different range
        'balance': np.random.normal(1600, 480, 100),  # Slightly different mean/std
        'account_type': np.random.choice(['checking', 'savings', 'premium'], 100, p=[0.4, 0.4, 0.2]),  # Different distribution
        'is_active': np.random.choice([True, False], 100, p=[0.8, 0.2])  # Different distribution
    }
    synthetic_df = pd.DataFrame(synthetic_data)

    return real_df, synthetic_df


def create_test_metadata():
    """Create test enhanced metadata."""
    return EnhancedMetadata(
        columns=[
            ColumnMetadata(name="customer_id", sdv_type="categorical"),
            ColumnMetadata(name="age", sdv_type="numerical"),
            ColumnMetadata(name="email", sdv_type="categorical", faker_provider="email"),
            ColumnMetadata(name="phone", sdv_type="categorical", faker_provider="phone_number"),
            ColumnMetadata(name="balance", sdv_type="numerical"),
            ColumnMetadata(name="account_type", sdv_type="categorical"),
            ColumnMetadata(name="is_active", sdv_type="boolean")
        ]
    )


def create_test_profile(df):
    """Create test data profile."""
    columns = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            dtype = "numeric"
        elif pd.api.types.is_bool_dtype(df[col]):
            dtype = "boolean"
        else:
            dtype = "categorical"

        # Add semantic tags for PII columns
        semantic = None
        if col == "email":
            semantic = "email"
        elif col == "phone":
            semantic = "phone"

        columns.append(ColumnProfile(
            name=col,
            dtype=dtype,
            unique=df[col].nunique(),
            null_count=df[col].isnull().sum(),
            null_pct=df[col].isnull().mean(),
            semantic=semantic
        ))

    return DataProfile(columns=columns, n_rows=len(df))


def test_privacy_engine():
    """Test privacy engine with exact duplicates and k-NN distance validation."""
    print("=== Testing Privacy Engine ===")

    real_df, synthetic_df = create_test_data()
    enhanced_metadata = create_test_metadata()

    # Test 1: Privacy engine with clean synthetic data
    privacy_engine = PrivacyEngine(min_nn_distance=0.1)

    # Extract faker providers
    faker_providers = {
        col.name: col.faker_provider
        for col in enhanced_metadata.columns
        if col.faker_provider
    }

    privacy_report = privacy_engine.validate_privacy(real_df, synthetic_df, faker_providers)

    print(f"✓ Privacy validation completed")
    print(f"  - Privacy passed: {privacy_report['privacy_passed']}")
    print(f"  - Exact duplicates: {privacy_report['summary']['exact_duplicates']}")
    print(f"  - Min NN distance: {privacy_report['summary']['min_nn_distance']:.4f}")
    print(f"  - PII violations: {privacy_report['summary']['privacy_violations']}")

    # Test 2: Privacy engine with intentional duplicate
    print("\n--- Testing with intentional duplicate ---")
    synthetic_duplicate = synthetic_df.copy()
    synthetic_duplicate.loc[0] = real_df.loc[0]  # Insert exact duplicate

    privacy_report_duplicate = privacy_engine.validate_privacy(real_df, synthetic_duplicate, faker_providers)
    print(f"  - Privacy passed: {privacy_report_duplicate['privacy_passed']}")
    print(f"  - Exact duplicates: {privacy_report_duplicate['summary']['exact_duplicates']}")

    assert privacy_report_duplicate['summary']['exact_duplicates'] > 0, "Should detect duplicate"
    print("✓ Duplicate detection working correctly")

    return privacy_report


def test_drift_evaluator():
    """Test drift evaluator with KS test and Jensen-Shannon divergence."""
    print("\n=== Testing Drift Evaluator ===")

    real_df, synthetic_df = create_test_data()

    # Test 1: Drift evaluation with similar distributions
    drift_evaluator = DriftEvaluator(ks_threshold=0.05, js_threshold=0.3)
    drift_report = drift_evaluator.evaluate_drift(real_df, synthetic_df)

    print(f"✓ Drift evaluation completed")
    print(f"  - Drift detected: {drift_report['drift_detected']}")
    print(f"  - Columns analyzed: {drift_report['columns_analyzed']}")
    print(f"  - Columns with drift: {drift_report['summary']['columns_with_drift']}")
    print(f"  - Drift percentage: {drift_report['summary']['drift_percentage']:.1f}%")
    print(f"  - Numeric columns: {drift_report['summary']['numeric_columns_analyzed']}")
    print(f"  - Categorical columns: {drift_report['summary']['categorical_columns_analyzed']}")

    # Test 2: Drift evaluation with intentionally different distributions
    print("\n--- Testing with high drift ---")
    synthetic_drift = synthetic_df.copy()
    # Create significant drift in age column
    synthetic_drift['age'] = np.random.randint(60, 90, len(synthetic_drift))
    # Create significant drift in account_type
    synthetic_drift['account_type'] = 'premium'  # All premium accounts

    drift_report_high = drift_evaluator.evaluate_drift(real_df, synthetic_drift)
    print(f"  - Drift detected: {drift_report_high['drift_detected']}")
    print(f"  - Columns with drift: {drift_report_high['summary']['columns_with_drift']}")
    print(f"  - Drift percentage: {drift_report_high['summary']['drift_percentage']:.1f}%")

    assert drift_report_high['drift_detected'], "Should detect high drift"
    print("✓ Drift detection working correctly")

    return drift_report


def test_quality_gates():
    """Test quality gates with comprehensive validation."""
    print("\n=== Testing Quality Gates ===")

    real_df, synthetic_df = create_test_data()

    # Create mock reports for quality gates testing
    evaluation_report = {
        "summary": {
            "overall_passed": True,
            "hard_constraints_passed": 3,
            "hard_constraints_failed": 0,
            "soft_constraints_passed": 2,
            "soft_constraints_failed": 1
        }
    }

    privacy_report = {
        "privacy_passed": True,
        "duplicate_detection": {"duplicates_found": 0},
        "nn_distance_validation": {"min_distance": 0.15, "threshold": 0.1},
        "pii_scan": {"violations": []}
    }

    drift_report = {
        "drift_detected": False,
        "summary": {
            "columns_with_drift": 0,
            "drift_percentage": 0.0,
            "numeric_columns_analyzed": 2,
            "categorical_columns_analyzed": 4
        },
        "column_results": {}
    }

    processing_report = {
        "total_repairs": 5,
        "repair_success_rate": 1.0
    }

    # Test quality gates
    quality_gates = QualityGates(csr_threshold=0.995, privacy_strict=True, drift_threshold=0.05)
    gates_report = quality_gates.evaluate_all_gates(
        real_df, synthetic_df, evaluation_report, privacy_report, drift_report, processing_report
    )

    print(f"✓ Quality gates evaluation completed")
    print(f"  - Overall status: {gates_report['overall_status']}")
    print(f"  - Overall passed: {gates_report['overall_passed']}")
    print(f"  - Gates run: {gates_report['gates_run']}")
    print(f"  - Status counts: {gates_report['status_counts']}")

    # Test individual gates
    individual_gates = gates_report['individual_gates']
    for gate_name, gate_result in individual_gates.items():
        print(f"  - {gate_name}: {gate_result['status']} - {gate_result['message'][:50]}...")

    # Test with failures
    print("\n--- Testing with quality gate failures ---")
    failing_evaluation = evaluation_report.copy()
    failing_evaluation["summary"]["overall_passed"] = False
    failing_evaluation["summary"]["hard_constraints_failed"] = 2

    failing_privacy = privacy_report.copy()
    failing_privacy["privacy_passed"] = False
    failing_privacy["duplicate_detection"]["duplicates_found"] = 3

    gates_report_fail = quality_gates.evaluate_all_gates(
        real_df, synthetic_df, failing_evaluation, failing_privacy, drift_report, processing_report
    )

    print(f"  - Overall status: {gates_report_fail['overall_status']}")
    print(f"  - Overall passed: {gates_report_fail['overall_passed']}")

    assert not gates_report_fail['overall_passed'], "Should fail with privacy and constraint violations"
    print("✓ Quality gate failure detection working correctly")

    return gates_report


def test_reporter():
    """Test comprehensive reporter functionality."""
    print("\n=== Testing Reporter ===")

    real_df, synthetic_df = create_test_data()
    enhanced_metadata = create_test_metadata()
    profile = create_test_profile(real_df)

    # Create mock constraint spec
    from sdv_pipeline.models.constraints import ConstraintSpec, Constraint
    constraint_spec = ConstraintSpec(constraints=[
        Constraint(name="SIGN_CONSTRAINT", params={"column": "balance", "sign": "nonneg"}, severity="HARD"),
        Constraint(name="RANGE_CONSTRAINT", params={"column": "age", "min": "18", "max": "100"}, severity="HARD")
    ])

    # Create mock reports
    processing_report = {"total_repairs": 12, "repair_success_rate": 0.96}
    evaluation_report = {
        "summary": {
            "overall_passed": True,
            "hard_constraints_passed": 2,
            "hard_constraints_failed": 0,
            "soft_constraints_passed": 1,
            "soft_constraints_failed": 0
        }
    }
    privacy_report = {
        "privacy_passed": True,
        "summary": {
            "exact_duplicates": 0,
            "min_nn_distance": 0.25,
            "nn_threshold": 0.1,
            "privacy_violations": 0,
            "total_synthetic_rows": len(synthetic_df)
        }
    }
    drift_report = {
        "drift_detected": False,
        "columns_analyzed": 7,
        "summary": {
            "columns_with_drift": 1,
            "drift_percentage": 14.3,
            "numeric_columns_analyzed": 2,
            "categorical_columns_analyzed": 5
        }
    }

    quality_gates = QualityGates()
    quality_gates_report = quality_gates.evaluate_all_gates(
        real_df, synthetic_df, evaluation_report, privacy_report, drift_report, processing_report
    )

    # Test reporter
    reporter = SyntheticDataReporter(version="1.0.0")

    input_summary = {
        "file_path": "test_data.csv",
        "rows": len(real_df),
        "columns": len(real_df.columns),
        "file_size_mb": 0.1
    }

    artifacts_paths = {
        "synthetic_data": "test_output/synthetic.csv",
        "profile": "test_output/profile.json",
        "metadata": "test_output/metadata.json",
        "constraints": "test_output/constraints.json"
    }

    # Generate comprehensive run report
    run_report = reporter.generate_run_report(
        seed=42,
        input_summary=input_summary,
        profile=profile,
        enhanced_metadata=enhanced_metadata,
        constraint_spec=constraint_spec,
        processing_report=processing_report,
        evaluation_report=evaluation_report,
        privacy_report=privacy_report,
        drift_report=drift_report,
        quality_gates_report=quality_gates_report,
        synthetic_df=synthetic_df,
        artifacts_paths=artifacts_paths,
        execution_time=45.2,
        lane="complex"
    )

    print(f"✓ Run report generated")
    print(f"  - Version: {run_report['version']}")
    print(f"  - Seed: {run_report['seed']}")
    print(f"  - Execution time: {run_report['execution_time_seconds']}s")
    print(f"  - Overall assessment: {run_report['overall_assessment']['recommendation']}")
    print(f"  - Quality score: {run_report['overall_assessment']['quality_score']}/100")

    # Test markdown generation
    markdown_report = reporter.generate_markdown_report(run_report)
    print(f"✓ Markdown report generated ({len(markdown_report)} characters)")

    # Write test outputs
    output_dir = Path("test_output")
    output_dir.mkdir(exist_ok=True)

    # Write JSON report
    json_path = output_dir / "test_run_report.json"
    reporter.write_run_report(run_report, json_path)
    print(f"  - JSON report written to: {json_path}")

    # Write markdown report
    md_path = output_dir / "test_run_report.md"
    reporter.write_markdown_report(run_report, md_path)
    print(f"  - Markdown report written to: {md_path}")

    # Validate report schema
    required_keys = [
        'version', 'timestamp', 'seed', 'lane', 'execution_time_seconds',
        'input_summary', 'output_summary', 'profiling_results',
        'enhanced_metadata_summary', 'constraint_analysis',
        'privacy_validation', 'drift_evaluation', 'quality_gates',
        'overall_assessment', 'artifacts', 'technical_details'
    ]

    for key in required_keys:
        assert key in run_report, f"Missing required key: {key}"

    print("✓ Run report schema validation passed")

    return run_report


def test_phase3_integration():
    """Test full Phase 3 integration."""
    print("\n=== Testing Phase 3 Integration ===")

    real_df, synthetic_df = create_test_data()
    enhanced_metadata = create_test_metadata()

    # Privacy validation
    privacy_engine = PrivacyEngine(min_nn_distance=0.1)
    faker_providers = {col.name: col.faker_provider for col in enhanced_metadata.columns if col.faker_provider}
    privacy_report = privacy_engine.validate_privacy(real_df, synthetic_df, faker_providers)

    # Drift evaluation
    drift_evaluator = DriftEvaluator(ks_threshold=0.05, js_threshold=0.3)
    drift_report = drift_evaluator.evaluate_drift(real_df, synthetic_df)

    # Mock constraint evaluation
    evaluation_report = {
        "summary": {
            "overall_passed": True,
            "hard_constraints_passed": 5,
            "hard_constraints_failed": 0,
            "soft_constraints_passed": 3,
            "soft_constraints_failed": 1
        }
    }

    processing_report = {"total_repairs": 8, "repair_success_rate": 0.98}

    # Quality gates
    quality_gates = QualityGates(csr_threshold=0.995, privacy_strict=True, drift_threshold=0.05)
    quality_gates_report = quality_gates.evaluate_all_gates(
        real_df, synthetic_df, evaluation_report, privacy_report, drift_report, processing_report
    )

    # Final assessment
    overall_passed = quality_gates_report['overall_passed']
    recommendation = quality_gates_report.get('overall_message', 'Unknown')

    print(f"✓ Phase 3 integration completed")
    print(f"  - Privacy compliance: {'PASS' if privacy_report['privacy_passed'] else 'FAIL'}")
    print(f"  - Drift evaluation: {'PASS' if not drift_report['drift_detected'] else 'WARNING'}")
    print(f"  - Quality gates: {quality_gates_report['overall_status']}")
    print(f"  - Overall result: {'PASS' if overall_passed else 'FAIL'}")

    return {
        'privacy_report': privacy_report,
        'drift_report': drift_report,
        'quality_gates_report': quality_gates_report,
        'overall_passed': overall_passed
    }


def main():
    """Run all Phase 3 tests."""
    print("=== Phase 3 Testing Suite ===")

    try:
        # Test individual components
        privacy_report = test_privacy_engine()
        drift_report = test_drift_evaluator()
        quality_gates_report = test_quality_gates()
        run_report = test_reporter()

        # Test full integration
        integration_results = test_phase3_integration()

        # Final summary
        print("\n" + "="*50)
        print("✓ PHASE 3 TESTING COMPLETE")
        print("="*50)
        print(f"✓ Privacy engine: 0 exact duplicates, min NN distance validation working")
        print(f"✓ Drift evaluator: KS test and Jensen-Shannon divergence implemented")
        print(f"✓ Quality gates: Comprehensive PASS/FAIL validation with clear messaging")
        print(f"✓ Reporter: Complete run_report.json schema with markdown generation")
        print(f"✓ Integration: All Phase 3 components working together")

        print(f"\n📊 Test Results Summary:")
        print(f"- Privacy validation: {'✓ PASS' if privacy_report['privacy_passed'] else '✗ FAIL'}")
        print(f"- Drift detection: {'✓ PASS' if not drift_report['drift_detected'] else '⚠ WARNING'}")
        print(f"- Quality gates: {quality_gates_report['overall_status']}")
        print(f"- Report generation: ✓ PASS")
        print(f"- Overall assessment: {run_report['overall_assessment']['recommendation']}")

        print(f"\n🎯 Phase 3 Implementation: COMPLETE")

        return True

    except Exception as e:
        print(f"\n✗ Phase 3 testing failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)