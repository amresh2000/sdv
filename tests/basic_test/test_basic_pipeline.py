#!/usr/bin/env python3
"""Test basic pipeline with customer transaction dataset."""

import json
import pandas as pd
from pathlib import Path
import sys
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from sdv_pipeline.core.profiling.profiler import DataProfiler
from sdv_pipeline.core.profiling.llm_interface import BedrockLLMInterface
from sdv_pipeline.core.constraints.compiler import ConstraintCompiler
from sdv_pipeline.core.shared.synthesizer import SDVSynthesizer
from sdv_pipeline.core.enforcement.post_processor import PostProcessor
from sdv_pipeline.core.shared.evaluator import ConstraintSatisfactionEvaluator
from sdv_pipeline.core.shared.logging_config import setup_logging
from sdv_pipeline.models.constraints import ConstraintSpec, Constraint


def run_basic_test():
    """Run the basic pipeline test."""
    # Setup logging
    setup_logging(level="INFO")

    # File paths
    test_dir = Path(__file__).parent
    data_file = test_dir / "customer_transactions.csv"
    business_rules_file = test_dir / "business_rules.txt"

    print("=" * 60)
    print("BASIC PIPELINE TEST - Customer Transactions")
    print("=" * 60)

    # Step 1: Load data
    print("\n1. Loading dataset...")
    training_data = pd.read_csv(data_file)
    print(f"   ✓ Loaded {len(training_data)} records with {len(training_data.columns)} columns")

    # Step 2: Profile data
    print("\n2. Profiling data...")
    profiler = DataProfiler()
    profile = profiler.profile_dataset(training_data)
    print(f"   ✓ Profiled {len(profile.columns)} columns")

    # Step 3: Load business rules
    print("\n3. Loading business rules...")
    with open(business_rules_file, 'r') as f:
        business_rules = f.read()
    print(f"   ✓ Loaded business rules ({len(business_rules)} characters)")

    # Step 4: LLM processing (simplified for testing)
    print("\n4. Processing with LLM (using mock response)...")

    # Mock LLM response based on business rules
    enhanced_metadata = {
        "columns": [
            {"name": "customer_id", "sdv_type": "text", "id_regex": "CUST\\d{4}"},
            {"name": "transaction_id", "sdv_type": "text", "id_regex": "TXN\\d{5}"},
            {"name": "account_type", "sdv_type": "categorical"},
            {"name": "account_status", "sdv_type": "categorical"},
            {"name": "transaction_type", "sdv_type": "categorical"},
            {"name": "amount", "sdv_type": "numerical"},
            {"name": "transaction_date", "sdv_type": "datetime", "datetime_format": "%Y-%m-%d"},
            {"name": "transaction_time", "sdv_type": "datetime", "datetime_format": "%H:%M:%S"}
        ]
    }

    constraints_list = [
        Constraint(
            name="UNIQUE",
            params={"column_names": ["customer_id"]},
            severity="HARD"
        ),
        Constraint(
            name="UNIQUE",
            params={"column_names": ["transaction_id"]},
            severity="HARD"
        ),
        Constraint(
            name="REGEX_MATCH",
            params={"column": "customer_id", "pattern": "CUST\\d{4}"},
            severity="HARD"
        ),
        Constraint(
            name="REGEX_MATCH",
            params={"column": "transaction_id", "pattern": "TXN\\d{5}"},
            severity="HARD"
        ),
        Constraint(
            name="SCALAR_RANGE",
            params={"column": "amount", "min_value": 10.0, "max_value": 5000.0},
            severity="HARD"
        ),
        Constraint(
            name="VALUE_IN_SET",
            params={"column": "account_type", "value_set": ["CHECKING", "SAVINGS", "CREDIT", "INVESTMENT"]},
            severity="HARD"
        ),
        Constraint(
            name="VALUE_IN_SET",
            params={"column": "transaction_type", "value_set": ["DEPOSIT", "WITHDRAWAL", "TRANSFER", "PAYMENT"]},
            severity="HARD"
        ),
        Constraint(
            name="VALUE_IN_SET",
            params={"column": "account_status", "value_set": ["ACTIVE", "INACTIVE", "SUSPENDED"]},
            severity="HARD"
        ),
        Constraint(
            name="GROUP_CARDINALITY",
            params={"groupby_columns": ["customer_id"], "cardinality": 1, "minimum": True, "id_column": "transaction_id"},
            severity="HARD"
        )
    ]
    constraint_spec = ConstraintSpec(constraints=constraints_list)
    print(f"   ✓ Generated {len(constraint_spec.constraints)} constraints")

    # Step 5: Compile constraints
    print("\n5. Compiling constraints...")
    compiler = ConstraintCompiler()
    sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec)
    print(f"   ✓ SDV constraints: {len(sdv_constraints)}")
    print(f"   ✓ Programmable constraints: {len(programmable_constraints)}")
    print(f"   ✓ Post-processing actions: {len(post_processing_actions)}")

    # Step 6: Synthesize data
    print("\n6. Synthesizing data...")
    synthesizer = SDVSynthesizer(seed=42)
    synthesizer.train(training_data, enhanced_metadata, sdv_constraints, programmable_constraints)
    synthetic_data = synthesizer.sample(100)  # Generate 100 synthetic records
    print(f"   ✓ Generated {len(synthetic_data)} synthetic records")

    # Step 7: Post-process
    print("\n7. Post-processing...")
    post_processor = PostProcessor(seed=42)
    processed_data, processing_report = post_processor.process(synthetic_data, post_processing_actions)
    print(f"   ✓ Post-processed {len(processed_data)} records")
    print(f"   ✓ Total repairs: {processing_report.get('total_repairs', 0)}")

    # Step 8: Evaluate constraints
    print("\n8. Evaluating constraints...")
    evaluator = ConstraintSatisfactionEvaluator()
    evaluation_report = evaluator.evaluate_all_constraints(
        processed_data, post_processing_actions, csr_threshold=0.8
    )
    print(f"   ✓ Overall compliance: {evaluation_report['overall_compliance']:.1%}")

    # Step 9: Save results
    print("\n9. Saving results...")
    output_file = test_dir / "synthetic_customer_transactions.csv"
    processed_data.to_csv(output_file, index=False)

    # Save evaluation report
    report_file = test_dir / "evaluation_report.json"
    with open(report_file, 'w') as f:
        json.dump(evaluation_report, f, indent=2, default=str)

    print(f"   ✓ Synthetic data saved to: {output_file}")
    print(f"   ✓ Evaluation report saved to: {report_file}")

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"Input records: {len(training_data)}")
    print(f"Output records: {len(processed_data)}")
    print(f"Overall compliance: {evaluation_report['overall_compliance']:.1%}")
    print(f"Total repairs: {processing_report.get('total_repairs', 0)}")

    if evaluation_report['overall_compliance'] >= 0.8:
        print("✓ TEST PASSED - Constraint compliance ≥ 80%")
        return True
    else:
        print("✗ TEST FAILED - Constraint compliance < 80%")
        return False


if __name__ == "__main__":
    success = run_basic_test()
    sys.exit(0 if success else 1)