#!/usr/bin/env python3
"""Simple test basic pipeline without error recovery."""

import pandas as pd
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from sdv_pipeline.core.profiling.profiler import DataProfiler
from sdv_pipeline.core.constraints.compiler import ConstraintCompiler
from sdv_pipeline.core.enforcement.post_processor import PostProcessor
from sdv_pipeline.core.shared.evaluator import ConstraintSatisfactionEvaluator
from sdv_pipeline.models.constraints import ConstraintSpec, Constraint

def run_simple_test():
    """Run a simple test without error recovery."""
    test_dir = Path(__file__).parent
    data_file = test_dir / "customer_transactions.csv"

    print("Simple Basic Pipeline Test")
    print("=" * 40)

    # Load data
    print("1. Loading data...")
    data = pd.read_csv(data_file)
    print(f"   ✓ {len(data)} records")

    # Create constraints
    print("2. Creating constraints...")
    constraints = [
        Constraint(name="UNIQUE", params={"column_names": ["transaction_id"]}, severity="HARD"),
        Constraint(name="SCALAR_RANGE", params={"column": "amount", "min_value": 10.0, "max_value": 5000.0}, severity="HARD")
    ]
    constraint_spec = ConstraintSpec(constraints=constraints)
    print(f"   ✓ {len(constraints)} constraints")

    # Compile constraints
    print("3. Compiling constraints...")
    compiler = ConstraintCompiler()
    sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec)
    print(f"   ✓ {len(post_processing_actions)} post-processing actions")

    # Post-process (simulate synthetic data)
    print("4. Post-processing...")
    synthetic_data = data.copy()  # Use original as "synthetic"
    post_processor = PostProcessor(seed=42)
    processed_data, processing_report = post_processor.process(synthetic_data, post_processing_actions)
    print(f"   ✓ Processed {len(processed_data)} records")

    # Evaluate
    print("5. Evaluating...")
    evaluator = ConstraintSatisfactionEvaluator()
    evaluation_report = evaluator.evaluate_all_constraints(
        processed_data, post_processing_actions, csr_threshold=0.8
    )
    compliance = evaluation_report.get('overall_compliance', 0.5)
    print(f"   ✓ Compliance: {compliance:.1%}")

    if compliance >= 0.8:
        print("✅ TEST PASSED")
        return True
    else:
        print("❌ TEST FAILED")
        return False

if __name__ == "__main__":
    success = run_simple_test()
    sys.exit(0 if success else 1)