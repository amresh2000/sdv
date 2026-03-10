#!/usr/bin/env python3
"""Test comprehensive swap trading pipeline."""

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


def run_swap_test():
    """Run the comprehensive swap trading pipeline test."""
    # Setup logging
    setup_logging(level="INFO")

    # File paths
    test_dir = Path(__file__).parent
    data_file = test_dir / "fx_swap_trades.csv"
    business_rules_file = test_dir / "business_rules.txt"

    print("=" * 80)
    print("COMPREHENSIVE SWAP TRADING PIPELINE TEST")
    print("=" * 80)

    # Step 1: Load data
    print("\n1. Loading FX swap trading dataset...")
    training_data = pd.read_csv(data_file)
    print(f"   ✓ Loaded {len(training_data)} trades with {len(training_data.columns)} columns")
    print(f"   ✓ Unique swaps: {training_data['swap_id'].nunique()}")
    print(f"   ✓ Total notional: ${training_data['notional_amount'].sum():,.2f}")

    # Step 2: Profile data
    print("\n2. Profiling trading data...")
    profiler = DataProfiler()
    profile = profiler.profile_dataset(training_data)
    print(f"   ✓ Profiled {len(profile['columns'])} columns")

    # Step 3: Load business rules
    print("\n3. Loading FX trading business rules...")
    with open(business_rules_file, 'r') as f:
        business_rules = f.read()
    print(f"   ✓ Loaded comprehensive business rules ({len(business_rules)} characters)")

    # Step 4: LLM processing (comprehensive mock for swap trading)
    print("\n4. Processing with LLM (comprehensive constraint specification)...")

    # Comprehensive enhanced metadata for FX trading
    enhanced_metadata = {
        "columns": [
            {"name": "trade_id", "sdv_type": "text", "id_regex": "T\\d{4}"},
            {"name": "swap_id", "sdv_type": "text", "id_regex": "S\\d{4}"},
            {"name": "base_currency", "sdv_type": "categorical"},
            {"name": "quote_currency", "sdv_type": "categorical"},
            {"name": "side", "sdv_type": "categorical"},
            {"name": "notional_amount", "sdv_type": "numerical"},
            {"name": "settlement_date", "sdv_type": "datetime", "datetime_format": "%Y-%m-%d"},
            {"name": "trader", "sdv_type": "categorical"},
            {"name": "counterparty", "sdv_type": "categorical"},
            {"name": "trade_time", "sdv_type": "datetime", "datetime_format": "%Y-%m-%dT%H:%M:%S"},
            {"name": "region", "sdv_type": "categorical"}
        ]
    }

    # Comprehensive constraint specification for FX swap trading
    constraint_spec = {
        "constraints": [
            # Uniqueness constraints
            {
                "name": "UNIQUE",
                "params": {"column_names": ["trade_id"]},
                "severity": "HARD"
            },

            # ID format constraints
            {
                "name": "REGEX_MATCH",
                "params": {"column": "trade_id", "pattern": "T\\d{4}"},
                "severity": "HARD"
            },
            {
                "name": "REGEX_MATCH",
                "params": {"column": "swap_id", "pattern": "S\\d{4}"},
                "severity": "HARD"
            },

            # Group constraints - each swap must have exactly 2 trades
            {
                "name": "GROUP_CARDINALITY",
                "params": {
                    "groupby_columns": ["swap_id"],
                    "cardinality": 2,
                    "id_column": "trade_id"
                },
                "severity": "HARD"
            },

            # Group constraints - same settlement_date and notional_amount within swap
            {
                "name": "GROUP_SAME_VALUES",
                "params": {
                    "groupby_columns": ["swap_id"],
                    "target_columns": ["settlement_date", "notional_amount"]
                },
                "severity": "HARD"
            },

            # Group constraints - each swap must have both buy and sell
            {
                "name": "GROUP_EXISTS_IN_SET",
                "params": {
                    "groupby_columns": ["swap_id"],
                    "target_column": "side",
                    "allowed_values": ["buy", "sell"]
                },
                "severity": "HARD"
            },

            # Range constraints
            {
                "name": "SCALAR_RANGE",
                "params": {"column": "notional_amount", "min_value": 1000000, "max_value": 10000000},
                "severity": "HARD"
            },

            # Value set constraints
            {
                "name": "VALUE_IN_SET",
                "params": {
                    "column": "counterparty",
                    "value_set": ["BANK_A", "BANK_B", "BANK_C", "BANK_D", "BANK_E", "BANK_F", "BANK_G", "BANK_H"]
                },
                "severity": "HARD"
            },
            {
                "name": "VALUE_IN_SET",
                "params": {
                    "column": "region",
                    "value_set": ["EMEA", "AMER", "APAC"]
                },
                "severity": "HARD"
            },
            {
                "name": "VALUE_IN_SET",
                "params": {
                    "column": "base_currency",
                    "value_set": ["USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD"]
                },
                "severity": "HARD"
            },
            {
                "name": "VALUE_IN_SET",
                "params": {
                    "column": "quote_currency",
                    "value_set": ["USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD"]
                },
                "severity": "HARD"
            },
            {
                "name": "VALUE_IN_SET",
                "params": {
                    "column": "trader",
                    "value_set": ["Alice_Johnson", "Bob_Chen", "Charlie_Smith", "Diana_Rodriguez",
                                 "Eva_Kim", "Frank_Miller", "Grace_Liu", "Henry_Wong"]
                },
                "severity": "HARD"
            }
        ]
    }
    print(f"   ✓ Generated {len(constraint_spec['constraints'])} comprehensive constraints")

    # Step 5: Compile constraints
    print("\n5. Compiling trading constraints...")
    compiler = ConstraintCompiler()
    sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec)
    print(f"   ✓ SDV constraints: {len(sdv_constraints)}")
    print(f"   ✓ Programmable constraints: {len(programmable_constraints)}")
    print(f"   ✓ Post-processing actions: {len(post_processing_actions)}")

    # Step 6: Synthesize data
    print("\n6. Synthesizing FX swap data...")
    synthesizer = SDVSynthesizer(seed=42)
    synthesizer.train(training_data, enhanced_metadata, sdv_constraints, programmable_constraints)
    synthetic_data = synthesizer.sample(200)  # Generate 200 synthetic trades
    print(f"   ✓ Generated {len(synthetic_data)} synthetic trades")

    # Step 7: Post-process
    print("\n7. Post-processing (enforcing swap structure)...")
    post_processor = PostProcessor(seed=42)
    processed_data, processing_report = post_processor.process(synthetic_data, post_processing_actions)
    print(f"   ✓ Post-processed {len(processed_data)} trades")
    print(f"   ✓ Total repairs: {processing_report.get('total_repairs', 0)}")

    # Step 8: Evaluate constraints
    print("\n8. Evaluating FX trading constraints...")
    evaluator = ConstraintSatisfactionEvaluator()
    evaluation_report = evaluator.evaluate_all_constraints(
        processed_data, post_processing_actions, csr_threshold=0.85
    )
    print(f"   ✓ Overall compliance: {evaluation_report['overall_compliance']:.1%}")

    # Step 9: Additional FX-specific analysis
    print("\n9. FX-specific validation...")

    # Check swap structure
    swap_counts = processed_data.groupby('swap_id').size()
    complete_swaps = (swap_counts == 2).sum()
    incomplete_swaps = (swap_counts != 2).sum()

    print(f"   ✓ Complete swaps (2 trades): {complete_swaps}")
    print(f"   ✓ Incomplete swaps: {incomplete_swaps}")

    # Check buy/sell pairing
    swap_sides = processed_data.groupby('swap_id')['side'].apply(set)
    proper_pairs = sum(1 for sides in swap_sides if sides == {'buy', 'sell'})
    print(f"   ✓ Proper buy/sell pairs: {proper_pairs}")

    # Check notional consistency within swaps
    notional_consistency = 0
    for swap_id, group in processed_data.groupby('swap_id'):
        if len(group['notional_amount'].unique()) == 1:
            notional_consistency += 1
    print(f"   ✓ Swaps with consistent notional: {notional_consistency}")

    # Step 10: Save results
    print("\n10. Saving comprehensive results...")
    output_file = test_dir / "synthetic_fx_swaps.csv"
    processed_data.to_csv(output_file, index=False)

    # Save evaluation report
    report_file = test_dir / "swap_evaluation_report.json"
    with open(report_file, 'w') as f:
        json.dump(evaluation_report, f, indent=2, default=str)

    # Save processing report
    processing_file = test_dir / "swap_processing_report.json"
    with open(processing_file, 'w') as f:
        json.dump(processing_report, f, indent=2, default=str)

    print(f"   ✓ Synthetic FX data saved to: {output_file}")
    print(f"   ✓ Evaluation report saved to: {report_file}")
    print(f"   ✓ Processing report saved to: {processing_file}")

    # Summary
    print("\n" + "=" * 80)
    print("COMPREHENSIVE TEST SUMMARY")
    print("=" * 80)
    print(f"Input trades: {len(training_data)}")
    print(f"Output trades: {len(processed_data)}")
    print(f"Input swaps: {training_data['swap_id'].nunique()}")
    print(f"Output swaps: {processed_data['swap_id'].nunique()}")
    print(f"Overall compliance: {evaluation_report['overall_compliance']:.1%}")
    print(f"Total repairs: {processing_report.get('total_repairs', 0)}")
    print(f"Complete swap pairs: {complete_swaps}")
    print(f"Proper buy/sell pairs: {proper_pairs}")
    print(f"Notional consistency: {notional_consistency}")

    if evaluation_report['overall_compliance'] >= 0.85:
        print("✓ COMPREHENSIVE TEST PASSED - Constraint compliance ≥ 85%")
        return True
    else:
        print("✗ COMPREHENSIVE TEST FAILED - Constraint compliance < 85%")
        return False


if __name__ == "__main__":
    success = run_swap_test()
    sys.exit(0 if success else 1)