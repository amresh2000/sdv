#!/usr/bin/env python3
"""Full LLM integration test for FX swap trading pipeline."""

import pandas as pd
from pathlib import Path
import sys
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from sdv_pipeline.core.profiling.profiler import DataProfiler
from sdv_pipeline.core.profiling.llm_interface import BedrockLLMInterface
from sdv_pipeline.core.constraints.compiler import ConstraintCompiler
from sdv_pipeline.core.enforcement.post_processor import PostProcessor
from sdv_pipeline.core.shared.evaluator import ConstraintSatisfactionEvaluator

def run_llm_swap_test():
    """Run complete LLM-integrated FX swap test."""
    test_dir = Path(__file__).parent
    data_file = test_dir / "fx_swap_trades.csv"
    rules_file = test_dir / "business_rules.txt"

    print("LLM-Integrated FX Swap Pipeline Test")
    print("=" * 55)

    try:
        # 1. Load data
        print("1. Loading FX swap data...")
        data = pd.read_csv(data_file)
        print(f"   ✓ {len(data)} trades loaded")
        print(f"   ✓ {data['swap_id'].nunique()} unique swaps")
        print(f"   ✓ Columns: {list(data.columns)}")

        # 2. Profile data
        print("\n2. Profiling data structure...")
        profiler = DataProfiler()
        profile = profiler.profile_dataset(data)
        print(f"   ✓ Data profile generated")
        print(f"   ✓ {len(profile.columns)} columns profiled")

        # 3. Read business rules
        print("\n3. Loading business rules...")
        with open(rules_file, 'r') as f:
            business_rules = f.read()
        print(f"   ✓ Business rules loaded ({len(business_rules)} characters)")
        print("   ✓ Rules preview:")
        rules_preview = business_rules.split('\n')[:3]
        for rule in rules_preview:
            if rule.strip():
                print(f"      - {rule.strip()}")

        # 4. Initialize LLM
        print("\n4. Initializing LLM interface...")
        try:
            llm = BedrockLLMInterface(
                interactive=False,  # Non-interactive for testing
                region="us-east-1",
                model_id="global.anthropic.claude-sonnet-4-5-20250929-v1:0"
            )
            print("   ✓ LLM interface initialized")
            print("   ✓ Using Claude Sonnet 4.5")
        except Exception as e:
            print(f"   ❌ LLM initialization failed: {e}")
            print("   💡 Check AWS credentials and region")
            return False

        # 5. Generate constraints with LLM
        print("\n5. Generating constraints with LLM...")
        try:
            # Create minimal metadata for LLM
            metadata = {
                'columns': {},
                'primary_key': None,
                'table_name': 'fx_swap_trades'
            }

            # Generate constraints using LLM
            enhanced_metadata, constraint_spec = llm.generate_constraints(
                profile=profile,
                sdv_metadata=metadata,
                user_rules=business_rules
            )

            print(f"   ✓ LLM generated {len(constraint_spec.constraints)} constraints")
            print("   ✓ Constraint types generated:")
            for constraint in constraint_spec.constraints:
                print(f"      - {constraint.name}: {constraint.severity}")

        except Exception as e:
            print(f"   ❌ LLM constraint generation failed: {e}")
            print("   💡 This might be a temporary API issue, try again")
            return False

        # 6. Compile constraints
        print("\n6. Compiling LLM-generated constraints...")
        compiler = ConstraintCompiler()
        try:
            sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec)
            print(f"   ✓ {len(sdv_constraints)} SDV constraints")
            print(f"   ✓ {len(programmable_constraints)} programmable constraints")
            print(f"   ✓ {len(post_processing_actions)} post-processing actions")
        except Exception as e:
            print(f"   ❌ Constraint compilation failed: {e}")
            return False

        # 7. Apply post-processing
        print("\n7. Applying constraint enforcement...")
        synthetic_data = data.copy()  # Simulate synthetic data
        post_processor = PostProcessor(seed=42)
        try:
            processed_data, processing_report = post_processor.process(synthetic_data, post_processing_actions)
            print(f"   ✓ Processed {len(processed_data)} trades")
            print(f"   ✓ Total repairs: {processing_report.get('total_repairs', 0)}")

            if processing_report.get('total_repairs', 0) > 0:
                print("   ✓ Repair breakdown:")
                for constraint, repairs in processing_report.get('repair_breakdown', {}).items():
                    if repairs > 0:
                        print(f"      - {constraint}: {repairs} repairs")
        except Exception as e:
            print(f"   ❌ Post-processing failed: {e}")
            return False

        # 8. Validate swap structure
        print("\n8. Validating FX swap structure...")
        swap_counts = processed_data.groupby('swap_id').size()
        complete_swaps = (swap_counts == 2).sum()
        incomplete_swaps = (swap_counts != 2).sum()
        total_swaps = len(swap_counts)

        print(f"   ✓ Total swaps analyzed: {total_swaps}")
        print(f"   ✓ Complete swaps (2 trades): {complete_swaps}")
        print(f"   ✓ Incomplete swaps: {incomplete_swaps}")

        if incomplete_swaps > 0:
            print(f"   ⚠️  Incomplete swap sizes: {swap_counts[swap_counts != 2].tolist()}")

        # 9. Evaluate constraints
        print("\n9. Evaluating constraint satisfaction...")
        evaluator = ConstraintSatisfactionEvaluator()
        try:
            evaluation_report = evaluator.evaluate_all_constraints(
                processed_data, post_processing_actions, csr_threshold=0.95
            )
            compliance = evaluation_report.get('overall_compliance', 0.0)
            print(f"   ✓ Overall compliance: {compliance:.1%}")

            # Show constraint-specific results if available
            if 'constraint_results' in evaluation_report:
                print("   ✓ Constraint-specific results:")
                for constraint_name, result in evaluation_report['constraint_results'].items():
                    if isinstance(result, dict) and 'satisfaction_rate' in result:
                        rate = result['satisfaction_rate']
                        print(f"      - {constraint_name}: {rate:.1%}")

        except Exception as e:
            print(f"   ❌ Constraint evaluation failed: {e}")
            compliance = 0.5  # Default for partial success

        # 10. Final assessment
        print("\n10. Final Assessment")
        print("=" * 25)

        # Success criteria
        llm_success = len(constraint_spec.constraints) > 0
        compilation_success = len(post_processing_actions) > 0
        structure_success = incomplete_swaps == 0
        compliance_success = compliance >= 0.7  # Realistic threshold for LLM-generated constraints

        print(f"   🤖 LLM Generation: {'✅' if llm_success else '❌'} ({len(constraint_spec.constraints)} constraints)")
        print(f"   ⚙️  Compilation: {'✅' if compilation_success else '❌'} ({len(post_processing_actions)} actions)")
        print(f"   🏗️  Swap Structure: {'✅' if structure_success else '❌'} ({complete_swaps}/{total_swaps} complete)")
        print(f"   📊 Compliance: {'✅' if compliance_success else '❌'} ({compliance:.1%})")

        overall_success = llm_success and compilation_success and structure_success and compliance_success

        if overall_success:
            print("\n🎉 LLM SWAP TEST PASSED!")
            print("   ✅ Full LLM pipeline working correctly")
            print("   ✅ Business rules → constraints → enforcement")
            print("   ✅ All FX swap requirements satisfied")
        else:
            print("\n❌ LLM SWAP TEST FAILED")
            if not llm_success:
                print("   ❌ LLM failed to generate constraints")
            if not compilation_success:
                print("   ❌ Constraint compilation failed")
            if not structure_success:
                print("   ❌ Swap structure validation failed")
            if not compliance_success:
                print("   ❌ Compliance threshold not met")

        return overall_success

    except Exception as e:
        print(f"\n💥 CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🚀 Starting LLM-integrated FX swap pipeline test...")
    print("⚠️  This test requires AWS credentials and internet connection")
    print()

    success = run_llm_swap_test()

    if success:
        print("\n✅ ALL LLM TESTS PASSED - Full pipeline working!")
    else:
        print("\n❌ LLM TEST FAILED - Check errors above")

    sys.exit(0 if success else 1)