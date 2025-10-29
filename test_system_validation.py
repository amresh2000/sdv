#!/usr/bin/env python3
"""
Comprehensive SDV Pipeline v1.4.0 System Validation Test

This script performs a complete system validation to ensure the SDV Pipeline
works correctly after constraint synchronization and cleanup.

Test Phases:
1. Core Component Validation (5 tests)
2. Integration Testing (3 tests)
3. End-to-End Pipeline Testing (2 tests)
4. Constraint System Validation (4 tests)
5. CLI and Usage Testing (2 tests)
"""

import sys
import os
import traceback
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any
import tempfile
import json

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def print_phase_header(phase_num: int, phase_name: str):
    """Print formatted phase header."""
    print(f"\n{'='*60}")
    print(f"📋 PHASE {phase_num}: {phase_name}")
    print(f"{'='*60}")

def print_test_result(test_name: str, success: bool, details: str = ""):
    """Print formatted test result."""
    status = "✅ PASS" if success else "❌ FAIL"
    print(f"{status}: {test_name}")
    if details:
        print(f"    {details}")

def print_summary(results: Dict[str, bool]):
    """Print final test summary."""
    print(f"\n{'='*60}")
    print("📊 FINAL VALIDATION SUMMARY")
    print(f"{'='*60}")

    total_tests = len(results)
    passed_tests = sum(results.values())
    failed_tests = total_tests - passed_tests

    print(f"Total Tests: {total_tests}")
    print(f"✅ Passed: {passed_tests}")
    print(f"❌ Failed: {failed_tests}")
    print(f"Success Rate: {(passed_tests/total_tests)*100:.1f}%")

    if failed_tests > 0:
        print("\n❌ FAILED TESTS:")
        for test_name, success in results.items():
            if not success:
                print(f"  - {test_name}")

    overall_success = failed_tests == 0
    print(f"\n🎯 OVERALL RESULT: {'SYSTEM VALIDATED ✅' if overall_success else 'VALIDATION FAILED ❌'}")
    return overall_success

class SystemValidator:
    """Comprehensive system validation class."""

    def __init__(self):
        self.results = {}
        self.temp_dir = tempfile.mkdtemp()
        print(f"🚀 Starting SDV Pipeline v1.4.0 System Validation")
        print(f"📁 Temporary directory: {self.temp_dir}")

    def run_all_tests(self):
        """Run all validation phases."""
        try:
            self.phase1_core_validation()
            self.phase2_integration_testing()
            self.phase3_end_to_end_testing()
            self.phase4_constraint_validation()
            self.phase5_cli_testing()

            return print_summary(self.results)

        except Exception as e:
            print(f"\n💥 CRITICAL ERROR: {str(e)}")
            traceback.print_exc()
            return False

    def phase1_core_validation(self):
        """Phase 1: Core Component Validation."""
        print_phase_header(1, "Core Component Validation")

        # Test 1.1: Registry Loading and Constraint Count
        try:
            from src.sdv_pipeline.utils.registry import ConstraintRegistry
            registry = ConstraintRegistry()
            version = registry.get_version()
            constraints = registry.get_all_constraints()
            constraint_count = len(constraints)

            success = (version == "1.4.0" and constraint_count == 37)
            details = f"Version: {version}, Count: {constraint_count}"
            print_test_result("1.1 Registry Loading and Constraint Count", success, details)
            self.results["1.1_registry_loading"] = success

            # Check removed constraints are gone
            removed_constraints = ['INEQUALITY_PROG', 'RANGE_CONST_PROG', 'SIGN_CONSTRAINT_PROG',
                                 'HIERARCHY_DEPTH_CAP', 'SELF_REFERENTIAL_HIERARCHY']
            constraint_names = [c['name'] for c in constraints]
            found_removed = [name for name in removed_constraints if name in constraint_names]

            success = len(found_removed) == 0
            details = f"Removed constraints found: {found_removed}" if found_removed else "All removed constraints eliminated"
            print_test_result("1.1b Removed Constraints Verification", success, details)
            self.results["1.1b_removed_constraints"] = success

        except Exception as e:
            print_test_result("1.1 Registry Loading and Constraint Count", False, str(e))
            self.results["1.1_registry_loading"] = False
            self.results["1.1b_removed_constraints"] = False

        # Test 1.2: Constraint Factory Creation
        try:
            from src.sdv_pipeline.core.constraint_factory import ProgrammableConstraintFactory
            factory = ProgrammableConstraintFactory()
            supported_constraints = factory.get_supported_constraints()

            # Test creating a few key constraints
            test_constraints = [
                ("SUM_EQUALS", {"sum_columns": ["a", "b"], "target_column": "total"}),
                ("GROUP_CARDINALITY", {"groupby_columns": ["group"], "cardinality": 5, "id_column": "id"}),
                ("CO_OCCURRENCE", {"condition_column": "type", "condition_value": "A", "target_column": "status", "target_value": "active"})
            ]

            creation_success = True
            for constraint_name, params in test_constraints:
                try:
                    constraint = factory.create_constraint(constraint_name, params)
                    if constraint is None:
                        creation_success = False
                except Exception:
                    creation_success = False

            success = len(supported_constraints) == 15 and creation_success
            details = f"Supported: {len(supported_constraints)}, Creation tests passed: {creation_success}"
            print_test_result("1.2 Constraint Factory Creation", success, details)
            self.results["1.2_constraint_factory"] = success

        except Exception as e:
            print_test_result("1.2 Constraint Factory Creation", False, str(e))
            self.results["1.2_constraint_factory"] = False

        # Test 1.3: Core Module Imports
        try:
            import_success = True
            modules_to_test = [
                "src.sdv_pipeline.core.compiler",
                "src.sdv_pipeline.core.post_processor",
                "src.sdv_pipeline.core.synthesizer",
                "src.sdv_pipeline.core.profiler",
                "src.sdv_pipeline.models.constraints"
            ]

            for module_name in modules_to_test:
                try:
                    __import__(module_name)
                except Exception:
                    import_success = False
                    break

            print_test_result("1.3 Core Module Imports", import_success)
            self.results["1.3_module_imports"] = import_success

        except Exception as e:
            print_test_result("1.3 Core Module Imports", False, str(e))
            self.results["1.3_module_imports"] = False

        # Test 1.4: Data Loading and Profiling
        try:
            from src.sdv_pipeline.core.profiler import DataProfiler

            # Load sample data
            sample_data_path = "tests/data/sample_financial_data.csv"
            if os.path.exists(sample_data_path):
                df = pd.read_csv(sample_data_path)
                profiler = DataProfiler()
                profile = profiler.profile_dataset(df)

                success = profile is not None and len(df) > 0
                details = f"Rows: {len(df)}, Columns: {len(df.columns)}, Profile created: {profile is not None}"
            else:
                # Create minimal test data
                df = pd.DataFrame({
                    'account_id': ['ACC001', 'ACC002', 'ACC003'],
                    'amount': [100.0, 200.0, 300.0],
                    'status': ['active', 'active', 'inactive']
                })
                profiler = DataProfiler()
                profile = profiler.profile_dataset(df)
                success = profile is not None
                details = f"Test data created, Profile: {profile is not None}"

            print_test_result("1.4 Data Loading and Profiling", success, details)
            self.results["1.4_data_profiling"] = success

        except Exception as e:
            print_test_result("1.4 Data Loading and Profiling", False, str(e))
            self.results["1.4_data_profiling"] = False

        # Test 1.5: Configuration and CLI
        try:
            from src.sdv_pipeline.cli import app
            import typer

            # Test CLI loads without errors
            success = app is not None and isinstance(app, typer.Typer)
            details = f"CLI app loaded: {success}"
            print_test_result("1.5 Configuration and CLI", success, details)
            self.results["1.5_cli_loading"] = success

        except Exception as e:
            print_test_result("1.5 Configuration and CLI", False, str(e))
            self.results["1.5_cli_loading"] = False

    def phase2_integration_testing(self):
        """Phase 2: Integration Testing."""
        print_phase_header(2, "Integration Testing")

        # Test 2.1: Constraint Compilation Pipeline
        try:
            from src.sdv_pipeline.core.compiler import ConstraintCompiler
            from src.sdv_pipeline.models.constraints import ConstraintSpec, Constraint

            # Create test constraints
            constraints = [
                Constraint(name="UNIQUE", params={"column": "account_id"}),
                Constraint(name="SUM_EQUALS", params={"sum_columns": ["amount"], "target_column": "total"})
            ]
            constraint_spec = ConstraintSpec(constraints=constraints)

            # Create test dataframe
            df = pd.DataFrame({
                'account_id': ['ACC001', 'ACC002', 'ACC003'],
                'amount': [100.0, 200.0, 300.0],
                'total': [100.0, 200.0, 300.0]
            })

            compiler = ConstraintCompiler()
            sdv_constraints, prog_constraints, post_actions = compiler.compile_constraints(constraint_spec)

            success = (isinstance(sdv_constraints, list) and
                      isinstance(prog_constraints, list) and
                      isinstance(post_actions, list))
            details = f"SDV: {len(sdv_constraints)}, Programmable: {len(prog_constraints)}, Post: {len(post_actions)}"
            print_test_result("2.1 Constraint Compilation Pipeline", success, details)
            self.results["2.1_compilation"] = success

        except Exception as e:
            print_test_result("2.1 Constraint Compilation Pipeline", False, str(e))
            self.results["2.1_compilation"] = False

        # Test 2.2: Post-Processing Pipeline
        try:
            from src.sdv_pipeline.core.post_processor import PostProcessor
            from src.sdv_pipeline.core.compiler import EnforcementAction

            # Create test data with violations
            df = pd.DataFrame({
                'account_id': ['ACC001', 'ACC001', 'ACC003'],  # Duplicate for UNIQUE test
                'amount': [100.0, 200.0, 300.0],
                'total': [90.0, 200.0, 310.0]  # Sum violations
            })

            post_processor = PostProcessor(seed=42)

            # Create a simple post-processing action
            test_actions = [EnforcementAction(
                constraint_name='VALUE_IN_SET',
                stage=1,
                implementation='post_processor',
                action_type='post_processor',
                params={'target_column': 'account_id', 'value_set': ['ACC001', 'ACC002', 'ACC003']}
            )]

            processed_df, stats = post_processor.process(df, test_actions)

            success = (processed_df is not None and
                      isinstance(stats, dict) and
                      len(processed_df) > 0)
            details = f"Processed rows: {len(processed_df)}, Stats: {bool(stats)}"
            print_test_result("2.2 Post-Processing Pipeline", success, details)
            self.results["2.2_post_processing"] = success

        except Exception as e:
            print_test_result("2.2 Post-Processing Pipeline", False, str(e))
            self.results["2.2_post_processing"] = False

        # Test 2.3: Component Communication
        try:
            from src.sdv_pipeline.core.profiler import DataProfiler
            from src.sdv_pipeline.core.compiler import ConstraintCompiler

            # Test data flow through components
            df = pd.DataFrame({
                'account_id': ['ACC001', 'ACC002', 'ACC003'],
                'amount': [100.0, 200.0, 300.0],
                'status': ['active', 'active', 'inactive']
            })

            # Step 1: Profile data
            profiler = DataProfiler()
            profile = profiler.profile_dataset(df)

            # Step 2: Compile constraints
            constraints = [Constraint(name="UNIQUE", params={"column": "account_id"})]
            compiler = ConstraintCompiler()
            constraint_spec = ConstraintSpec(constraints=constraints)
            compiled = compiler.compile_constraints(constraint_spec)

            success = (profile is not None and compiled is not None)
            details = f"Profile: {profile is not None}, Compilation: {compiled is not None}"
            print_test_result("2.3 Component Communication", success, details)
            self.results["2.3_communication"] = success

        except Exception as e:
            print_test_result("2.3 Component Communication", False, str(e))
            self.results["2.3_communication"] = False

    def phase3_end_to_end_testing(self):
        """Phase 3: End-to-End Pipeline Testing."""
        print_phase_header(3, "End-to-End Pipeline Testing")

        # Test 3.1: Complete Synthetic Data Generation
        try:
            from src.sdv_pipeline.core.synthesizer import SDVSynthesizer
            from src.sdv_pipeline.core.compiler import ConstraintCompiler
            from src.sdv_pipeline.models.constraints import Constraint, ConstraintSpec
            from src.sdv_pipeline.models.metadata import EnhancedMetadata, ColumnMetadata

            # Create realistic financial test data
            df = pd.DataFrame({
                'account_id': [f'ACC{i:03d}' for i in range(1, 11)],
                'customer_id': [f'CUST{i:03d}' for i in range(1, 11)],
                'balance': np.random.uniform(100, 10000, 10),
                'account_type': np.random.choice(['checking', 'savings'], 10),
                'status': ['active'] * 8 + ['inactive'] * 2
            })

            # Apply basic constraints
            constraints = [
                Constraint(name="UNIQUE", params={"column": "account_id"})
            ]

            compiler = ConstraintCompiler()
            constraint_spec = ConstraintSpec(constraints=constraints)
            sdv_constraints, _, _ = compiler.compile_constraints(constraint_spec)

            # Generate synthetic data
            # Create simple metadata
            columns = [
                ColumnMetadata(name="account_id", sdv_type="categorical"),
                ColumnMetadata(name="customer_id", sdv_type="categorical"),
                ColumnMetadata(name="balance", sdv_type="numerical"),
                ColumnMetadata(name="account_type", sdv_type="categorical"),
                ColumnMetadata(name="status", sdv_type="categorical")
            ]
            metadata = EnhancedMetadata(columns=columns)

            synthesizer = SDVSynthesizer(seed=42)
            synthesizer.train(df, metadata, sdv_constraints, [])
            synthetic_df = synthesizer.sample(15)

            success = (synthetic_df is not None and
                      len(synthetic_df) == 15 and
                      set(synthetic_df.columns) == set(df.columns))
            details = f"Generated {len(synthetic_df)} rows with {len(synthetic_df.columns)} columns"
            print_test_result("3.1 Complete Synthetic Data Generation", success, details)
            self.results["3.1_synthetic_generation"] = success

        except Exception as e:
            print_test_result("3.1 Complete Synthetic Data Generation", False, str(e))
            self.results["3.1_synthetic_generation"] = False

        # Test 3.2: Banking Domain Workflow
        try:
            # Simulate realistic banking workflow
            banking_data = pd.DataFrame({
                'transaction_id': [f'TXN{i:06d}' for i in range(1, 21)],
                'customer_id': [f'CUST{(i-1)//4 + 1:03d}' for i in range(1, 21)],
                'amount': np.random.uniform(10, 1000, 20),
                'transaction_type': np.random.choice(['debit', 'credit', 'transfer'], 20),
                'fee_amount': np.random.uniform(0, 10, 20)
            })

            # Apply multiple constraint types
            constraints = [
                Constraint(name="UNIQUE", params={"column": "transaction_id"}),
                Constraint(name="GROUP_CARDINALITY", params={
                    "groupby_columns": ["customer_id"],
                    "cardinality": 4,
                    "id_column": "transaction_id"
                })
            ]

            compiler = ConstraintCompiler()
            constraint_spec = ConstraintSpec(constraints=constraints)
            compiled = compiler.compile_constraints(constraint_spec)

            success = compiled is not None and len(compiled[0]) >= 1  # At least UNIQUE compiled
            details = f"Banking data: {len(banking_data)} rows, Constraints compiled: {success}"
            print_test_result("3.2 Banking Domain Workflow", success, details)
            self.results["3.2_banking_workflow"] = success

        except Exception as e:
            print_test_result("3.2 Banking Domain Workflow", False, str(e))
            self.results["3.2_banking_workflow"] = False

    def phase4_constraint_validation(self):
        """Phase 4: Constraint System Validation."""
        print_phase_header(4, "Constraint System Validation")

        # Test 4.1: All 37 Constraints Functional
        try:
            from src.sdv_pipeline.utils.registry import ConstraintRegistry

            registry = ConstraintRegistry()
            all_constraints = registry.get_all_constraints()
            constraint_names = [c['name'] for c in all_constraints]

            # Check that we have exactly the expected constraints
            expected_count = 37
            actual_count = len(constraint_names)

            success = actual_count == expected_count
            details = f"Expected: {expected_count}, Actual: {actual_count}"
            print_test_result("4.1 All 37 Constraints Present", success, details)
            self.results["4.1_constraint_count"] = success

        except Exception as e:
            print_test_result("4.1 All 37 Constraints Present", False, str(e))
            self.results["4.1_constraint_count"] = False

        # Test 4.2: Constraint Categories Coverage
        try:
            from src.sdv_pipeline.utils.registry import ConstraintRegistry

            registry = ConstraintRegistry()
            constraints_by_impl = registry.get_constraints_by_implementation()

            # Check implementation categories
            has_sdv = 'sdv_builtin' in constraints_by_impl
            has_programmable = 'programmable' in constraints_by_impl
            has_postprocessor = 'postprocessor' in constraints_by_impl
            has_alias = 'alias' in constraints_by_impl

            success = has_sdv and has_programmable and has_postprocessor
            details = f"SDV: {has_sdv}, Programmable: {has_programmable}, Post: {has_postprocessor}, Alias: {has_alias}"
            print_test_result("4.2 Constraint Categories Coverage", success, details)
            self.results["4.2_categories"] = success

        except Exception as e:
            print_test_result("4.2 Constraint Categories Coverage", False, str(e))
            self.results["4.2_categories"] = False

        # Test 4.3: Constraint Combinations
        try:
            from src.sdv_pipeline.core.compiler import ConstraintCompiler
            from src.sdv_pipeline.models.constraints import Constraint, ConstraintSpec

            df = pd.DataFrame({
                'id': range(1, 11),
                'group': ['A', 'B'] * 5,
                'value': range(10, 20),
                'status': ['active'] * 10
            })

            # Multiple constraints on same data
            constraints = [
                Constraint(name="UNIQUE", params={"column": "id"}),
                Constraint(name="VALUE_IN_SET", params={"target_column": "status", "value_set": ["active", "inactive"]})
            ]

            compiler = ConstraintCompiler()
            constraint_spec = ConstraintSpec(constraints=constraints)
            sdv_constraints, prog_constraints, post_actions = compiler.compile_constraints(constraint_spec)

            total_constraints = len(sdv_constraints) + len(prog_constraints) + len(post_actions)
            success = total_constraints >= 2
            details = f"Total constraints compiled: {total_constraints}"
            print_test_result("4.3 Constraint Combinations", success, details)
            self.results["4.3_combinations"] = success

        except Exception as e:
            print_test_result("4.3 Constraint Combinations", False, str(e))
            self.results["4.3_combinations"] = False

        # Test 4.4: Banking-Specific Scenarios
        try:
            from tests.fixtures.banking_golden_datasets import BankingGoldenDatasets

            # Test banking golden datasets can be created
            generator = BankingGoldenDatasets(seed=42)
            customer_data = generator.create_customer_transactions(num_customers=5, num_transactions=20)

            success = (customer_data is not None and
                      len(customer_data) == 20 and
                      'customer_id' in customer_data.columns)
            details = f"Banking data generated: {len(customer_data)} transactions"
            print_test_result("4.4 Banking-Specific Scenarios", success, details)
            self.results["4.4_banking_scenarios"] = success

        except Exception as e:
            print_test_result("4.4 Banking-Specific Scenarios", False, str(e))
            self.results["4.4_banking_scenarios"] = False

    def phase5_cli_testing(self):
        """Phase 5: CLI and Usage Testing."""
        print_phase_header(5, "CLI and Usage Testing")

        # Test 5.1: CLI Command Structure
        try:
            from src.sdv_pipeline.cli import app

            # Test CLI has expected structure
            success = hasattr(app, 'commands') or hasattr(app, 'registered_commands')
            details = f"CLI app structure valid: {success}"
            print_test_result("5.1 CLI Command Structure", success, details)
            self.results["5.1_cli_structure"] = success

        except Exception as e:
            print_test_result("5.1 CLI Command Structure", False, str(e))
            self.results["5.1_cli_structure"] = False

        # Test 5.2: Real User Workflow Simulation
        try:
            # Simulate complete user workflow
            from src.sdv_pipeline.core.profiler import DataProfiler
            from src.sdv_pipeline.core.compiler import ConstraintCompiler
            from src.sdv_pipeline.core.synthesizer import SDVSynthesizer
            from src.sdv_pipeline.models.constraints import Constraint, ConstraintSpec
            from src.sdv_pipeline.models.metadata import EnhancedMetadata, ColumnMetadata

            # User workflow: Load → Profile → Constrain → Generate

            # Step 1: Load data
            user_data = pd.DataFrame({
                'account_id': [f'USER{i:03d}' for i in range(1, 6)],
                'balance': [1000, 2000, 3000, 4000, 5000],
                'type': ['checking', 'savings', 'checking', 'savings', 'checking']
            })

            # Step 2: Profile
            profiler = DataProfiler()
            profile = profiler.profile_dataset(user_data)

            # Step 3: Apply constraints
            constraints = [Constraint(name="UNIQUE", params={"column": "account_id"})]
            compiler = ConstraintCompiler()
            constraint_spec = ConstraintSpec(constraints=constraints)
            sdv_constraints, _, _ = compiler.compile_constraints(constraint_spec)

            # Step 4: Generate synthetic data
            # Create simple metadata for user data
            columns = [
                ColumnMetadata(name="account_id", sdv_type="categorical"),
                ColumnMetadata(name="balance", sdv_type="numerical"),
                ColumnMetadata(name="type", sdv_type="categorical")
            ]
            metadata = EnhancedMetadata(columns=columns)

            synthesizer = SDVSynthesizer(seed=42)
            synthesizer.train(user_data, metadata, sdv_constraints, [])
            synthetic_data = synthesizer.sample(8)

            success = (profile is not None and
                      synthetic_data is not None and
                      len(synthetic_data) == 8)
            details = f"Workflow complete: Profile={profile is not None}, Synthetic={len(synthetic_data) if synthetic_data is not None else 0} rows"
            print_test_result("5.2 Real User Workflow Simulation", success, details)
            self.results["5.2_user_workflow"] = success

        except Exception as e:
            print_test_result("5.2 Real User Workflow Simulation", False, str(e))
            self.results["5.2_user_workflow"] = False

def main():
    """Main validation function."""
    print(f"🧪 SDV Pipeline v1.4.0 Comprehensive System Validation")
    print(f"⏰ Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    validator = SystemValidator()
    success = validator.run_all_tests()

    print(f"\n⏰ Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Cleanup
    import shutil
    shutil.rmtree(validator.temp_dir, ignore_errors=True)

    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())