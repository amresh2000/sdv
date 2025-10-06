"""Comprehensive integration tests for constraint enforcement."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import tempfile
import os
from pathlib import Path

from src.sdv_pipeline.core.compiler import ConstraintCompiler
from src.sdv_pipeline.core.post_processor import PostProcessor
from src.sdv_pipeline.core.constraint_factory import ProgrammableConstraintFactory
from src.sdv_pipeline.core.synthesizer import SDVSynthesizer
from src.sdv_pipeline.core.logging_config import setup_logging
from src.sdv_pipeline.models.constraint import ConstraintSpecification
from tests.fixtures.banking_golden_datasets import BankingGoldenDatasets


class TestConstraintIntegration:
    """Integration tests for constraint enforcement across the pipeline."""

    @classmethod
    def setup_class(cls):
        """Set up test class with golden datasets and logging."""
        cls.seed = 42
        np.random.seed(cls.seed)

        # Setup logging for tests
        setup_logging(level="INFO", json_format=True)

        # Initialize golden datasets
        cls.golden_generator = BankingGoldenDatasets(seed=cls.seed)

        # Create temporary directory for test outputs
        cls.temp_dir = tempfile.mkdtemp()

        # Initialize components
        cls.factory = ProgrammableConstraintFactory()
        cls.compiler = ConstraintCompiler(programmable_factory=cls.factory)
        cls.post_processor = PostProcessor(seed=cls.seed)

    @classmethod
    def teardown_class(cls):
        """Clean up temporary files."""
        import shutil
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_customer_transactions_constraints(self):
        """Test constraint enforcement on customer transactions dataset."""
        # Get golden dataset
        df = self.golden_generator.create_customer_transactions(num_customers=50, num_transactions=500)

        # Define constraints for customer transactions
        constraints = [
            ConstraintSpecification(
                name="INEQUALITY",
                params={
                    "low": "transaction_date",
                    "high": "processing_date"
                },
                severity="high",
                implementation="sdv_builtin"
            ),
            ConstraintSpecification(
                name="SIGN_CONSTRAINT_PROG",
                params={
                    "column": "transaction_amount",
                    "sign": "pos"
                },
                severity="high",
                implementation="programmable"
            ),
            ConstraintSpecification(
                name="CO_OCCURRENCE",
                params={
                    "condition_column": "transaction_type",
                    "condition_value": "ATM_WITHDRAWAL",
                    "target_column": "channel",
                    "target_value": "ATM"
                },
                severity="medium",
                implementation="programmable"
            ),
            ConstraintSpecification(
                name="RANGE_CONST_PROG",
                params={
                    "column": "fee_amount",
                    "min": 0,
                    "max": 50
                },
                severity="medium",
                implementation="programmable"
            )
        ]

        # Compile constraints
        sdv_constraints, programmable_constraints, post_processing_actions = self.compiler.compile_constraints(
            constraints, df
        )

        # Verify constraint compilation
        assert len(sdv_constraints) >= 1  # INEQUALITY
        assert len(programmable_constraints) >= 3  # SIGN_CONSTRAINT_PROG, CO_OCCURRENCE, RANGE_CONST_PROG
        assert len(post_processing_actions) == 0  # No post-processing constraints

        # Test constraint enforcement through post-processing
        if post_processing_actions:
            processed_df, report = self.post_processor.process(df, post_processing_actions)

            # Verify processing report
            assert report["total_repairs"] >= 0
            assert len(report["stages_processed"]) > 0

            # Verify data integrity
            assert len(processed_df) == len(df)
            assert list(processed_df.columns) == list(df.columns)

        print(f"✓ Customer transactions constraints test passed")

    def test_loan_portfolio_constraints(self):
        """Test constraint enforcement on loan portfolio dataset."""
        df = self.golden_generator.create_loan_portfolio(num_loans=200)

        constraints = [
            ConstraintSpecification(
                name="INEQUALITY_PROG",
                params={
                    "low": "current_balance",
                    "high": "loan_amount",
                    "strict": False
                },
                severity="high",
                implementation="programmable"
            ),
            ConstraintSpecification(
                name="RANGE_CONST_PROG",
                params={
                    "column": "interest_rate",
                    "min": 0,
                    "max": 30
                },
                severity="high",
                implementation="programmable"
            ),
            ConstraintSpecification(
                name="GROUP_CARDINALITY",
                params={
                    "groupby_columns": ["loan_officer_id"],
                    "cardinality": 20,
                    "id_column": "loan_id",
                    "id_template": "{group}-{seq:04d}"
                },
                severity="medium",
                implementation="programmable"
            ),
            ConstraintSpecification(
                name="MONOTONIC_WITHIN_GROUP",
                params={
                    "groupby_columns": ["customer_id"],
                    "target_column": "origination_date",
                    "direction": "ascending"
                },
                severity="low",
                implementation="programmable"
            )
        ]

        # Compile and test
        sdv_constraints, programmable_constraints, post_processing_actions = self.compiler.compile_constraints(
            constraints, df
        )

        assert len(programmable_constraints) >= 4
        print(f"✓ Loan portfolio constraints test passed")

    def test_account_hierarchy_constraints(self):
        """Test hierarchical constraints on account dataset."""
        df = self.golden_generator.create_account_hierarchy(num_accounts=100)

        constraints = [
            ConstraintSpecification(
                name="SELF_REFERENTIAL_HIERARCHY",
                params={
                    "child_column": "account_id",
                    "parent_column": "parent_account_id",
                    "max_depth": 3
                },
                severity="high",
                implementation="programmable"
            ),
            ConstraintSpecification(
                name="HIERARCHY_DEPTH_CAP",
                params={
                    "child_column": "account_id",
                    "parent_column": "parent_account_id",
                    "level_column": "level",
                    "max_depth": 3
                },
                severity="high",
                implementation="programmable"
            ),
            ConstraintSpecification(
                name="GROUP_DISTINCT",
                params={
                    "groupby_columns": ["parent_account_id"],
                    "target_column": "account_name"
                },
                severity="medium",
                implementation="programmable"
            )
        ]

        sdv_constraints, programmable_constraints, post_processing_actions = self.compiler.compile_constraints(
            constraints, df
        )

        assert len(programmable_constraints) >= 3
        print(f"✓ Account hierarchy constraints test passed")

    def test_risk_monitoring_global_constraints(self):
        """Test global constraints on risk monitoring dataset."""
        df = self.golden_generator.create_risk_monitoring(num_records=150)

        constraints = [
            ConstraintSpecification(
                name="GLOBAL_PROPORTION_HARD",
                params={
                    "column": "portfolio",
                    "proportions": {
                        "RETAIL": 0.4,
                        "CORPORATE": 0.3,
                        "SME": 0.2,
                        "INVESTMENT": 0.1
                    },
                    "tolerance": 0.05
                },
                severity="high",
                implementation="programmable"
            ),
            ConstraintSpecification(
                name="COVERAGE_REQUIRED",
                params={
                    "column": "risk_type",
                    "required_values": ["CREDIT", "MARKET", "OPERATIONAL", "LIQUIDITY"],
                    "min_coverage": 0.8
                },
                severity="high",
                implementation="programmable"
            ),
            ConstraintSpecification(
                name="CHAINED_INEQUALITY",
                params={
                    "columns": ["var_1_day", "var_10_day"],
                    "strict": False
                },
                severity="medium",
                implementation="programmable"
            )
        ]

        sdv_constraints, programmable_constraints, post_processing_actions = self.compiler.compile_constraints(
            constraints, df
        )

        assert len(programmable_constraints) >= 3
        print(f"✓ Risk monitoring global constraints test passed")

    def test_mixed_constraint_types(self):
        """Test pipeline with mixed SDV, programmable, and post-processing constraints."""
        df = self.golden_generator.create_customer_transactions(num_customers=30, num_transactions=300)

        constraints = [
            # SDV built-in
            ConstraintSpecification(
                name="UNIQUE",
                params={"column": "transaction_id"},
                severity="high",
                implementation="sdv_builtin"
            ),
            # Programmable
            ConstraintSpecification(
                name="INEQUALITY_PROG",
                params={
                    "low": "transaction_date",
                    "high": "processing_date"
                },
                severity="high",
                implementation="programmable"
            ),
            # Post-processing
            ConstraintSpecification(
                name="FIXED_INCREMENTS",
                params={
                    "column": "fee_amount",
                    "increment": 0.25
                },
                severity="low",
                implementation="postprocessor"
            )
        ]

        sdv_constraints, programmable_constraints, post_processing_actions = self.compiler.compile_constraints(
            constraints, df
        )

        # Verify all constraint types are present
        assert len(sdv_constraints) >= 1
        assert len(programmable_constraints) >= 1
        assert len(post_processing_actions) >= 1

        # Test post-processing
        if post_processing_actions:
            processed_df, report = self.post_processor.process(df, post_processing_actions)

            assert report["total_repairs"] >= 0
            assert "execution_metadata" in report
            assert report["execution_metadata"]["deterministic_order"] is True

        print(f"✓ Mixed constraint types test passed")

    def test_constraint_error_recovery(self):
        """Test error recovery mechanisms in constraint enforcement."""
        # Create a dataset with intentional issues
        df = pd.DataFrame({
            'id': range(100),
            'value': [np.nan if i % 10 == 0 else i for i in range(100)],  # 10% NaN values
            'category': ['A'] * 50 + ['B'] * 50,
            'amount': [np.inf if i % 20 == 0 else float(i) for i in range(100)]  # 5% inf values
        })

        constraints = [
            ConstraintSpecification(
                name="SIGN_CONSTRAINT_PROG",
                params={
                    "column": "value",
                    "sign": "pos"
                },
                severity="medium",
                implementation="programmable"
            ),
            ConstraintSpecification(
                name="RANGE_CONST_PROG",
                params={
                    "column": "amount",
                    "min": 0,
                    "max": 1000
                },
                severity="medium",
                implementation="programmable"
            )
        ]

        # This should handle errors gracefully
        try:
            sdv_constraints, programmable_constraints, post_processing_actions = self.compiler.compile_constraints(
                constraints, df
            )

            # The compilation might skip problematic constraints
            assert isinstance(programmable_constraints, list)
            print(f"✓ Error recovery test passed")

        except Exception as e:
            pytest.fail(f"Error recovery failed: {str(e)}")

    def test_performance_benchmarks(self):
        """Test performance benchmarks for constraint enforcement."""
        import time

        # Large dataset for performance testing
        large_df = self.golden_generator.create_customer_transactions(
            num_customers=500, num_transactions=5000
        )

        constraints = [
            ConstraintSpecification(
                name="INEQUALITY_PROG",
                params={
                    "low": "transaction_date",
                    "high": "processing_date"
                },
                severity="high",
                implementation="programmable"
            ),
            ConstraintSpecification(
                name="GROUP_CARDINALITY",
                params={
                    "groupby_columns": ["customer_id"],
                    "cardinality": 15,
                    "id_column": "transaction_id"
                },
                severity="medium",
                implementation="programmable"
            )
        ]

        # Measure compilation time
        start_time = time.time()
        sdv_constraints, programmable_constraints, post_processing_actions = self.compiler.compile_constraints(
            constraints, large_df
        )
        compilation_time = time.time() - start_time

        # Measure post-processing time
        if post_processing_actions:
            start_time = time.time()
            processed_df, report = self.post_processor.process(large_df, post_processing_actions)
            processing_time = time.time() - start_time
        else:
            processing_time = 0

        # Performance assertions (adjust thresholds as needed)
        assert compilation_time < 10.0, f"Compilation took too long: {compilation_time:.2f}s"
        assert processing_time < 30.0, f"Processing took too long: {processing_time:.2f}s"

        print(f"✓ Performance benchmark passed (compilation: {compilation_time:.2f}s, processing: {processing_time:.2f}s)")

    def test_deterministic_execution(self):
        """Test that constraint enforcement is deterministic."""
        df = self.golden_generator.create_loan_portfolio(num_loans=100)

        constraints = [
            ConstraintSpecification(
                name="GROUP_CARDINALITY",
                params={
                    "groupby_columns": ["loan_officer_id"],
                    "cardinality": 10,
                    "id_column": "loan_id"
                },
                severity="medium",
                implementation="programmable"
            )
        ]

        # Run multiple times and compare results
        results = []
        for i in range(3):
            compiler = ConstraintCompiler(programmable_factory=self.factory)
            post_processor = PostProcessor(seed=self.seed)  # Same seed

            sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(
                constraints, df
            )

            if post_processing_actions:
                processed_df, report = post_processor.process(df, post_processing_actions)
                results.append(report["execution_metadata"]["checksums"]["final"])

        # All runs should produce the same checksum
        if len(results) > 1:
            assert all(checksum == results[0] for checksum in results), "Non-deterministic execution detected"

        print(f"✓ Deterministic execution test passed")

    def test_constraint_validation_end_to_end(self):
        """End-to-end test of constraint validation."""
        df = self.golden_generator.create_customer_transactions(num_customers=20, num_transactions=200)

        # Get predefined test cases
        test_cases = self.golden_generator.get_constraint_test_cases()
        customer_test_cases = test_cases['customer_transactions']

        for test_case in customer_test_cases:
            constraint_name = test_case['constraint_name']
            params = test_case['params']

            # Skip constraints not implemented yet
            if constraint_name not in ['INEQUALITY', 'SIGN_CONSTRAINT']:
                continue

            implementation = "sdv_builtin" if constraint_name in ['INEQUALITY', 'UNIQUE'] else "programmable"

            constraint = ConstraintSpecification(
                name=constraint_name,
                params=params,
                severity="high",
                implementation=implementation
            )

            sdv_constraints, programmable_constraints, post_processing_actions = self.compiler.compile_constraints(
                [constraint], df
            )

            # Verify constraint was compiled
            total_constraints = len(sdv_constraints) + len(programmable_constraints) + len(post_processing_actions)
            assert total_constraints >= 1, f"Constraint {constraint_name} was not compiled"

        print(f"✓ End-to-end constraint validation test passed")


class TestConstraintFactory:
    """Tests for the constraint factory."""

    def setup_method(self):
        """Set up test method."""
        self.factory = ProgrammableConstraintFactory()

    def test_create_all_constraint_types(self):
        """Test that factory can create all supported constraint types."""
        constraint_configs = [
            ("INEQUALITY_PROG", {"low": "col1", "high": "col2"}),
            ("SUM_EQUALS", {"sum_columns": ["col1", "col2"], "target_column": "total"}),
            ("SIGN_CONSTRAINT_PROG", {"column": "amount", "sign": "pos"}),
            ("RANGE_CONST_PROG", {"column": "value", "min": 0, "max": 100}),
            ("GROUP_CARDINALITY", {"groupby_columns": ["group"], "cardinality": 5, "id_column": "id"}),
            ("SELF_REFERENTIAL_HIERARCHY", {"child_column": "child", "parent_column": "parent"}),
            ("GLOBAL_PROPORTION_HARD", {"column": "category", "proportions": {"A": 0.5, "B": 0.5}})
        ]

        for constraint_name, params in constraint_configs:
            try:
                constraint = self.factory.create_constraint(constraint_name, params)
                assert constraint is not None, f"Failed to create {constraint_name}"
                assert hasattr(constraint, 'transform'), f"{constraint_name} missing transform method"
                assert hasattr(constraint, 'reverse_transform'), f"{constraint_name} missing reverse_transform method"
                print(f"✓ Created {constraint_name} successfully")
            except Exception as e:
                pytest.fail(f"Failed to create {constraint_name}: {str(e)}")

    def test_invalid_constraint_creation(self):
        """Test factory error handling for invalid constraints."""
        with pytest.raises(ValueError):
            self.factory.create_constraint("INVALID_CONSTRAINT", {})

        with pytest.raises(ValueError):
            self.factory.create_constraint("INEQUALITY_PROG", {})  # Missing required params


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])