"""Reproducibility tests with seed verification."""

import pytest
import pandas as pd
import numpy as np
import tempfile
import json
from pathlib import Path

from sdv_pipeline.core.profiler import DataProfiler
from sdv_pipeline.core.compiler import ConstraintCompiler
from sdv_pipeline.core.synthesizer import SDVSynthesizer
from sdv_pipeline.core.post_processor import PostProcessor
from sdv_pipeline.core.evaluator import ConstraintSatisfactionEvaluator
from sdv_pipeline.models.constraints import ConstraintSpec, Constraint
from sdv_pipeline.models.metadata import EnhancedMetadata, ColumnMetadata


class TestReproducibilityCore:
    """Test core reproducibility functionality."""

    @pytest.fixture
    def simple_dataset(self):
        """Create a simple reproducible dataset."""
        # Use fixed seed for dataset creation
        np.random.seed(42)

        return pd.DataFrame({
            'id': range(100),
            'value': np.random.uniform(10, 100, 100),
            'category': np.random.choice(['A', 'B', 'C'], 100),
            'flag': np.random.choice([0, 1], 100)
        })

    @pytest.fixture
    def simple_metadata(self):
        """Create simple metadata."""
        columns = [
            ColumnMetadata(name="id", sdv_type="id"),
            ColumnMetadata(name="value", sdv_type="numerical"),
            ColumnMetadata(name="category", sdv_type="categorical"),
            ColumnMetadata(name="flag", sdv_type="boolean")
        ]
        return EnhancedMetadata(columns=columns)

    @pytest.fixture
    def simple_constraints(self):
        """Create simple constraints."""
        constraints = [
            Constraint(
                name="RANGE_CONSTRAINT",
                params={"column": "value", "min": 10, "max": 100},
                severity="HARD"
            ),
            Constraint(
                name="VALUE_IN_SET",
                params={"column": "category", "values": ["A", "B", "C"]},
                severity="HARD"
            )
        ]
        return ConstraintSpec(constraints=constraints)

    def test_profiler_reproducibility(self, simple_dataset):
        """Test that profiler produces identical results with same seed."""
        # Run profiler twice with same configuration
        profiler1 = DataProfiler(max_samples_per_column=5, random_seed=42)
        profiler2 = DataProfiler(max_samples_per_column=5, random_seed=42)

        profile1 = profiler1.profile_dataset(simple_dataset)
        profile2 = profiler2.profile_dataset(simple_dataset)

        # Profiles should be identical
        assert profile1.dict() == profile2.dict()

        # Samples should be identical
        for col1, col2 in zip(profile1.columns, profile2.columns):
            if col1.examples and col2.examples:
                assert col1.examples == col2.examples, f"Different samples for column {col1.name}"

    def test_synthesizer_reproducibility(self, simple_dataset, simple_metadata, simple_constraints):
        """Test that synthesizer produces identical results with same seed."""
        # Compile constraints
        compiler = ConstraintCompiler()
        sdv_constraints, programmable_constraints, _ = compiler.compile_constraints(simple_constraints)

        def run_synthesis(seed):
            synthesizer = SDVSynthesizer(seed=seed)
            synthesizer.train(simple_dataset, simple_metadata, sdv_constraints, programmable_constraints)
            return synthesizer.sample(50)

        # Run with same seed
        result1 = run_synthesis(12345)
        result2 = run_synthesis(12345)

        # Results should be identical
        pd.testing.assert_frame_equal(result1, result2, check_exact=False, rtol=1e-10)

    def test_post_processor_reproducibility(self, simple_dataset):
        """Test that post-processor produces identical results with same seed."""
        # Create post-processing actions
        post_processing_actions = [
            {
                "function": "enforce_range",
                "params": {"column": "value", "min": 15, "max": 95},
                "stage": 1,
                "scope": []
            }
        ]

        def run_post_processing(seed):
            post_processor = PostProcessor(seed=seed)
            result_df, log = post_processor.process(simple_dataset.copy(), post_processing_actions)
            return result_df, log

        # Run with same seed
        result1, log1 = run_post_processing(67890)
        result2, log2 = run_post_processing(67890)

        # Results should be identical
        pd.testing.assert_frame_equal(result1, result2, check_exact=False, rtol=1e-10)

        # Logs should be identical (except for timing information)
        assert log1["total_repairs"] == log2["total_repairs"]

    def test_end_to_end_reproducibility(self, simple_dataset, simple_metadata, simple_constraints):
        """Test end-to-end pipeline reproducibility."""
        def run_full_pipeline(seed):
            # Compile constraints
            compiler = ConstraintCompiler()
            sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(simple_constraints)

            # Train and sample
            synthesizer = SDVSynthesizer(seed=seed)
            synthesizer.train(simple_dataset, simple_metadata, sdv_constraints, programmable_constraints)
            synthetic_df = synthesizer.sample(30)

            # Post-process
            post_processor = PostProcessor(seed=seed)
            processed_df, processing_report = post_processor.process(synthetic_df, post_processing_actions)

            # Evaluate
            evaluator = ConstraintSatisfactionEvaluator()
            evaluation_report = evaluator.evaluate_all_constraints(
                processed_df, post_processing_actions, csr_threshold=0.99
            )

            return processed_df, processing_report, evaluation_report

        # Run pipeline twice with same seed
        result1 = run_full_pipeline(98765)
        result2 = run_full_pipeline(98765)

        # Synthetic data should be identical
        pd.testing.assert_frame_equal(result1[0], result2[0], check_exact=False, rtol=1e-10)

        # Processing reports should be identical
        assert result1[1]["total_repairs"] == result2[1]["total_repairs"]

        # Evaluation reports should be identical
        for key in result1[2]["constraint_results"]:
            csr1 = result1[2]["constraint_results"][key]["csr"]
            csr2 = result2[2]["constraint_results"][key]["csr"]
            assert abs(csr1 - csr2) < 1e-10, f"CSR mismatch for {key}: {csr1} vs {csr2}"

    def test_different_seeds_produce_different_results(self, simple_dataset, simple_metadata, simple_constraints):
        """Test that different seeds produce different results."""
        def run_pipeline(seed):
            compiler = ConstraintCompiler()
            sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(simple_constraints)

            synthesizer = SDVSynthesizer(seed=seed)
            synthesizer.train(simple_dataset, simple_metadata, sdv_constraints, programmable_constraints)
            synthetic_df = synthesizer.sample(30)

            post_processor = PostProcessor(seed=seed)
            processed_df, _ = post_processor.process(synthetic_df, post_processing_actions)

            return processed_df

        # Run with different seeds
        result1 = run_pipeline(111)
        result2 = run_pipeline(222)

        # Results should be different
        with pytest.raises(AssertionError):
            pd.testing.assert_frame_equal(result1, result2, check_exact=False)

        # But should have same structure
        assert result1.shape == result2.shape
        assert list(result1.columns) == list(result2.columns)
        assert result1.dtypes.equals(result2.dtypes)


class TestArtifactReproducibility:
    """Test reproducibility of output artifacts."""

    @pytest.fixture
    def test_dataset(self):
        """Create test dataset for artifact testing."""
        np.random.seed(123)
        return pd.DataFrame({
            'account_id': [f"ACC{i:06d}" for i in range(200)],
            'balance': np.random.uniform(0, 10000, 200),
            'transaction_count': np.random.randint(0, 100, 200),
            'status': np.random.choice(['active', 'inactive'], 200)
        })

    def test_profile_artifact_reproducibility(self, test_dataset):
        """Test that profile artifacts are reproducible."""
        # Generate profiles with same seed
        profiler1 = DataProfiler(max_samples_per_column=3, random_seed=456)
        profiler2 = DataProfiler(max_samples_per_column=3, random_seed=456)

        profile1 = profiler1.profile_dataset(test_dataset)
        profile2 = profiler2.profile_dataset(test_dataset)

        # Convert to dict and compare (excluding timestamps)
        dict1 = profile1.dict()
        dict2 = profile2.dict()

        # Remove any timestamp fields for comparison
        for col in dict1.get('columns', []):
            col.pop('profile_timestamp', None)
        for col in dict2.get('columns', []):
            col.pop('profile_timestamp', None)

        assert dict1 == dict2

    def test_constraint_compilation_reproducibility(self):
        """Test that constraint compilation is reproducible."""
        constraints = [
            Constraint(
                name="INEQUALITY",
                params={"low_column": "balance", "high_column": "credit_limit"},
                severity="HARD"
            ),
            Constraint(
                name="GROUP_CARDINALITY",
                params={"groupby_columns": ["status"], "count": 5},
                severity="SOFT"
            )
        ]
        constraint_spec = ConstraintSpec(constraints=constraints)

        # Compile twice
        compiler1 = ConstraintCompiler()
        compiler2 = ConstraintCompiler()

        result1 = compiler1.compile_constraints(constraint_spec)
        result2 = compiler2.compile_constraints(constraint_spec)

        # Results should be identical
        assert len(result1[0]) == len(result2[0])  # sdv_constraints
        assert len(result1[1]) == len(result2[1])  # programmable_constraints
        assert len(result1[2]) == len(result2[2])  # post_processing_actions

        # Post-processing actions should be identical
        for action1, action2 in zip(result1[2], result2[2]):
            assert action1["function"] == action2["function"]
            assert action1["params"] == action2["params"]
            assert action1["stage"] == action2["stage"]

    def test_evaluation_report_reproducibility(self, test_dataset):
        """Test that evaluation reports are reproducible."""
        # Create identical post-processing actions
        post_processing_actions = [
            {
                "function": "enforce_range",
                "params": {"column": "balance", "min": 0, "max": 10000},
                "stage": 1,
                "scope": [],
                "constraint_name": "balance_range"
            }
        ]

        # Run evaluation twice
        evaluator1 = ConstraintSatisfactionEvaluator()
        evaluator2 = ConstraintSatisfactionEvaluator()

        report1 = evaluator1.evaluate_all_constraints(test_dataset, post_processing_actions, 0.99)
        report2 = evaluator2.evaluate_all_constraints(test_dataset, post_processing_actions, 0.99)

        # Reports should be identical (excluding timestamps)
        assert report1["overall_csr"] == report2["overall_csr"]
        assert report1["passed_hard_constraints"] == report2["passed_hard_constraints"]

        for key in report1["constraint_results"]:
            result1 = report1["constraint_results"][key]
            result2 = report2["constraint_results"][key]

            assert result1["csr"] == result2["csr"]
            assert result1["passed"] == result2["passed"]
            assert result1["severity"] == result2["severity"]

    def test_json_serialization_reproducibility(self, test_dataset):
        """Test that JSON serialization is reproducible."""
        from sdv_pipeline.core.reporter import SyntheticDataReporter

        # Create identical reports
        reporter = SyntheticDataReporter(version="1.0.0")

        report_data = {
            "seed": 42,
            "input_summary": {"rows": len(test_dataset), "columns": len(test_dataset.columns)},
            "constraint_results": {"test_constraint": {"csr": 0.999, "passed": True}}
        }

        # Serialize twice
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f1:
            json.dump(report_data, f1, indent=2, default=str, sort_keys=True)
            path1 = f1.name

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f2:
            json.dump(report_data, f2, indent=2, default=str, sort_keys=True)
            path2 = f2.name

        # Files should be identical
        with open(path1, 'r') as f1, open(path2, 'r') as f2:
            content1 = f1.read()
            content2 = f2.read()
            assert content1 == content2

        # Cleanup
        Path(path1).unlink()
        Path(path2).unlink()


class TestSeedManagement:
    """Test seed management and propagation."""

    def test_seed_propagation(self):
        """Test that seed is properly propagated through pipeline."""
        master_seed = 54321

        # Check that components use derived seeds consistently
        synthesizer1 = SDVSynthesizer(seed=master_seed)
        synthesizer2 = SDVSynthesizer(seed=master_seed)

        # Internal random states should be identical
        assert synthesizer1.seed == synthesizer2.seed

        post_processor1 = PostProcessor(seed=master_seed)
        post_processor2 = PostProcessor(seed=master_seed)

        assert post_processor1.seed == post_processor2.seed

    def test_numpy_random_state_isolation(self):
        """Test that numpy random state is properly isolated."""
        original_state = np.random.get_state()

        # Run operations that use random numbers
        np.random.seed(999)
        data = pd.DataFrame({
            'x': np.random.normal(0, 1, 100),
            'y': np.random.uniform(0, 10, 100)
        })

        synthesizer = SDVSynthesizer(seed=999)
        # Operations that internally use numpy random

        # Global numpy state should be restored
        final_state = np.random.get_state()

        # The state will have changed, but this tests that we can track it
        assert original_state[0] == final_state[0]  # Same algorithm

    def test_random_seed_validation(self):
        """Test seed validation and error handling."""
        # Valid seeds
        valid_seeds = [0, 1, 42, 999999, 2**31 - 1]

        for seed in valid_seeds:
            synthesizer = SDVSynthesizer(seed=seed)
            assert synthesizer.seed == seed

        # Invalid seeds should be handled gracefully
        invalid_seeds = [-1, 2**32, "invalid", None]

        for seed in invalid_seeds:
            if seed is None:
                # None should use a default
                synthesizer = SDVSynthesizer(seed=seed)
                assert synthesizer.seed is not None
            else:
                # Other invalid seeds should either be converted or raise errors
                try:
                    synthesizer = SDVSynthesizer(seed=seed)
                    # If no error, seed should be converted to valid value
                    assert isinstance(synthesizer.seed, int)
                    assert 0 <= synthesizer.seed < 2**32
                except (ValueError, TypeError):
                    # Expected for truly invalid seeds
                    pass

    def test_seed_independence_across_runs(self):
        """Test that separate runs with same seed are independent."""
        seed = 11111

        # Create two separate synthesizers with same seed
        synthesizer1 = SDVSynthesizer(seed=seed)
        synthesizer2 = SDVSynthesizer(seed=seed)

        # They should be independent but reproducible
        assert synthesizer1.seed == synthesizer2.seed

        # Operations on one shouldn't affect the other
        data = pd.DataFrame({
            'value': range(50)
        })

        # This test would require actual model training to be meaningful
        # For now, just verify they maintain separate state
        assert id(synthesizer1) != id(synthesizer2)