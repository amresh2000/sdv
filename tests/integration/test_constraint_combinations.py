"""Integration E2E tests for constraint combinations as specified in constraint_utility.md."""

import pytest
import pandas as pd
import numpy as np
import tempfile
import json
from pathlib import Path
from datetime import datetime, timedelta

from sdv_pipeline.core.profiler import DataProfiler
from sdv_pipeline.core.compiler import ConstraintCompiler
from sdv_pipeline.core.synthesizer import SDVSynthesizer
from sdv_pipeline.core.post_processor import PostProcessor
from sdv_pipeline.core.evaluator import ConstraintSatisfactionEvaluator
from sdv_pipeline.core.privacy import PrivacyEngine
from sdv_pipeline.core.drift_evaluator import DriftEvaluator
from sdv_pipeline.models.constraints import ConstraintSpec, Constraint
from sdv_pipeline.models.metadata import EnhancedMetadata, ColumnMetadata


class TestDatasetA:
    """Dataset A: dates inequality + one-hot + fixed increments + fixed combos."""

    @pytest.fixture
    def dataset_a(self):
        """Create test dataset A with known constraint requirements."""
        np.random.seed(42)

        # Generate base data
        n_rows = 500

        # Date ranges with some violations
        start_dates = pd.date_range("2023-01-01", periods=n_rows, freq="D")
        end_dates = []

        for start in start_dates:
            if np.random.random() < 0.1:  # 10% violations
                end = start - timedelta(days=np.random.randint(1, 30))  # Invalid: end before start
            else:
                end = start + timedelta(days=np.random.randint(1, 90))
            end_dates.append(end)

        # One-hot categories with violations
        categories = np.random.choice(['A', 'B', 'C'], n_rows)
        cat_A = (categories == 'A').astype(int)
        cat_B = (categories == 'B').astype(int)
        cat_C = (categories == 'C').astype(int)

        # Introduce one-hot violations (multiple or none selected)
        violation_mask = np.random.random(n_rows) < 0.05  # 5% violations
        for i in np.where(violation_mask)[0]:
            if np.random.random() < 0.5:
                # Multiple selections
                cat_A[i] = cat_B[i] = 1
            else:
                # No selections
                cat_A[i] = cat_B[i] = cat_C[i] = 0

        # Fixed increments (prices should be multiples of 0.25)
        base_prices = np.random.uniform(10, 100, n_rows)
        prices = []
        for price in base_prices:
            if np.random.random() < 0.15:  # 15% violations
                prices.append(round(price + np.random.uniform(0.01, 0.24), 2))  # Not a quarter
            else:
                prices.append(round(price * 4) / 4)  # Round to quarter

        # Fixed combinations (country-currency pairs)
        valid_combinations = [
            ('US', 'USD'),
            ('UK', 'GBP'),
            ('EU', 'EUR'),
            ('CA', 'CAD'),
            ('JP', 'JPY')
        ]

        countries = []
        currencies = []
        for i in range(n_rows):
            if np.random.random() < 0.08:  # 8% violations
                # Invalid combination
                countries.append(np.random.choice(['US', 'UK', 'EU', 'CA', 'JP']))
                currencies.append(np.random.choice(['XXX', 'YYY', 'ZZZ']))  # Invalid currencies
            else:
                country, currency = valid_combinations[np.random.randint(len(valid_combinations))]
                countries.append(country)
                currencies.append(currency)

        return pd.DataFrame({
            'record_id': range(n_rows),
            'start_date': start_dates,
            'end_date': end_dates,
            'category_A': cat_A,
            'category_B': cat_B,
            'category_C': cat_C,
            'price': prices,
            'country': countries,
            'currency': currencies,
            'amount': np.random.uniform(100, 10000, n_rows)
        })

    @pytest.fixture
    def constraint_spec_a(self):
        """Constraint specification for dataset A."""
        constraints = [
            # Date inequality
            Constraint(
                name="INEQUALITY",
                params={
                    "low_column": "start_date",
                    "high_column": "end_date",
                    "strict": False
                },
                severity="HARD"
            ),
            # One-hot encoding
            Constraint(
                name="ONE_HOT_ENCODING",
                params={
                    "columns": ["category_A", "category_B", "category_C"]
                },
                severity="HARD"
            ),
            # Fixed increments for prices
            Constraint(
                name="FIXED_INCREMENTS",
                params={
                    "column": "price",
                    "increment": 0.25
                },
                severity="HARD"
            ),
            # Fixed combinations for country-currency
            Constraint(
                name="FIXED_COMBINATIONS",
                params={
                    "columns": ["country", "currency"],
                    "observed_support": [
                        ["US", "USD"],
                        ["UK", "GBP"],
                        ["EU", "EUR"],
                        ["CA", "CAD"],
                        ["JP", "JPY"]
                    ]
                },
                severity="HARD"
            )
        ]

        return ConstraintSpec(constraints=constraints)

    @pytest.fixture
    def enhanced_metadata_a(self):
        """Enhanced metadata for dataset A."""
        columns = [
            ColumnMetadata(name="record_id", sdv_type="id"),
            ColumnMetadata(name="start_date", sdv_type="datetime", datetime_format="%Y-%m-%d"),
            ColumnMetadata(name="end_date", sdv_type="datetime", datetime_format="%Y-%m-%d"),
            ColumnMetadata(name="category_A", sdv_type="boolean"),
            ColumnMetadata(name="category_B", sdv_type="boolean"),
            ColumnMetadata(name="category_C", sdv_type="boolean"),
            ColumnMetadata(name="price", sdv_type="numerical"),
            ColumnMetadata(name="country", sdv_type="categorical"),
            ColumnMetadata(name="currency", sdv_type="categorical"),
            ColumnMetadata(name="amount", sdv_type="numerical")
        ]

        return EnhancedMetadata(columns=columns)

    def test_dataset_a_full_pipeline(self, dataset_a, constraint_spec_a, enhanced_metadata_a):
        """Test full pipeline with dataset A constraints."""
        # Compile constraints
        compiler = ConstraintCompiler()
        sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec_a)

        # Train synthesizer
        synthesizer = SDVSynthesizer(seed=42)
        synthesizer.train(dataset_a, enhanced_metadata_a, sdv_constraints, programmable_constraints)

        # Generate synthetic data
        synthetic_df = synthesizer.sample(len(dataset_a))

        # Apply post-processing
        post_processor = PostProcessor(seed=42)
        processed_df, processing_report = post_processor.process(synthetic_df, post_processing_actions)

        # Evaluate constraints
        evaluator = ConstraintSatisfactionEvaluator()
        evaluation_report = evaluator.evaluate_all_constraints(
            processed_df, post_processing_actions, csr_threshold=0.995
        )

        # Verify CSR meets threshold
        for constraint_key, result in evaluation_report["constraint_results"].items():
            csr = result["csr"]
            severity = result["severity"]
            if severity == "HARD":
                assert csr >= 0.995, f"HARD constraint {constraint_key} CSR {csr} below threshold"

        # Verify specific constraints
        self._verify_date_inequality(processed_df)
        self._verify_one_hot_encoding(processed_df)
        self._verify_fixed_increments(processed_df)
        self._verify_fixed_combinations(processed_df)

        # Verify data quality
        assert len(processed_df) == len(dataset_a), "Row count should be preserved"
        assert set(processed_df.columns) == set(dataset_a.columns), "Columns should be preserved"

    def _verify_date_inequality(self, df):
        """Verify date inequality constraint."""
        date_violations = df[df['end_date'] <= df['start_date']]
        assert len(date_violations) == 0, f"Found {len(date_violations)} date inequality violations"

    def _verify_one_hot_encoding(self, df):
        """Verify one-hot encoding constraint."""
        one_hot_cols = ['category_A', 'category_B', 'category_C']
        sums = df[one_hot_cols].sum(axis=1)

        # Should have exactly one category selected
        violations = sums[sums != 1]
        assert len(violations) == 0, f"Found {len(violations)} one-hot violations"

    def _verify_fixed_increments(self, df):
        """Verify fixed increments constraint."""
        # Prices should be multiples of 0.25
        remainders = df['price'] % 0.25
        violations = remainders[remainders > 1e-10]
        assert len(violations) == 0, f"Found {len(violations)} price increment violations"

    def _verify_fixed_combinations(self, df):
        """Verify fixed combinations constraint."""
        valid_combinations = {('US', 'USD'), ('UK', 'GBP'), ('EU', 'EUR'), ('CA', 'CAD'), ('JP', 'JPY')}

        for _, row in df.iterrows():
            combination = (row['country'], row['currency'])
            assert combination in valid_combinations, f"Invalid combination: {combination}"

    def test_dataset_a_drift_evaluation(self, dataset_a, constraint_spec_a, enhanced_metadata_a):
        """Test drift evaluation for dataset A."""
        # Generate synthetic data
        compiler = ConstraintCompiler()
        sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec_a)

        synthesizer = SDVSynthesizer(seed=42)
        synthesizer.train(dataset_a, enhanced_metadata_a, sdv_constraints, programmable_constraints)
        synthetic_df = synthesizer.sample(len(dataset_a))

        post_processor = PostProcessor(seed=42)
        processed_df, _ = post_processor.process(synthetic_df, post_processing_actions)

        # Evaluate drift
        drift_evaluator = DriftEvaluator(js_threshold=0.05)
        drift_report = drift_evaluator.evaluate_drift(dataset_a, processed_df)

        # Check drift is within acceptable limits
        assert not drift_report['drift_detected'], "Significant drift detected"

        # Check individual column drift
        for col, metrics in drift_report['column_drift'].items():
            if col in ['start_date', 'end_date']:
                continue  # Skip date columns for this test

            drift_score = metrics.get('js_divergence', metrics.get('ks_statistic', 0))
            assert drift_score < 0.15, f"High drift in column {col}: {drift_score}"


class TestDatasetB:
    """Dataset B: group cardinality + exists-in-set + sum-equals."""

    @pytest.fixture
    def dataset_b(self):
        """Create test dataset B with group-based constraints."""
        np.random.seed(123)

        # Create groups with specific cardinalities
        groups = []
        group_names = ['TEAM_A', 'TEAM_B', 'TEAM_C', 'TEAM_D']
        target_cardinality = 5

        for group_name in group_names:
            # Some groups will have wrong cardinality initially
            if np.random.random() < 0.3:
                cardinality = np.random.randint(3, 8)  # Wrong cardinality
            else:
                cardinality = target_cardinality

            groups.extend([group_name] * cardinality)

        n_rows = len(groups)

        # Valid status values for each group
        valid_statuses = {
            'TEAM_A': ['active', 'pending'],
            'TEAM_B': ['active', 'pending', 'suspended'],
            'TEAM_C': ['active', 'archived'],
            'TEAM_D': ['active', 'pending', 'archived']
        }

        # Generate statuses with some violations
        statuses = []
        for group in groups:
            if np.random.random() < 0.1:  # 10% violations
                # Invalid status for this group
                all_statuses = ['active', 'pending', 'suspended', 'archived', 'invalid']
                invalid_options = [s for s in all_statuses if s not in valid_statuses[group]]
                statuses.append(np.random.choice(invalid_options))
            else:
                statuses.append(np.random.choice(valid_statuses[group]))

        # Generate individual and group sum data
        individual_scores = np.random.uniform(10, 90, n_rows)

        # Group totals (should equal sum of individual scores, but introduce violations)
        group_totals = []
        for group in group_names:
            group_mask = np.array(groups) == group
            actual_sum = individual_scores[group_mask].sum()

            if np.random.random() < 0.2:  # 20% violations
                # Wrong group total
                wrong_total = actual_sum + np.random.uniform(-50, 50)
                group_totals.extend([wrong_total] * group_mask.sum())
            else:
                group_totals.extend([actual_sum] * group_mask.sum())

        return pd.DataFrame({
            'member_id': [f"M{i:04d}" for i in range(n_rows)],
            'team': groups,
            'status': statuses,
            'individual_score': individual_scores,
            'team_total': group_totals,
            'bonus': np.random.uniform(0, 1000, n_rows)
        })

    @pytest.fixture
    def constraint_spec_b(self):
        """Constraint specification for dataset B."""
        constraints = [
            # Group cardinality
            Constraint(
                name="GROUP_CARDINALITY",
                params={
                    "groupby_columns": ["team"],
                    "count": 5
                },
                severity="HARD"
            ),
            # Group exists in set
            Constraint(
                name="GROUP_EXISTS_IN_SET",
                params={
                    "groupby_columns": ["team"],
                    "column": "status",
                    "values": {
                        "TEAM_A": ["active", "pending"],
                        "TEAM_B": ["active", "pending", "suspended"],
                        "TEAM_C": ["active", "archived"],
                        "TEAM_D": ["active", "pending", "archived"]
                    }
                },
                severity="HARD"
            ),
            # Group sum equals
            Constraint(
                name="GROUP_SUM_EQUALS",
                params={
                    "groupby_columns": ["team"],
                    "sum_column": "individual_score",
                    "target_column": "team_total",
                    "tolerance": 1.0
                },
                severity="HARD"
            )
        ]

        return ConstraintSpec(constraints=constraints)

    @pytest.fixture
    def enhanced_metadata_b(self):
        """Enhanced metadata for dataset B."""
        columns = [
            ColumnMetadata(name="member_id", sdv_type="id"),
            ColumnMetadata(name="team", sdv_type="categorical"),
            ColumnMetadata(name="status", sdv_type="categorical"),
            ColumnMetadata(name="individual_score", sdv_type="numerical"),
            ColumnMetadata(name="team_total", sdv_type="numerical"),
            ColumnMetadata(name="bonus", sdv_type="numerical")
        ]

        return EnhancedMetadata(columns=columns)

    def test_dataset_b_full_pipeline(self, dataset_b, constraint_spec_b, enhanced_metadata_b):
        """Test full pipeline with dataset B constraints."""
        # Compile constraints
        compiler = ConstraintCompiler()
        sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec_b)

        # Train synthesizer
        synthesizer = SDVSynthesizer(seed=123)
        synthesizer.train(dataset_b, enhanced_metadata_b, sdv_constraints, programmable_constraints)

        # Generate synthetic data
        synthetic_df = synthesizer.sample(len(dataset_b))

        # Apply post-processing
        post_processor = PostProcessor(seed=123)
        processed_df, processing_report = post_processor.process(synthetic_df, post_processing_actions)

        # Evaluate constraints
        evaluator = ConstraintSatisfactionEvaluator()
        evaluation_report = evaluator.evaluate_all_constraints(
            processed_df, post_processing_actions, csr_threshold=0.995
        )

        # Verify CSR meets threshold
        for constraint_key, result in evaluation_report["constraint_results"].items():
            csr = result["csr"]
            severity = result["severity"]
            if severity == "HARD":
                assert csr >= 0.995, f"HARD constraint {constraint_key} CSR {csr} below threshold"

        # Verify specific constraints
        self._verify_group_cardinality(processed_df)
        self._verify_group_exists_in_set(processed_df)
        self._verify_group_sum_equals(processed_df)

    def _verify_group_cardinality(self, df):
        """Verify group cardinality constraint."""
        group_sizes = df.groupby('team').size()

        for team, size in group_sizes.items():
            assert size == 5, f"Team {team} has {size} members, expected 5"

    def _verify_group_exists_in_set(self, df):
        """Verify group exists in set constraint."""
        valid_statuses = {
            'TEAM_A': {'active', 'pending'},
            'TEAM_B': {'active', 'pending', 'suspended'},
            'TEAM_C': {'active', 'archived'},
            'TEAM_D': {'active', 'pending', 'archived'}
        }

        for team, team_data in df.groupby('team'):
            team_statuses = set(team_data['status'].unique())
            allowed_statuses = valid_statuses.get(team, set())

            invalid_statuses = team_statuses - allowed_statuses
            assert len(invalid_statuses) == 0, f"Team {team} has invalid statuses: {invalid_statuses}"

    def _verify_group_sum_equals(self, df):
        """Verify group sum equals constraint."""
        for team, team_data in df.groupby('team'):
            individual_sum = team_data['individual_score'].sum()
            team_total = team_data['team_total'].iloc[0]  # Should be same for all rows

            assert abs(team_total - individual_sum) <= 1.0, \
                f"Team {team}: total {team_total} != sum {individual_sum}"

    def test_dataset_b_privacy_validation(self, dataset_b, constraint_spec_b, enhanced_metadata_b):
        """Test privacy validation for dataset B."""
        # Generate synthetic data
        compiler = ConstraintCompiler()
        sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec_b)

        synthesizer = SDVSynthesizer(seed=123)
        synthesizer.train(dataset_b, enhanced_metadata_b, sdv_constraints, programmable_constraints)
        synthetic_df = synthesizer.sample(len(dataset_b))

        post_processor = PostProcessor(seed=123)
        processed_df, _ = post_processor.process(synthetic_df, post_processing_actions)

        # Validate privacy
        privacy_engine = PrivacyEngine(min_nn_distance=0.1)
        privacy_report = privacy_engine.validate_privacy(dataset_b, processed_df, {})

        # Check privacy requirements
        assert privacy_report['privacy_passed'], "Privacy validation should pass"
        assert privacy_report['exact_duplicates_count'] == 0, "No exact duplicates allowed"

        # Check k-NN distance
        min_distance = privacy_report.get('min_nn_distance', float('inf'))
        assert min_distance >= 0.1, f"Minimum k-NN distance {min_distance} below threshold"


class TestReproducibility:
    """Test reproducibility with seed verification."""

    def test_seed_reproducibility(self, dataset_a, constraint_spec_a, enhanced_metadata_a):
        """Test that same seed produces identical results."""
        seed = 12345

        def run_pipeline():
            compiler = ConstraintCompiler()
            sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec_a)

            synthesizer = SDVSynthesizer(seed=seed)
            synthesizer.train(dataset_a, enhanced_metadata_a, sdv_constraints, programmable_constraints)
            synthetic_df = synthesizer.sample(100)

            post_processor = PostProcessor(seed=seed)
            processed_df, _ = post_processor.process(synthetic_df, post_processing_actions)

            return processed_df

        # Run pipeline twice with same seed
        result1 = run_pipeline()
        result2 = run_pipeline()

        # Results should be identical (except for potential floating point precision)
        pd.testing.assert_frame_equal(result1, result2, check_exact=False, rtol=1e-10)

    def test_different_seeds_produce_different_results(self, dataset_a, constraint_spec_a, enhanced_metadata_a):
        """Test that different seeds produce different results."""
        def run_pipeline(seed):
            compiler = ConstraintCompiler()
            sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec_a)

            synthesizer = SDVSynthesizer(seed=seed)
            synthesizer.train(dataset_a, enhanced_metadata_a, sdv_constraints, programmable_constraints)
            synthetic_df = synthesizer.sample(100)

            post_processor = PostProcessor(seed=seed)
            processed_df, _ = post_processor.process(synthetic_df, post_processing_actions)

            return processed_df

        # Run with different seeds
        result1 = run_pipeline(seed=111)
        result2 = run_pipeline(seed=222)

        # Results should be different
        with pytest.raises(AssertionError):
            pd.testing.assert_frame_equal(result1, result2, check_exact=False)

    def test_artifact_reproducibility(self, dataset_a, constraint_spec_a, enhanced_metadata_a):
        """Test that artifacts are reproducible except for timestamps."""
        from sdv_pipeline.core.reporter import SyntheticDataReporter

        seed = 54321

        def generate_report():
            compiler = ConstraintCompiler()
            sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec_a)

            synthesizer = SDVSynthesizer(seed=seed)
            synthesizer.train(dataset_a, enhanced_metadata_a, sdv_constraints, programmable_constraints)
            synthetic_df = synthesizer.sample(50)

            post_processor = PostProcessor(seed=seed)
            processed_df, processing_report = post_processor.process(synthetic_df, post_processing_actions)

            evaluator = ConstraintSatisfactionEvaluator()
            evaluation_report = evaluator.evaluate_all_constraints(
                processed_df, post_processing_actions, csr_threshold=0.995
            )

            # Generate report
            reporter = SyntheticDataReporter(version="1.0.0")
            input_summary = {"rows": len(dataset_a), "columns": len(dataset_a.columns)}

            return reporter.generate_run_report(
                seed=seed,
                input_summary=input_summary,
                profile=None,  # Skip profile for this test
                enhanced_metadata=enhanced_metadata_a,
                constraint_spec=constraint_spec_a,
                processing_report=processing_report,
                evaluation_report=evaluation_report,
                privacy_report={"privacy_passed": True},
                drift_report={"drift_detected": False},
                quality_gates_report={"overall_passed": True},
                synthetic_df=processed_df,
                artifacts_paths={},
                execution_time=1.0,
                lane="test"
            )

        # Generate reports twice
        report1 = generate_report()
        report2 = generate_report()

        # Key metrics should be identical
        assert report1["seed"] == report2["seed"]
        assert report1["synthetic_summary"]["rows"] == report2["synthetic_summary"]["rows"]

        # CSR scores should be identical
        csr1 = report1["evaluation_report"]["constraint_results"]
        csr2 = report2["evaluation_report"]["constraint_results"]

        for key in csr1.keys():
            assert abs(csr1[key]["csr"] - csr2[key]["csr"]) < 1e-10, \
                f"CSR mismatch for {key}: {csr1[key]['csr']} vs {csr2[key]['csr']}"