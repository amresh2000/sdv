"""Tests for golden banking datasets."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime
import tempfile
import os

from tests.fixtures.banking_golden_datasets import BankingGoldenDatasets


class TestBankingGoldenDatasets:
    """Test the golden banking datasets for quality and constraints."""

    @classmethod
    def setup_class(cls):
        """Set up test class."""
        cls.generator = BankingGoldenDatasets(seed=42)

    def test_customer_transactions_dataset_quality(self):
        """Test customer transactions dataset quality."""
        df = self.generator.create_customer_transactions(num_customers=50, num_transactions=500)

        # Basic structure tests
        assert len(df) == 500, "Should have 500 transactions"
        assert len(df['customer_id'].unique()) <= 50, "Should have at most 50 unique customers"

        # Required columns
        required_columns = [
            'transaction_id', 'customer_id', 'customer_type', 'risk_category',
            'transaction_type', 'transaction_amount', 'channel', 'status',
            'transaction_date', 'processing_date', 'credit_limit'
        ]
        for col in required_columns:
            assert col in df.columns, f"Missing required column: {col}"

        # Data quality checks
        assert df['transaction_amount'].min() > 0, "All transaction amounts should be positive"
        assert df['transaction_id'].is_unique, "Transaction IDs should be unique"
        assert not df['customer_id'].isna().any(), "Customer IDs should not be null"

        # Business logic constraints
        assert (df['transaction_date'] <= df['processing_date']).all(), "Transaction date should be <= processing date"
        assert df['customer_type'].isin(['PERSONAL', 'BUSINESS', 'CORPORATE']).all(), "Invalid customer types"
        assert df['risk_category'].isin(['LOW', 'MEDIUM', 'HIGH']).all(), "Invalid risk categories"

        # ATM constraints
        atm_transactions = df[df['transaction_type'] == 'ATM_WITHDRAWAL']
        if len(atm_transactions) > 0:
            assert (atm_transactions['channel'] == 'ATM').all(), "ATM withdrawals should have ATM channel"
            assert (atm_transactions['transaction_amount'] <= 1000).all(), "ATM withdrawals should be <= 1000"

        print(f"✓ Customer transactions dataset quality test passed ({len(df)} rows)")

    def test_loan_portfolio_dataset_quality(self):
        """Test loan portfolio dataset quality."""
        df = self.generator.create_loan_portfolio(num_loans=200)

        # Basic structure
        assert len(df) == 200, "Should have 200 loans"

        # Required columns
        required_columns = [
            'loan_id', 'customer_id', 'loan_type', 'loan_amount', 'interest_rate',
            'term_months', 'monthly_payment', 'origination_date', 'maturity_date',
            'current_balance', 'status'
        ]
        for col in required_columns:
            assert col in df.columns, f"Missing required column: {col}"

        # Data quality
        assert df['loan_id'].is_unique, "Loan IDs should be unique"
        assert df['loan_amount'].min() > 0, "Loan amounts should be positive"
        assert df['interest_rate'].min() >= 0, "Interest rates should be non-negative"
        assert df['interest_rate'].max() <= 30, "Interest rates should be reasonable (<= 30%)"
        assert df['term_months'].min() > 0, "Loan terms should be positive"

        # Business constraints
        assert (df['current_balance'] >= 0).all(), "Current balance should be non-negative"
        assert (df['current_balance'] <= df['loan_amount']).all(), "Current balance <= original amount"
        assert (df['maturity_date'] > df['origination_date']).all(), "Maturity after origination"

        # Type-specific constraints
        mortgage_loans = df[df['loan_type'] == 'MORTGAGE']
        if len(mortgage_loans) > 0:
            assert (mortgage_loans['loan_amount'] >= 200000).all(), "Mortgage amounts should be substantial"
            assert (mortgage_loans['term_months'].isin([240, 300, 360])).all(), "Standard mortgage terms"

        print(f"✓ Loan portfolio dataset quality test passed ({len(df)} rows)")

    def test_account_hierarchy_dataset_quality(self):
        """Test account hierarchy dataset quality."""
        df = self.generator.create_account_hierarchy(num_accounts=100)

        # Basic structure
        assert len(df) <= 100, "Should have at most 100 accounts"

        # Required columns
        required_columns = [
            'account_id', 'parent_account_id', 'account_type', 'level',
            'balance', 'is_active', 'creation_date'
        ]
        for col in required_columns:
            assert col in df.columns, f"Missing required column: {col}"

        # Data quality
        assert df['account_id'].is_unique, "Account IDs should be unique"
        assert df['balance'].min() >= 0, "Balances should be non-negative"
        assert df['level'].min() == 0, "Should have root level (0)"
        assert df['level'].max() <= 3, "Maximum depth should be 3"

        # Hierarchy constraints
        root_accounts = df[df['parent_account_id'].isna()]
        assert len(root_accounts) > 0, "Should have root accounts"
        assert (root_accounts['level'] == 0).all(), "Root accounts should be level 0"

        # Parent-child relationships
        for _, row in df.iterrows():
            if row['parent_account_id'] is not None:
                parent_exists = row['parent_account_id'] in df['account_id'].values
                assert parent_exists, f"Parent {row['parent_account_id']} not found for {row['account_id']}"

                parent_row = df[df['account_id'] == row['parent_account_id']].iloc[0]
                assert row['level'] == parent_row['level'] + 1, "Child level should be parent level + 1"
                assert row['creation_date'] >= parent_row['creation_date'], "Child created after parent"

        print(f"✓ Account hierarchy dataset quality test passed ({len(df)} rows)")

    def test_risk_monitoring_dataset_quality(self):
        """Test risk monitoring dataset quality."""
        df = self.generator.create_risk_monitoring(num_records=150)

        # Basic structure
        assert len(df) == 150, "Should have 150 risk records"

        # Required columns
        required_columns = [
            'risk_id', 'portfolio', 'risk_type', 'risk_limit', 'current_exposure',
            'utilization_pct', 'risk_rating', 'monitoring_frequency'
        ]
        for col in required_columns:
            assert col in df.columns, f"Missing required column: {col}"

        # Data quality
        assert df['risk_id'].is_unique, "Risk IDs should be unique"
        assert df['risk_limit'].min() > 0, "Risk limits should be positive"
        assert df['current_exposure'].min() >= 0, "Current exposure should be non-negative"
        assert (df['current_exposure'] <= df['risk_limit']).all(), "Exposure should not exceed limit"

        # Utilization calculation
        calculated_utilization = (df['current_exposure'] / df['risk_limit'] * 100).round(2)
        utilization_diff = (df['utilization_pct'] - calculated_utilization).abs()
        assert (utilization_diff < 0.1).all(), "Utilization percentage should be correctly calculated"

        # Risk rating constraints
        assert df['risk_rating'].isin(['A', 'B', 'C', 'D']).all(), "Invalid risk ratings"
        assert df['portfolio'].isin(['RETAIL', 'CORPORATE', 'SME', 'INVESTMENT']).all(), "Invalid portfolios"

        # VaR progression
        assert (df['var_10_day'] >= df['var_1_day']).all(), "10-day VaR should be >= 1-day VaR"

        print(f"✓ Risk monitoring dataset quality test passed ({len(df)} rows)")

    def test_dataset_reproducibility(self):
        """Test that datasets are reproducible with same seed."""
        # Generate same dataset twice
        df1 = self.generator.create_customer_transactions(num_customers=20, num_transactions=100)
        df2 = self.generator.create_customer_transactions(num_customers=20, num_transactions=100)

        # Should be identical
        assert df1.equals(df2), "Datasets with same seed should be identical"

        # Different seed should produce different data
        generator2 = BankingGoldenDatasets(seed=123)
        df3 = generator2.create_customer_transactions(num_customers=20, num_transactions=100)

        # Should be different (very high probability)
        assert not df1.equals(df3), "Datasets with different seeds should be different"

        print("✓ Dataset reproducibility test passed")

    def test_constraint_test_cases(self):
        """Test that constraint test cases are valid."""
        test_cases = self.generator.get_constraint_test_cases()

        # Should have test cases for all datasets
        expected_datasets = ['customer_transactions', 'loan_portfolio', 'account_hierarchy', 'risk_monitoring']
        for dataset in expected_datasets:
            assert dataset in test_cases, f"Missing test cases for {dataset}"

        # Each test case should have required fields
        for dataset_name, cases in test_cases.items():
            assert len(cases) > 0, f"No test cases for {dataset_name}"

            for case in cases:
                assert 'constraint_name' in case, "Missing constraint_name"
                assert 'params' in case, "Missing params"
                assert 'description' in case, "Missing description"

        print("✓ Constraint test cases validation passed")

    def test_save_and_load_datasets(self):
        """Test saving and loading datasets."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Save datasets
            self.generator.save_datasets(temp_dir)

            # Check files were created
            expected_files = [
                'customer_transactions.csv',
                'customer_transactions_metadata.json',
                'loan_portfolio.csv',
                'loan_portfolio_metadata.json',
                'account_hierarchy.csv',
                'account_hierarchy_metadata.json',
                'risk_monitoring.csv',
                'risk_monitoring_metadata.json',
                'constraint_test_cases.json'
            ]

            for filename in expected_files:
                filepath = os.path.join(temp_dir, filename)
                assert os.path.exists(filepath), f"Missing file: {filename}"

            # Load and verify a dataset
            loaded_df = pd.read_csv(os.path.join(temp_dir, 'customer_transactions.csv'))
            original_df = self.generator.create_customer_transactions(num_customers=100, num_transactions=1000)

            assert len(loaded_df) == len(original_df), "Loaded dataset size mismatch"
            assert list(loaded_df.columns) == list(original_df.columns), "Loaded dataset columns mismatch"

        print("✓ Save and load datasets test passed")

    def test_statistical_properties(self):
        """Test statistical properties of generated datasets."""
        df = self.generator.create_customer_transactions(num_customers=200, num_transactions=2000)

        # Customer type distribution should be approximately correct
        customer_type_dist = df['customer_type'].value_counts(normalize=True)
        assert customer_type_dist['PERSONAL'] > 0.6, "PERSONAL should be majority"
        assert customer_type_dist['BUSINESS'] > 0.15, "BUSINESS should be significant minority"
        assert customer_type_dist['CORPORATE'] > 0.05, "CORPORATE should be present"

        # Risk category distribution
        risk_dist = df['risk_category'].value_counts(normalize=True)
        assert risk_dist['LOW'] > 0.5, "LOW risk should be majority"

        # Transaction amounts should follow reasonable distribution
        amounts = df['transaction_amount']
        assert amounts.std() > 0, "Transaction amounts should have variation"
        assert amounts.median() < amounts.mean(), "Should be right-skewed distribution"

        print("✓ Statistical properties test passed")

    def test_edge_cases(self):
        """Test edge cases and boundary conditions."""
        # Very small datasets
        small_df = self.generator.create_customer_transactions(num_customers=1, num_transactions=1)
        assert len(small_df) == 1
        assert len(small_df['customer_id'].unique()) == 1

        # Zero transactions (should handle gracefully)
        empty_df = self.generator.create_customer_transactions(num_customers=0, num_transactions=0)
        assert len(empty_df) == 0

        # Large number of customers vs transactions
        df = self.generator.create_customer_transactions(num_customers=100, num_transactions=50)
        assert len(df) == 50
        # Should still have reasonable customer distribution

        print("✓ Edge cases test passed")


class TestDatasetConstraintValidation:
    """Test that generated datasets actually satisfy expected constraints."""

    def setup_method(self):
        """Set up test method."""
        self.generator = BankingGoldenDatasets(seed=42)

    def test_customer_transactions_constraints_satisfied(self):
        """Test that customer transactions satisfy their constraints."""
        df = self.generator.create_customer_transactions(num_customers=50, num_transactions=500)

        # Test INEQUALITY constraint (transaction_date <= processing_date)
        violations = (df['transaction_date'] > df['processing_date']).sum()
        assert violations == 0, f"Found {violations} date order violations"

        # Test SIGN_CONSTRAINT (positive amounts)
        violations = (df['transaction_amount'] <= 0).sum()
        assert violations == 0, f"Found {violations} negative amount violations"

        # Test CO_OCCURRENCE (ATM_WITHDRAWAL -> ATM channel)
        atm_withdrawals = df[df['transaction_type'] == 'ATM_WITHDRAWAL']
        if len(atm_withdrawals) > 0:
            violations = (atm_withdrawals['channel'] != 'ATM').sum()
            assert violations == 0, f"Found {violations} ATM channel violations"

        print("✓ Customer transactions constraints satisfied")

    def test_loan_portfolio_constraints_satisfied(self):
        """Test that loan portfolio satisfies constraints."""
        df = self.generator.create_loan_portfolio(num_loans=200)

        # Test INEQUALITY (current_balance <= loan_amount)
        violations = (df['current_balance'] > df['loan_amount']).sum()
        assert violations == 0, f"Found {violations} balance violations"

        # Test RANGE_CONST (interest_rate between 0 and 30)
        violations = ((df['interest_rate'] < 0) | (df['interest_rate'] > 30)).sum()
        assert violations == 0, f"Found {violations} interest rate violations"

        # Test date sequence (origination_date < maturity_date)
        violations = (df['origination_date'] >= df['maturity_date']).sum()
        assert violations == 0, f"Found {violations} date sequence violations"

        print("✓ Loan portfolio constraints satisfied")

    def test_account_hierarchy_constraints_satisfied(self):
        """Test that account hierarchy satisfies constraints."""
        df = self.generator.create_account_hierarchy(num_accounts=100)

        # Test hierarchy depth
        max_depth = df['level'].max()
        assert max_depth <= 3, f"Hierarchy too deep: {max_depth}"

        # Test parent-child relationships
        for _, row in df.iterrows():
            if row['parent_account_id'] is not None:
                parent_exists = row['parent_account_id'] in df['account_id'].values
                assert parent_exists, f"Parent {row['parent_account_id']} not found"

        # Test no cycles
        def has_cycle(account_id, visited):
            if account_id in visited:
                return True
            if account_id is None:
                return False

            visited.add(account_id)
            parent = df[df['account_id'] == account_id]['parent_account_id'].iloc[0]
            return has_cycle(parent, visited)

        for account_id in df['account_id']:
            assert not has_cycle(account_id, set()), f"Cycle detected involving {account_id}"

        print("✓ Account hierarchy constraints satisfied")

    def test_risk_monitoring_constraints_satisfied(self):
        """Test that risk monitoring satisfies constraints."""
        df = self.generator.create_risk_monitoring(num_records=150)

        # Test exposure within limits
        violations = (df['current_exposure'] > df['risk_limit']).sum()
        assert violations == 0, f"Found {violations} exposure limit violations"

        # Test VaR progression
        violations = (df['var_1_day'] > df['var_10_day']).sum()
        assert violations == 0, f"Found {violations} VaR progression violations"

        # Test utilization calculation
        calculated = (df['current_exposure'] / df['risk_limit'] * 100).round(2)
        diff = (df['utilization_pct'] - calculated).abs()
        violations = (diff > 0.1).sum()
        assert violations == 0, f"Found {violations} utilization calculation violations"

        print("✓ Risk monitoring constraints satisfied")


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])