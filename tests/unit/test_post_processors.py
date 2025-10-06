"""Unit tests for post-processor functions."""

import pytest
import pandas as pd
import numpy as np
from typing import Dict, Any, List

from sdv_pipeline.core.post_processor import (
    enforce_one_hot,
    enforce_fixed_increments,
    enforce_fixed_combinations,
    enforce_inequality_strict,
    enforce_group_cardinality,
    enforce_group_exists_in_set,
    enforce_group_sum_equals,
    apply_scope_filter
)


class TestPostProcessorBasics:
    """Test basic post-processor functionality."""

    def test_apply_scope_filter_basic(self):
        """Test scope filtering functionality."""
        data = pd.DataFrame({
            "type": ["A", "B", "A", "C"],
            "value": [10, 20, 30, 40],
            "status": ["active", "inactive", "active", "active"]
        })

        # Filter for type = A
        scope = [{"column": "type", "operator": "=", "value": "A"}]
        filtered_indices = apply_scope_filter(data, scope)

        expected_indices = [0, 2]  # Rows where type = A
        assert list(filtered_indices) == expected_indices

    def test_apply_scope_filter_multiple_conditions(self):
        """Test scope filtering with multiple conditions."""
        data = pd.DataFrame({
            "type": ["A", "B", "A", "A"],
            "value": [10, 20, 30, 40],
            "status": ["active", "inactive", "active", "inactive"]
        })

        # Filter for type = A AND status = active
        scope = [
            {"column": "type", "operator": "=", "value": "A"},
            {"column": "status", "operator": "=", "value": "active"}
        ]
        filtered_indices = apply_scope_filter(data, scope)

        expected_indices = [0, 2]  # Rows where type = A AND status = active
        assert list(filtered_indices) == expected_indices

    def test_apply_scope_filter_operators(self):
        """Test different operators in scope filtering."""
        data = pd.DataFrame({
            "score": [10, 20, 30, 40],
            "category": ["X", "Y", "X", "Z"]
        })

        # Test > operator
        scope = [{"column": "score", "operator": ">", "value": 25}]
        filtered_indices = apply_scope_filter(data, scope)
        assert list(filtered_indices) == [2, 3]

        # Test in operator
        scope = [{"column": "category", "operator": "in", "value": ["X", "Z"]}]
        filtered_indices = apply_scope_filter(data, scope)
        assert list(filtered_indices) == [0, 2, 3]

        # Test != operator
        scope = [{"column": "category", "operator": "!=", "value": "Y"}]
        filtered_indices = apply_scope_filter(data, scope)
        assert list(filtered_indices) == [0, 2, 3]


class TestEnforceOneHot:
    """Test one-hot encoding enforcement."""

    def test_enforce_one_hot_exactly_one(self):
        """Test enforcing exactly one true in one-hot columns."""
        data = pd.DataFrame({
            "id": [1, 2, 3, 4],
            "cat_A": [1, 0, 0, 1],
            "cat_B": [0, 1, 0, 1],  # Row 3 has violation (both true)
            "cat_C": [0, 0, 0, 0],  # Row 2 has violation (none true)
            "other": [10, 20, 30, 40]
        })

        columns = ["cat_A", "cat_B", "cat_C"]
        result_df, log = enforce_one_hot(data, {"columns": columns, "exactly_one": True}, [])

        # Check that exactly one is true in each row
        for idx, row in result_df.iterrows():
            one_hot_sum = row[columns].sum()
            assert one_hot_sum == 1, f"Row {idx} should have exactly one true value"

        # Check log information
        assert "rows_touched" in log
        assert "values_changed" in log
        assert log["rows_touched"] >= 2  # At least rows 2 and 3 should be fixed

    def test_enforce_one_hot_at_most_one(self):
        """Test enforcing at most one true in one-hot columns."""
        data = pd.DataFrame({
            "flag_X": [1, 0, 1],
            "flag_Y": [0, 1, 1],  # Row 2 has violation (both true)
            "flag_Z": [0, 0, 0]
        })

        columns = ["flag_X", "flag_Y", "flag_Z"]
        result_df, log = enforce_one_hot(data, {"columns": columns, "exactly_one": False}, [])

        # Check that at most one is true in each row
        for idx, row in result_df.iterrows():
            one_hot_sum = row[columns].sum()
            assert one_hot_sum <= 1, f"Row {idx} should have at most one true value"

        assert log["rows_touched"] >= 1

    def test_enforce_one_hot_with_scope(self):
        """Test one-hot enforcement with scope filtering."""
        data = pd.DataFrame({
            "type": ["A", "B", "A", "B"],
            "opt_1": [1, 1, 0, 0],
            "opt_2": [1, 0, 1, 1],  # Violations in type A rows
            "value": [10, 20, 30, 40]
        })

        columns = ["opt_1", "opt_2"]
        scope = [{"column": "type", "operator": "=", "value": "A"}]

        result_df, log = enforce_one_hot(data, {"columns": columns, "exactly_one": True}, scope)

        # Check that type A rows have exactly one true
        type_a_rows = result_df[result_df["type"] == "A"]
        for idx, row in type_a_rows.iterrows():
            one_hot_sum = row[columns].sum()
            assert one_hot_sum == 1

        # Type B rows should be unchanged
        type_b_rows = result_df[result_df["type"] == "B"]
        original_b_rows = data[data["type"] == "B"]
        pd.testing.assert_frame_equal(
            type_b_rows[columns].reset_index(drop=True),
            original_b_rows[columns].reset_index(drop=True)
        )


class TestEnforceFixedIncrements:
    """Test fixed increments enforcement."""

    def test_enforce_fixed_increments_basic(self):
        """Test basic fixed increments enforcement."""
        data = pd.DataFrame({
            "price": [10.13, 20.67, 30.25, 40.00],  # Should round to 0.25 increments
            "item": ["A", "B", "C", "D"]
        })

        result_df, log = enforce_fixed_increments(
            data,
            {"column": "price", "increment": 0.25},
            []
        )

        # Check that all values are multiples of 0.25
        for price in result_df["price"]:
            remainder = price % 0.25
            assert abs(remainder) < 1e-10 or abs(remainder - 0.25) < 1e-10, f"Price {price} not a multiple of 0.25"

        assert log["rows_touched"] >= 3  # At least 3 prices should be adjusted

    def test_enforce_fixed_increments_with_scope(self):
        """Test fixed increments with scope filtering."""
        data = pd.DataFrame({
            "category": ["premium", "basic", "premium", "basic"],
            "fee": [5.33, 10.67, 15.25, 20.99],  # Premium should be multiples of 0.50
            "account": ["A", "B", "C", "D"]
        })

        scope = [{"column": "category", "operator": "=", "value": "premium"}]
        result_df, log = enforce_fixed_increments(
            data,
            {"column": "fee", "increment": 0.50},
            scope
        )

        # Check premium fees are multiples of 0.50
        premium_rows = result_df[result_df["category"] == "premium"]
        for fee in premium_rows["fee"]:
            remainder = fee % 0.50
            assert abs(remainder) < 1e-10 or abs(remainder - 0.50) < 1e-10

        # Basic fees should be unchanged
        basic_rows = result_df[result_df["category"] == "basic"]
        original_basic = data[data["category"] == "basic"]
        pd.testing.assert_series_equal(
            basic_rows["fee"].reset_index(drop=True),
            original_basic["fee"].reset_index(drop=True)
        )


class TestEnforceFixedCombinations:
    """Test fixed combinations enforcement."""

    def test_enforce_fixed_combinations_basic(self):
        """Test basic fixed combinations enforcement."""
        # Valid combinations observed in training
        observed_support = [
            ("US", "USD"),
            ("UK", "GBP"),
            ("EU", "EUR")
        ]

        data = pd.DataFrame({
            "country": ["US", "UK", "EU", "US", "XX"],  # XX-YYY is invalid
            "currency": ["USD", "GBP", "EUR", "EUR", "YYY"],  # US-EUR and XX-YYY are invalid
            "amount": [100, 200, 300, 400, 500]
        })

        result_df, log = enforce_fixed_combinations(
            data,
            {
                "columns": ["country", "currency"],
                "observed_support": observed_support
            },
            []
        )

        # Check that all combinations are in observed support
        for _, row in result_df.iterrows():
            combination = (row["country"], row["currency"])
            assert combination in observed_support, f"Invalid combination: {combination}"

        assert log["rows_touched"] >= 2  # At least 2 invalid combinations should be fixed

    def test_enforce_fixed_combinations_with_scope(self):
        """Test fixed combinations with scope."""
        observed_support = [("A", 1), ("B", 2), ("C", 3)]

        data = pd.DataFrame({
            "type": ["active", "inactive", "active", "active"],
            "code": ["A", "B", "A", "X"],  # X-4 invalid
            "value": [1, 2, 3, 4],  # A-3 and X-4 invalid for active type
            "status": ["ok", "ok", "ok", "ok"]
        })

        scope = [{"column": "type", "operator": "=", "value": "active"}]
        result_df, log = enforce_fixed_combinations(
            data,
            {
                "columns": ["code", "value"],
                "observed_support": observed_support
            },
            scope
        )

        # Check active rows have valid combinations
        active_rows = result_df[result_df["type"] == "active"]
        for _, row in active_rows.iterrows():
            combination = (row["code"], row["value"])
            assert combination in observed_support

        # Inactive rows should be unchanged
        inactive_rows = result_df[result_df["type"] == "inactive"]
        original_inactive = data[data["type"] == "inactive"]
        pd.testing.assert_frame_equal(
            inactive_rows.reset_index(drop=True),
            original_inactive.reset_index(drop=True)
        )


class TestEnforceInequalityStrict:
    """Test strict inequality enforcement."""

    def test_enforce_inequality_strict_basic(self):
        """Test basic strict inequality enforcement."""
        data = pd.DataFrame({
            "start": [1.0, 2.0, 3.0, 4.0],
            "end": [1.5, 2.0, 2.5, 4.0]  # Row 1 and 3 have violations (equal or reversed)
        })

        result_df, log = enforce_inequality_strict(
            data,
            {
                "low_column": "start",
                "high_column": "end",
                "epsilon": 0.1
            },
            []
        )

        # Check that end > start for all rows
        for _, row in result_df.iterrows():
            assert row["end"] > row["start"], f"Inequality violation: {row['start']} >= {row['end']}"

        assert log["rows_touched"] >= 2

    def test_enforce_inequality_strict_dates(self):
        """Test strict inequality enforcement with dates."""
        data = pd.DataFrame({
            "start_date": pd.to_datetime(["2023-01-01", "2023-02-01", "2023-03-01"]),
            "end_date": pd.to_datetime(["2023-01-01", "2023-01-15", "2023-03-31"])  # First has violation
        })

        result_df, log = enforce_inequality_strict(
            data,
            {
                "low_column": "start_date",
                "high_column": "end_date",
                "epsilon_days": 1
            },
            []
        )

        # Check that end_date > start_date for all rows
        for _, row in result_df.iterrows():
            assert row["end_date"] > row["start_date"]

        assert log["rows_touched"] >= 1


class TestEnforceGroupCardinality:
    """Test group cardinality enforcement."""

    def test_enforce_group_cardinality_basic(self):
        """Test basic group cardinality enforcement."""
        data = pd.DataFrame({
            "group": ["A", "A", "A", "B", "B", "C"],
            "id": [1, 2, 3, 4, 5, 6],
            "value": [10, 20, 30, 40, 50, 60]
        })

        # Enforce exactly 2 members per group
        result_df, log = enforce_group_cardinality(
            data,
            {
                "groupby_columns": ["group"],
                "count": 2
            },
            []
        )

        # Check group sizes
        group_sizes = result_df.groupby("group").size()
        for group, size in group_sizes.items():
            assert size == 2, f"Group {group} has {size} members, expected 2"

        assert log["rows_touched"] > 0

    def test_enforce_group_cardinality_with_id_generation(self):
        """Test group cardinality with ID regeneration."""
        data = pd.DataFrame({
            "department": ["HR", "HR", "HR", "IT", "IT"],
            "employee_id": ["E001", "E002", "E003", "E004", "E005"],
            "salary": [50000, 55000, 60000, 70000, 75000]
        })

        result_df, log = enforce_group_cardinality(
            data,
            {
                "groupby_columns": ["department"],
                "count": 3,
                "id_template": "{group}-{rand:03d}"
            },
            []
        )

        # Check group sizes
        group_sizes = result_df.groupby("department").size()
        for group, size in group_sizes.items():
            assert size == 3, f"Department {group} has {size} employees, expected 3"

        # Check ID patterns if template was used
        if "id_template" in log.get("parameters", {}):
            for _, row in result_df.iterrows():
                emp_id = row["employee_id"]
                assert emp_id.startswith(row["department"]), f"ID {emp_id} doesn't start with department"


class TestEnforceGroupSumEquals:
    """Test group sum equals enforcement."""

    def test_enforce_group_sum_equals_basic(self):
        """Test basic group sum equals enforcement."""
        data = pd.DataFrame({
            "account": ["A", "A", "A", "B", "B"],
            "transaction": [100, -50, -40, 200, -180],  # A should sum to 10, B to 20
            "balance": [10, 10, 10, 25, 25]  # B has wrong balance
        })

        result_df, log = enforce_group_sum_equals(
            data,
            {
                "groupby_columns": ["account"],
                "sum_column": "transaction",
                "target_column": "balance",
                "tolerance": 1.0
            },
            []
        )

        # Check that balance equals sum of transactions for each account
        for account in result_df["account"].unique():
            account_data = result_df[result_df["account"] == account]
            transaction_sum = account_data["transaction"].sum()
            balance = account_data["balance"].iloc[0]  # Should be same for all rows in group

            assert abs(balance - transaction_sum) <= 1.0, f"Account {account}: balance {balance} != sum {transaction_sum}"

        assert log["rows_touched"] > 0

    def test_enforce_group_sum_equals_with_scope(self):
        """Test group sum equals with scope filtering."""
        data = pd.DataFrame({
            "type": ["savings", "checking", "savings", "checking"],
            "account": ["A", "A", "B", "B"],
            "deposit": [1000, 500, 2000, 800],
            "total": [1000, 1500, 2000, 2800]  # Checking accounts have wrong totals
        })

        scope = [{"column": "type", "operator": "=", "value": "checking"}]
        result_df, log = enforce_group_sum_equals(
            data,
            {
                "groupby_columns": ["account"],
                "sum_column": "deposit",
                "target_column": "total",
                "tolerance": 0.01
            },
            scope
        )

        # Check checking accounts have correct totals
        checking_data = result_df[result_df["type"] == "checking"]
        for account in checking_data["account"].unique():
            account_data = checking_data[checking_data["account"] == account]
            deposit_sum = account_data["deposit"].sum()
            total = account_data["total"].iloc[0]

            assert abs(total - deposit_sum) <= 0.01

        # Savings accounts should be unchanged
        savings_data = result_df[result_df["type"] == "savings"]
        original_savings = data[data["type"] == "savings"]
        pd.testing.assert_frame_equal(
            savings_data.reset_index(drop=True),
            original_savings.reset_index(drop=True)
        )


class TestPostProcessorLogging:
    """Test logging functionality of post-processors."""

    def test_log_structure(self):
        """Test that post-processor logs have required structure."""
        data = pd.DataFrame({
            "cat_A": [1, 0],
            "cat_B": [1, 1]  # Violation in row 0
        })

        result_df, log = enforce_one_hot(
            data,
            {"columns": ["cat_A", "cat_B"], "exactly_one": True},
            []
        )

        # Check required log fields
        required_fields = ["rows_touched", "values_changed"]
        for field in required_fields:
            assert field in log, f"Log missing required field: {field}"

        # Check log values
        assert isinstance(log["rows_touched"], int)
        assert isinstance(log["values_changed"], int)
        assert log["rows_touched"] >= 0
        assert log["values_changed"] >= 0

    def test_log_includes_nudge_magnitudes(self):
        """Test that logs include nudge magnitude information where applicable."""
        data = pd.DataFrame({
            "start": [1.0, 2.0],
            "end": [1.0, 2.5]  # First row needs nudging
        })

        result_df, log = enforce_inequality_strict(
            data,
            {"low_column": "start", "high_column": "end", "epsilon": 0.1},
            []
        )

        # Should include nudge information
        if log["rows_touched"] > 0:
            assert "nudge_magnitudes" in log or "average_nudge" in log