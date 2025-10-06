"""Unit tests for programmable constraints."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from sdv_pipeline.constraints.programmable import (
    InequalityConstraint,
    SumEqualsConstraint,
    RegexMatchConstraint,
    PrecisionStepConstraint,
    SignConstraint,
    RangeConstraint,
    CoOccurrenceConstraint,
    CategoryMapConstraint,
    LengthPatternConstraint,
    LuhnChecksumConstraint
)


class TestInequalityConstraint:
    """Test inequality constraint transform/reverse_transform/is_valid."""

    def test_basic_inequality_round_trip(self):
        """Test basic inequality constraint round trip."""
        constraint = InequalityConstraint(
            low_column="start_date",
            high_column="end_date",
            strict=False
        )

        # Create test data
        data = pd.DataFrame({
            "start_date": pd.to_datetime(["2023-01-01", "2023-02-01", "2023-03-01"]),
            "end_date": pd.to_datetime(["2023-01-15", "2023-02-28", "2023-03-31"]),
            "other_col": [1, 2, 3]
        })

        # Transform
        transformed = constraint.transform(data)

        # Should have transformed columns
        assert "start_date" in transformed.columns
        assert "end_date" not in transformed.columns  # Replaced with delta
        assert f"{constraint.low_column}_to_{constraint.high_column}_delta" in transformed.columns

        # Reverse transform
        reversed_data = constraint.reverse_transform(transformed)

        # Should have original structure
        assert "start_date" in reversed_data.columns
        assert "end_date" in reversed_data.columns
        assert "other_col" in reversed_data.columns

        # Validate result
        assert constraint.is_valid(reversed_data).all(), "All rows should satisfy inequality"

    def test_inequality_with_violations(self):
        """Test inequality constraint with violations."""
        constraint = InequalityConstraint(
            low_column="start_date",
            high_column="end_date",
            strict=True,
            epsilon_days=1
        )

        # Create data with violations
        data = pd.DataFrame({
            "start_date": pd.to_datetime(["2023-01-01", "2023-02-15", "2023-03-01"]),
            "end_date": pd.to_datetime(["2023-01-15", "2023-02-01", "2023-03-31"]),  # Violation in row 1
        })

        # Check validity before transform
        validity = constraint.is_valid(data)
        assert not validity[1], "Row 1 should violate constraint"
        assert validity[0] and validity[2], "Rows 0 and 2 should be valid"

        # Transform should handle violations
        transformed = constraint.transform(data)
        reversed_data = constraint.reverse_transform(transformed)

        # After round trip, should be valid (with epsilon correction)
        final_validity = constraint.is_valid(reversed_data)
        assert final_validity.all(), "All rows should be valid after correction"

    def test_numerical_inequality(self):
        """Test inequality with numerical columns."""
        constraint = InequalityConstraint(
            low_column="min_value",
            high_column="max_value",
            strict=False
        )

        data = pd.DataFrame({
            "min_value": [10.0, 20.0, 30.0],
            "max_value": [15.0, 25.0, 35.0],
            "id": [1, 2, 3]
        })

        # Round trip test
        transformed = constraint.transform(data)
        reversed_data = constraint.reverse_transform(transformed)

        # Check validity
        assert constraint.is_valid(reversed_data).all()

        # Check values are approximately preserved
        np.testing.assert_allclose(data["min_value"], reversed_data["min_value"], rtol=1e-10)


class TestSumEqualsConstraint:
    """Test sum equals constraint."""

    def test_sum_equals_round_trip(self):
        """Test sum equals constraint round trip."""
        constraint = SumEqualsConstraint(
            columns_to_add=["part1", "part2", "part3"],
            final_result_column="total",
            tolerance=0.01
        )

        # Create test data with exact sums
        data = pd.DataFrame({
            "part1": [10.0, 20.0, 30.0],
            "part2": [5.0, 15.0, 25.0],
            "part3": [2.0, 8.0, 12.0],
            "total": [17.0, 43.0, 67.0],  # Exact sums
            "other": [1, 2, 3]
        })

        # Transform
        transformed = constraint.transform(data)

        # Should preserve structure but normalize
        assert all(col in transformed.columns for col in data.columns)

        # Reverse transform
        reversed_data = constraint.reverse_transform(transformed)

        # Check validity
        assert constraint.is_valid(reversed_data).all()

    def test_sum_equals_with_violations(self):
        """Test sum equals with violations."""
        constraint = SumEqualsConstraint(
            columns_to_add=["a", "b"],
            final_result_column="sum",
            tolerance=0.1
        )

        # Data with sum violations
        data = pd.DataFrame({
            "a": [10.0, 20.0],
            "b": [5.0, 15.0],
            "sum": [14.0, 40.0]  # First is close (15 vs 14), second is far (35 vs 40)
        })

        validity = constraint.is_valid(data)
        assert validity[0], "First row should be valid within tolerance"
        assert not validity[1], "Second row should be invalid"

        # Transform and reverse should fix violations
        transformed = constraint.transform(data)
        reversed_data = constraint.reverse_transform(transformed)

        final_validity = constraint.is_valid(reversed_data)
        assert final_validity.all(), "All rows should be valid after correction"


class TestRegexMatchConstraint:
    """Test regex match constraint."""

    def test_regex_match_round_trip(self):
        """Test regex match constraint round trip."""
        constraint = RegexMatchConstraint(
            column="account_id",
            pattern=r"ACC\d{6}"
        )

        # Create test data with valid patterns
        data = pd.DataFrame({
            "account_id": ["ACC123456", "ACC789012", "ACC345678"],
            "balance": [1000.0, 2000.0, 3000.0]
        })

        # Check initial validity
        assert constraint.is_valid(data).all()

        # Transform
        transformed = constraint.transform(data)

        # Reverse transform
        reversed_data = constraint.reverse_transform(transformed)

        # Check validity
        assert constraint.is_valid(reversed_data).all()

        # Check pattern preservation
        for account_id in reversed_data["account_id"]:
            assert constraint.pattern.match(account_id), f"Generated {account_id} doesn't match pattern"

    def test_regex_match_with_violations(self):
        """Test regex match with violations."""
        constraint = RegexMatchConstraint(
            column="phone",
            pattern=r"\d{3}-\d{3}-\d{4}"
        )

        # Data with pattern violations
        data = pd.DataFrame({
            "phone": ["123-456-7890", "invalid", "987-654-3210"],
            "name": ["Alice", "Bob", "Charlie"]
        })

        validity = constraint.is_valid(data)
        assert validity[0] and validity[2], "Valid phone numbers should pass"
        assert not validity[1], "Invalid phone should fail"

        # Transform should handle violations
        transformed = constraint.transform(data)
        reversed_data = constraint.reverse_transform(transformed)

        # After round trip, all should be valid
        final_validity = constraint.is_valid(reversed_data)
        assert final_validity.all()


class TestPrecisionStepConstraint:
    """Test precision step constraint."""

    def test_precision_step_round_trip(self):
        """Test precision step constraint round trip."""
        constraint = PrecisionStepConstraint(
            column="price",
            step=0.25  # Quarter increments
        )

        # Create test data with exact steps
        data = pd.DataFrame({
            "price": [10.00, 10.25, 10.50, 10.75, 11.00],
            "item": ["A", "B", "C", "D", "E"]
        })

        # Check initial validity
        assert constraint.is_valid(data).all()

        # Transform
        transformed = constraint.transform(data)

        # Reverse transform
        reversed_data = constraint.reverse_transform(transformed)

        # Check validity
        assert constraint.is_valid(reversed_data).all()

    def test_precision_step_with_violations(self):
        """Test precision step with violations."""
        constraint = PrecisionStepConstraint(
            column="amount",
            step=0.01  # Penny precision
        )

        # Data with precision violations
        data = pd.DataFrame({
            "amount": [10.00, 10.123, 10.50, 10.999]  # Middle values have too much precision
        })

        validity = constraint.is_valid(data)
        assert validity[0] and validity[2], "Exact amounts should be valid"
        assert not validity[1] and not validity[3], "High precision amounts should be invalid"

        # Round trip should fix precision
        transformed = constraint.transform(data)
        reversed_data = constraint.reverse_transform(transformed)

        final_validity = constraint.is_valid(reversed_data)
        assert final_validity.all()


class TestSignConstraint:
    """Test sign constraint."""

    def test_sign_constraint_round_trip(self):
        """Test sign constraint round trip."""
        constraint = SignConstraint(
            column="balance",
            sign="positive"
        )

        # Create test data with positive values
        data = pd.DataFrame({
            "balance": [100.0, 250.0, 1000.0],
            "account": ["A", "B", "C"]
        })

        # Check initial validity
        assert constraint.is_valid(data).all()

        # Transform
        transformed = constraint.transform(data)

        # Reverse transform
        reversed_data = constraint.reverse_transform(transformed)

        # Check validity
        assert constraint.is_valid(reversed_data).all()

    def test_sign_constraint_with_violations(self):
        """Test sign constraint with violations."""
        constraint = SignConstraint(
            column="score",
            sign="non_negative"
        )

        # Data with sign violations
        data = pd.DataFrame({
            "score": [10.0, -5.0, 0.0, 15.0]  # Negative value in index 1
        })

        validity = constraint.is_valid(data)
        assert validity[0] and validity[2] and validity[3], "Non-negative values should be valid"
        assert not validity[1], "Negative value should be invalid"

        # Transform should handle violations
        transformed = constraint.transform(data)
        reversed_data = constraint.reverse_transform(transformed)

        final_validity = constraint.is_valid(reversed_data)
        assert final_validity.all()


class TestLuhnChecksumConstraint:
    """Test Luhn checksum constraint."""

    def test_luhn_checksum_round_trip(self):
        """Test Luhn checksum constraint round trip."""
        constraint = LuhnChecksumConstraint(
            column="credit_card"
        )

        # Create test data with valid Luhn numbers
        data = pd.DataFrame({
            "credit_card": [
                "4532015112830366",  # Valid Visa
                "5555555555554444",  # Valid Mastercard
                "378282246310005"    # Valid Amex
            ],
            "holder": ["Alice", "Bob", "Charlie"]
        })

        # Check initial validity (should be valid)
        assert constraint.is_valid(data).all()

        # Transform
        transformed = constraint.transform(data)

        # Reverse transform
        reversed_data = constraint.reverse_transform(transformed)

        # Check validity
        assert constraint.is_valid(reversed_data).all()

    def test_luhn_checksum_with_violations(self):
        """Test Luhn checksum with violations."""
        constraint = LuhnChecksumConstraint(
            column="card_number"
        )

        # Data with Luhn violations
        data = pd.DataFrame({
            "card_number": [
                "4532015112830366",  # Valid
                "1234567890123456",  # Invalid Luhn
                "5555555555554444"   # Valid
            ]
        })

        validity = constraint.is_valid(data)
        assert validity[0] and validity[2], "Valid Luhn numbers should pass"
        assert not validity[1], "Invalid Luhn number should fail"

        # Transform should handle violations
        transformed = constraint.transform(data)
        reversed_data = constraint.reverse_transform(transformed)

        final_validity = constraint.is_valid(reversed_data)
        assert final_validity.all()


class TestCoOccurrenceConstraint:
    """Test co-occurrence constraint."""

    def test_co_occurrence_round_trip(self):
        """Test co-occurrence constraint round trip."""
        constraint = CoOccurrenceConstraint(
            if_predicate={"column": "type", "operator": "=", "value": "premium"},
            then_predicate={"column": "fee", "operator": ">", "value": 0}
        )

        # Create test data that satisfies the constraint
        data = pd.DataFrame({
            "type": ["basic", "premium", "premium", "basic"],
            "fee": [0, 10, 25, 0],  # Premium accounts have fees
            "customer": ["A", "B", "C", "D"]
        })

        # Check initial validity
        assert constraint.is_valid(data).all()

        # Transform
        transformed = constraint.transform(data)

        # Reverse transform
        reversed_data = constraint.reverse_transform(transformed)

        # Check validity
        assert constraint.is_valid(reversed_data).all()

    def test_co_occurrence_with_violations(self):
        """Test co-occurrence with violations."""
        constraint = CoOccurrenceConstraint(
            if_predicate={"column": "status", "operator": "=", "value": "active"},
            then_predicate={"column": "last_login", "operator": "notnull", "value": None}
        )

        # Data with co-occurrence violations
        data = pd.DataFrame({
            "status": ["active", "inactive", "active", "active"],
            "last_login": [
                pd.Timestamp("2023-01-01"),  # Valid
                pd.NaT,                      # Valid (inactive can have null)
                pd.NaT,                      # Invalid (active shouldn't have null)
                pd.Timestamp("2023-02-01")   # Valid
            ]
        })

        validity = constraint.is_valid(data)
        assert validity[0] and validity[1] and validity[3], "Valid combinations should pass"
        assert not validity[2], "Active with null login should fail"

        # Transform should handle violations
        transformed = constraint.transform(data)
        reversed_data = constraint.reverse_transform(transformed)

        final_validity = constraint.is_valid(reversed_data)
        assert final_validity.all()


class TestRoundTripProperties:
    """Test general round-trip properties for all constraints."""

    @pytest.mark.parametrize("constraint_class,params,test_data", [
        (
            InequalityConstraint,
            {"low_column": "start", "high_column": "end"},
            pd.DataFrame({
                "start": [1, 2, 3],
                "end": [2, 3, 4]
            })
        ),
        (
            SignConstraint,
            {"column": "value", "sign": "positive"},
            pd.DataFrame({
                "value": [1.0, 2.0, 3.0]
            })
        ),
        (
            PrecisionStepConstraint,
            {"column": "price", "step": 0.1},
            pd.DataFrame({
                "price": [1.0, 1.1, 1.2]
            })
        )
    ])
    def test_round_trip_preserves_shape(self, constraint_class, params, test_data):
        """Test that round trip preserves data shape."""
        constraint = constraint_class(**params)

        # Transform
        transformed = constraint.transform(test_data)

        # Reverse transform
        reversed_data = constraint.reverse_transform(transformed)

        # Shape should be preserved
        assert len(reversed_data) == len(test_data)
        assert set(reversed_data.columns) == set(test_data.columns)

    @pytest.mark.parametrize("constraint_class,params,test_data", [
        (
            InequalityConstraint,
            {"low_column": "start", "high_column": "end"},
            pd.DataFrame({
                "start": [1, 2, 3],
                "end": [2, 3, 4]
            })
        ),
        (
            SumEqualsConstraint,
            {"columns_to_add": ["a", "b"], "final_result_column": "sum"},
            pd.DataFrame({
                "a": [1, 2],
                "b": [2, 3],
                "sum": [3, 5]
            })
        )
    ])
    def test_round_trip_satisfies_constraint(self, constraint_class, params, test_data):
        """Test that round trip results satisfy the constraint."""
        constraint = constraint_class(**params)

        # Transform and reverse
        transformed = constraint.transform(test_data)
        reversed_data = constraint.reverse_transform(transformed)

        # Result should satisfy constraint
        validity = constraint.is_valid(reversed_data)
        assert validity.all(), f"Round trip should satisfy {constraint_class.__name__}"