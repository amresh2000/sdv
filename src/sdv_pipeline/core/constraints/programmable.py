"""Programmable constraints using SDV SingleTableProgrammableConstraint pattern."""

import logging
import re
from typing import Dict, List, Any, Optional, Union
import pandas as pd
import numpy as np

try:
    from sdv.constraints.base import Constraint as SDVConstraint
    from sdv.cag.programmable_constraint import SingleTableProgrammableConstraint
except ImportError:
    # Fallback for older SDV versions
    class SingleTableProgrammableConstraint:
        pass
    class SDVConstraint:
        pass


class BaseProgrammableConstraint(SingleTableProgrammableConstraint):
    """Base class for all programmable constraints following SDV pattern."""

    def __init__(self, columns: List[str], constraint_name: str, **kwargs):
        """Initialize base programmable constraint.

        Args:
            columns: List of column names this constraint affects
            constraint_name: Name of the constraint for logging
            **kwargs: Additional constraint-specific parameters
        """
        self.columns = columns
        self.constraint_name = constraint_name
        self.logger = logging.getLogger(__name__)
        self.fitted_data = None
        self.constraint_params = kwargs

        # SDV required attributes
        self._is_single_table = True
        self._constraint_columns = columns

        # Call parent constructor if available
        if hasattr(super(), '__init__'):
            super().__init__()

    def fit(self, data, metadata=None) -> None:
        """Fit the constraint to the data.

        Args:
            data: Training data (dict of DataFrames for multi-table, single DataFrame for legacy)
            metadata: SDV metadata (optional)
        """
        self.logger.info(f"Fitting {self.constraint_name} constraint on columns {self.columns}")

        # Handle both single DataFrame and dict of DataFrames
        if isinstance(data, dict):
            # Multi-table format: get the first (and presumably only) table
            table_name = list(data.keys())[0]
            df = data[table_name]
        else:
            # Single DataFrame format (legacy)
            df = data

        self.fitted_data = df[self.columns].copy()
        self._fit(df)

    def _fit(self, data: pd.DataFrame) -> None:
        """Constraint-specific fitting logic.

        Args:
            data: Training data
        """
        # Default implementation - no fitting required
        pass

    def transform(self, data):
        """Transform data to constraint-friendly space.

        Args:
            data: Data to transform (dict of DataFrames for multi-table, single DataFrame for legacy)

        Returns:
            Transformed data in same format as input
        """
        self.logger.debug(f"Transforming data with {self.constraint_name}")

        # Handle both single DataFrame and dict of DataFrames
        if isinstance(data, dict):
            # Multi-table format: transform each table
            result = {}
            for table_name, df in data.items():
                result[table_name] = self._transform(df)
            return result
        else:
            # Single DataFrame format (legacy)
            return self._transform(data)

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Constraint-specific transformation logic.

        Args:
            data: Data to transform

        Returns:
            Transformed data
        """
        # Default implementation - no transformation
        return data.copy()

    def reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Reverse transform data back to original space.

        Args:
            data: Transformed data

        Returns:
            Data in original space
        """
        self.logger.debug(f"Reverse transforming data with {self.constraint_name}")
        return self._reverse_transform(data)

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Constraint-specific reverse transformation logic.

        Args:
            data: Transformed data

        Returns:
            Data in original space
        """
        # Default implementation - no reverse transformation
        return data.copy()

    def is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if data satisfies the constraint.

        Args:
            data: Data to validate

        Returns:
            Boolean series indicating validity for each row
        """
        return self._is_valid(data)

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Constraint-specific validation logic.

        Args:
            data: Data to validate

        Returns:
            Boolean series indicating validity for each row
        """
        # Default implementation - all rows valid
        return pd.Series([True] * len(data), index=data.index)

    # Additional SDV template methods
    def validate(self, metadata):
        """(Optional) Validate that the metadata is compatible with the constraint"""
        pass

    def validate_input_data(self, data):
        """(Optional) Validate that the data is compatible with the constraint"""
        pass

    def get_updated_metadata(self, metadata):
        """(REQUIRED) The updated metadata that corresponds to the transformed data"""
        return metadata

    def fix_data(self, synthetic_data):
        """(REQUIRED) Given synthetic data, fix it to match the constraint"""
        return synthetic_data

    # Helper methods for schema-resilient constraints
    def _has_column(self, data: pd.DataFrame, column: str) -> bool:
        """Check if a column exists in the data."""
        return column in data.columns

    def _get_available_columns(self, data: pd.DataFrame, column_candidates: list) -> str:
        """Get the first available column from a list of candidates.

        Args:
            data: DataFrame to check
            column_candidates: List of column names to check, in priority order

        Returns:
            First available column name, or None if none found
        """
        for col in column_candidates:
            if self._has_column(data, col):
                return col
        return None

    def _ensure_column_exists(self, data: pd.DataFrame, column: str, default_value=np.nan) -> pd.DataFrame:
        """Ensure a column exists in data, adding it with default value if missing.

        Args:
            data: DataFrame to modify
            column: Column name to ensure exists
            default_value: Value to use if column needs to be created

        Returns:
            DataFrame with the column guaranteed to exist
        """
        result = data.copy()
        if not self._has_column(result, column):
            result[column] = default_value
            self.logger.debug(f"Added missing column {column} with default value")
        return result

    def _safe_column_operation(self, data: pd.DataFrame, column: str, operation, default_result=None):
        """Safely perform an operation on a column, handling missing columns gracefully.

        Args:
            data: DataFrame to operate on
            column: Column name to operate on
            operation: Function that takes (data, column) and returns a result
            default_result: Value to return if column is missing

        Returns:
            Operation result or default_result if column missing
        """
        if self._has_column(data, column):
            try:
                return operation(data, column)
            except Exception as e:
                self.logger.warning(f"Operation failed on column {column}: {e}")
                return default_result
        else:
            self.logger.warning(f"Column {column} not found for operation")
            return default_result


class InequalityConstraint(BaseProgrammableConstraint):
    """Enforce low <= high constraint through transform/reverse_transform."""

    def __init__(self, low_column: str, high_column: str, strict: bool = False, epsilon: float = 1e-6):
        """Initialize inequality constraint.

        Args:
            low_column: Column name for lower bound
            high_column: Column name for upper bound
            strict: Use strict inequality if True
            epsilon: Small value for strict inequality enforcement
        """
        super().__init__(
            columns=[low_column, high_column],
            constraint_name="INEQUALITY",
            low_column=low_column,
            high_column=high_column,
            strict=strict,
            epsilon=epsilon
        )
        self.low_column = low_column
        self.high_column = high_column
        self.strict = strict
        self.epsilon = epsilon

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit inequality constraint by analyzing value ranges."""
        low_vals = data[self.low_column].dropna()
        high_vals = data[self.high_column].dropna()

        self.low_range = (low_vals.min(), low_vals.max())
        self.high_range = (high_vals.min(), high_vals.max())

        # Calculate typical difference for transform
        valid_pairs = data.dropna(subset=[self.low_column, self.high_column])
        if len(valid_pairs) > 0:
            differences = valid_pairs[self.high_column] - valid_pairs[self.low_column]
            self.typical_diff = differences.median()
        else:
            self.typical_diff = 1.0

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform to base+delta space for better model learning."""
        result = data.copy()

        # Transform to base (low) + delta (difference) representation
        valid_mask = data[self.low_column].notna() & data[self.high_column].notna()

        if valid_mask.any():
            # Keep low column as base
            # Transform high to delta (difference)
            delta_col = f"{self.high_column}_delta"
            result[delta_col] = 0.0

            # Calculate delta ensuring non-negative values
            deltas = data.loc[valid_mask, self.high_column] - data.loc[valid_mask, self.low_column]
            if self.strict:
                deltas = np.maximum(deltas, self.epsilon)
            else:
                deltas = np.maximum(deltas, 0.0)

            result.loc[valid_mask, delta_col] = deltas

            # Drop original high column to avoid conflict
            result = result.drop(columns=[self.high_column])

            self.logger.debug(f"Transformed {self.high_column} to delta representation")

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Recreate the high column using the delta representation."""
        result = data.copy()
        delta_col = f"{self.high_column}_delta"

        # Recreate the high column from low + delta (following RoomRateCalculation pattern)
        if delta_col in result.columns and self.low_column in result.columns:
            # Reconstruct the original high column
            result[self.high_column] = result[self.low_column] + result[delta_col]

            # Drop the delta column (clean up transformation artifacts)
            result = result.drop(columns=[delta_col])

            self.logger.debug(f"Recreated {self.high_column} from {self.low_column} + {delta_col}")
        elif self.high_column not in result.columns:
            # If high column is missing and we can't reconstruct it, create with NaN
            result[self.high_column] = np.nan
            self.logger.warning(f"Could not reconstruct {self.high_column} - creating with NaN values")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if low <= high (or low < high for strict)."""
        # Since reverse_transform recreates original columns, we expect original column names
        if self.low_column not in data.columns or self.high_column not in data.columns:
            self.logger.warning(f"Missing columns for validation: {self.low_column}, {self.high_column}")
            return pd.Series(True, index=data.index)

        # Check the inequality constraint using original column names
        valid_mask = data[self.low_column].notna() & data[self.high_column].notna()

        if self.strict:
            condition = data[self.low_column] < data[self.high_column]
        else:
            condition = data[self.low_column] <= data[self.high_column]

        return valid_mask & condition

    def get_updated_metadata(self, metadata):
        """Update metadata to reflect column transformation during training."""
        from copy import deepcopy

        # Deep copy to avoid modifying original
        updated_metadata = deepcopy(metadata)

        # For InequalityConstraint: max_balance → max_balance_delta during transform
        # Need to update metadata to reflect this change for SDV's data processor
        if hasattr(updated_metadata, 'tables') and len(updated_metadata.tables) > 0:
            table_name = list(updated_metadata.tables.keys())[0]
            columns = updated_metadata.tables[table_name].columns

            # Add delta column metadata and remove high column metadata
            delta_col = f"{self.high_column}_delta"
            if self.high_column in columns:
                # Copy metadata from high column to delta column
                high_metadata = columns[self.high_column]
                columns[delta_col] = high_metadata.copy() if isinstance(high_metadata, dict) else {'sdtype': 'numerical'}

                # Remove the original high column from metadata during transform phase
                del columns[self.high_column]

                self.logger.debug(f"Updated metadata: {self.high_column} → {delta_col}")

        return updated_metadata


class SumEqualsConstraint(BaseProgrammableConstraint):
    """Enforce sum of columns equals target column."""

    def __init__(self, sum_columns: List[str], target_column: str, tolerance: float = 1e-6):
        """Initialize sum equals constraint.

        Args:
            sum_columns: List of columns to sum
            target_column: Column that should equal the sum
            tolerance: Tolerance for floating point comparison
        """
        all_columns = sum_columns + [target_column]
        super().__init__(
            columns=all_columns,
            constraint_name="SUM_EQUALS",
            sum_columns=sum_columns,
            target_column=target_column,
            tolerance=tolerance
        )
        self.sum_columns = sum_columns
        self.target_column = target_column
        self.tolerance = tolerance

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing sum patterns."""
        valid_rows = data[self.columns].dropna()
        if len(valid_rows) > 0:
            actual_sums = valid_rows[self.sum_columns].sum(axis=1)
            target_values = valid_rows[self.target_column]
            self.typical_scale = np.abs(target_values).median()
        else:
            self.typical_scale = 1.0

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by replacing target with residual."""
        result = data.copy()

        valid_mask = data[self.columns].notna().all(axis=1)

        if valid_mask.any():
            # Calculate residual: target - sum(other columns)
            actual_sum = data.loc[valid_mask, self.sum_columns].sum(axis=1)
            target_values = data.loc[valid_mask, self.target_column]

            residual_col = f"{self.target_column}_residual"
            result[residual_col] = 0.0
            result.loc[valid_mask, residual_col] = target_values - actual_sum

            # Drop original target to avoid conflict
            result = result.drop(columns=[self.target_column])

            self.logger.debug(f"Transformed {self.target_column} to residual representation")

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Reverse transform by reconstructing target from sum + residual."""
        result = data.copy()

        residual_col = f"{self.target_column}_residual"

        if residual_col in result.columns:
            valid_mask = (
                result[self.sum_columns].notna().all(axis=1) &
                result[residual_col].notna()
            )

            if valid_mask.any():
                # Reconstruct target: sum + residual
                actual_sum = result.loc[valid_mask, self.sum_columns].sum(axis=1)
                residuals = result.loc[valid_mask, residual_col]

                result[self.target_column] = np.nan
                result.loc[valid_mask, self.target_column] = actual_sum + residuals

            # Drop residual column
            result = result.drop(columns=[residual_col])

            self.logger.debug(f"Reverse transformed residual back to {self.target_column}")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if sum equals target within tolerance."""
        # Check if required columns exist
        missing_cols = [col for col in self.columns if not self._has_column(data, col)]
        if missing_cols:
            self.logger.warning(f"Columns {missing_cols} not found for sum validation")
            return pd.Series(True, index=data.index)

        valid_mask = data[self.columns].notna().all(axis=1)

        actual_sum = data[self.sum_columns].sum(axis=1)
        target_values = data[self.target_column]

        within_tolerance = np.abs(actual_sum - target_values) <= self.tolerance

        return valid_mask & within_tolerance

    def get_updated_metadata(self, metadata):
        """Update metadata to reflect column transformation during training."""
        from copy import deepcopy

        # Deep copy to avoid modifying original
        updated_metadata = deepcopy(metadata)

        # For SumEqualsConstraint: target_column → target_column_residual during transform
        # Need to update metadata to reflect this change for SDV's data processor
        if hasattr(updated_metadata, 'tables') and len(updated_metadata.tables) > 0:
            table_name = list(updated_metadata.tables.keys())[0]
            columns = updated_metadata.tables[table_name].columns

            residual_col = f"{self.target_column}_residual"

            # Move metadata from target to residual column
            if self.target_column in columns:
                original_metadata = columns[self.target_column]
                columns[residual_col] = original_metadata.copy() if isinstance(original_metadata, dict) else {'sdtype': 'numerical'}
                del columns[self.target_column]
                self.logger.debug(f"Updated metadata: {self.target_column} → {residual_col}")

        return updated_metadata


class RegexMatchConstraint(BaseProgrammableConstraint):
    """Enforce regex pattern matching through structured generation."""

    def __init__(self, column: str, pattern: str):
        """Initialize regex constraint.

        Args:
            column: Column name to apply pattern to
            pattern: Regex pattern to match
        """
        super().__init__(
            columns=[column],
            constraint_name="REGEX_MATCH",
            column=column,
            pattern=pattern
        )
        self.column = column
        self.pattern = pattern
        self.compiled_pattern = re.compile(pattern)

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing pattern structure."""
        valid_values = data[self.column].dropna()
        matching_values = valid_values[valid_values.str.match(self.pattern, na=False)]

        if len(matching_values) > 0:
            self.example_values = matching_values.tolist()
            self.typical_length = matching_values.str.len().median()
        else:
            self.example_values = []
            self.typical_length = 10

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform strings to structured components."""
        result = data.copy()

        # For now, keep original values - could be enhanced to extract pattern components
        # This is a simplified version that preserves the original column
        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate pattern-compliant strings."""
        result = data.copy()

        # Simple implementation: use examples for invalid values
        if self.example_values:
            invalid_mask = ~data[self.column].str.match(self.pattern, na=False).fillna(False)

            if invalid_mask.any():
                # Replace invalid values with random examples
                n_invalid = invalid_mask.sum()
                replacement_values = np.random.choice(self.example_values, size=n_invalid)
                result.loc[invalid_mask, self.column] = replacement_values

                self.logger.debug(f"Replaced {n_invalid} invalid regex patterns")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if values match the pattern."""
        return data[self.column].str.match(self.pattern, na=False).fillna(False)


class PrecisionStepConstraint(BaseProgrammableConstraint):
    """Enforce decimal precision and step constraints."""

    def __init__(self, column: str, decimals: Optional[int] = None, step: Optional[float] = None):
        """Initialize precision/step constraint.

        Args:
            column: Column name to apply constraint to
            decimals: Number of decimal places (if specified)
            step: Step size for values (if specified)
        """
        super().__init__(
            columns=[column],
            constraint_name="PRECISION_STEP",
            column=column,
            decimals=decimals,
            step=step
        )
        self.column = column
        self.decimals = decimals
        self.step = step

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing existing precision patterns."""
        valid_values = data[self.column].dropna()

        if len(valid_values) > 0:
            self.value_range = (valid_values.min(), valid_values.max())

            # Auto-detect step if not provided
            if self.step is None and len(valid_values) > 1:
                diffs = np.diff(np.sort(valid_values.unique()))
                non_zero_diffs = diffs[diffs > 1e-10]
                if len(non_zero_diffs) > 0:
                    self.detected_step = np.gcd.reduce(non_zero_diffs.astype(int) * 1000) / 1000
                else:
                    self.detected_step = 1.0
        else:
            self.value_range = (0, 100)
            self.detected_step = 1.0

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform values to unconstrained space."""
        result = data.copy()

        # Simple pass-through for now - could normalize to [0,1] range
        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply precision and step constraints."""
        result = data.copy()

        valid_mask = result[self.column].notna()

        if valid_mask.any():
            values = result.loc[valid_mask, self.column]

            # Apply step constraint
            if self.step is not None:
                values = np.round(values / self.step) * self.step
            elif hasattr(self, 'detected_step'):
                values = np.round(values / self.detected_step) * self.detected_step

            # Apply decimal precision
            if self.decimals is not None:
                values = np.round(values, self.decimals)

            result.loc[valid_mask, self.column] = values

            self.logger.debug(f"Applied precision/step constraints to {valid_mask.sum()} values")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if values satisfy precision and step constraints."""
        # Check if the required column exists
        if not self._has_column(data, self.column):
            self.logger.warning(f"Column {self.column} not found for precision validation")
            return pd.Series(True, index=data.index)

        valid_mask = data[self.column].notna()
        result = pd.Series(True, index=data.index)

        if valid_mask.any():
            values = data.loc[valid_mask, self.column]

            # Check step constraint
            if self.step is not None:
                step_valid = np.abs(values % self.step) < 1e-10
                result.loc[valid_mask] &= step_valid

            # Check decimal precision
            if self.decimals is not None:
                rounded_values = np.round(values, self.decimals)
                precision_valid = np.abs(values - rounded_values) < 1e-10
                result.loc[valid_mask] &= precision_valid

        return result


class SignConstraint(BaseProgrammableConstraint):
    """Enforce sign constraints (positive, negative, non-negative)."""

    def __init__(self, column: str, sign: str):
        """Initialize sign constraint.

        Args:
            column: Column name to apply constraint to
            sign: Type of sign constraint ('pos', 'neg', 'nonneg', 'nonpos')
        """
        super().__init__(
            columns=[column],
            constraint_name="SIGN_CONSTRAINT",
            column=column,
            sign=sign
        )
        self.column = column
        self.sign = sign

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing value distribution."""
        valid_values = data[self.column].dropna()

        if len(valid_values) > 0:
            self.value_stats = {
                'min': valid_values.min(),
                'max': valid_values.max(),
                'median': valid_values.median(),
                'std': valid_values.std()
            }
        else:
            self.value_stats = {'min': 0, 'max': 1, 'median': 0.5, 'std': 1}

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform to unconstrained space."""
        result = data.copy()

        valid_mask = result[self.column].notna()

        if valid_mask.any():
            values = result.loc[valid_mask, self.column]

            # Transform based on sign constraint
            if self.sign in ['pos', 'nonneg']:
                # Use log transform for positive values
                transformed_col = f"{self.column}_log"
                result[transformed_col] = np.nan

                positive_mask = values > 0
                if positive_mask.any():
                    result.loc[valid_mask & positive_mask, transformed_col] = np.log(
                        values[positive_mask]
                    )

                # Drop original column
                result = result.drop(columns=[self.column])

            elif self.sign in ['neg', 'nonpos']:
                # Use log transform for negative values
                transformed_col = f"{self.column}_neg_log"
                result[transformed_col] = np.nan

                negative_mask = values < 0
                if negative_mask.any():
                    result.loc[valid_mask & negative_mask, transformed_col] = np.log(
                        -values[negative_mask]
                    )

                # Drop original column
                result = result.drop(columns=[self.column])

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply sign constraints."""
        result = data.copy()

        transformed_col = f"{self.column}_log"
        neg_transformed_col = f"{self.column}_neg_log"

        if transformed_col in result.columns:
            # Reverse log transform for positive constraints
            valid_mask = result[transformed_col].notna()

            result[self.column] = np.nan
            if valid_mask.any():
                log_values = result.loc[valid_mask, transformed_col]
                values = np.exp(log_values)

                # Apply sign constraint
                if self.sign == 'pos':
                    values = np.maximum(values, 1e-10)  # Ensure positive
                elif self.sign == 'nonneg':
                    values = np.maximum(values, 0.0)  # Ensure non-negative

                result.loc[valid_mask, self.column] = values

            result = result.drop(columns=[transformed_col])

        elif neg_transformed_col in result.columns:
            # Reverse log transform for negative constraints
            valid_mask = result[neg_transformed_col].notna()

            result[self.column] = np.nan
            if valid_mask.any():
                log_values = result.loc[valid_mask, neg_transformed_col]
                values = -np.exp(log_values)

                # Apply sign constraint
                if self.sign == 'neg':
                    values = np.minimum(values, -1e-10)  # Ensure negative
                elif self.sign == 'nonpos':
                    values = np.minimum(values, 0.0)  # Ensure non-positive

                result.loc[valid_mask, self.column] = values

            result = result.drop(columns=[neg_transformed_col])

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if values satisfy sign constraint."""
        # Check if the required column exists
        if not self._has_column(data, self.column):
            self.logger.warning(f"Column {self.column} not found for sign validation")
            return pd.Series(True, index=data.index)

        valid_mask = data[self.column].notna()
        result = pd.Series(True, index=data.index)

        if valid_mask.any():
            values = data.loc[valid_mask, self.column]

            if self.sign == 'pos':
                result.loc[valid_mask] = values > 0
            elif self.sign == 'neg':
                result.loc[valid_mask] = values < 0
            elif self.sign == 'nonneg':
                result.loc[valid_mask] = values >= 0
            elif self.sign == 'nonpos':
                result.loc[valid_mask] = values <= 0

        return result

    def get_updated_metadata(self, metadata):
        """Update metadata to reflect column transformation during training."""
        from copy import deepcopy

        # Deep copy to avoid modifying original
        updated_metadata = deepcopy(metadata)

        # For SignConstraint: original_col → original_col_log or original_col_neg_log during transform
        # Need to update metadata to reflect this change for SDV's data processor
        if hasattr(updated_metadata, 'tables') and len(updated_metadata.tables) > 0:
            table_name = list(updated_metadata.tables.keys())[0]
            columns = updated_metadata.tables[table_name].columns

            # Determine the transformed column name based on sign constraint
            if self.sign in ['pos', 'nonneg']:
                transformed_col = f"{self.column}_log"
            else:  # neg, nonpos
                transformed_col = f"{self.column}_neg_log"

            # Move metadata from original to transformed column
            if self.column in columns:
                original_metadata = columns[self.column]
                columns[transformed_col] = original_metadata.copy() if isinstance(original_metadata, dict) else {'sdtype': 'numerical'}
                del columns[self.column]
                self.logger.debug(f"Updated metadata: {self.column} → {transformed_col}")

        return updated_metadata


class RangeConstConstraint(BaseProgrammableConstraint):
    """Enforce min/max range constraints with constants."""

    def __init__(self, column: str, min_value: Union[int, float], max_value: Union[int, float]):
        """Initialize range constraint.

        Args:
            column: Column name to apply constraint to
            min_value: Minimum allowed value
            max_value: Maximum allowed value
        """
        super().__init__(
            columns=[column],
            constraint_name="RANGE_CONST",
            column=column,
            min_value=min_value,
            max_value=max_value
        )
        self.column = column
        self.min_value = min_value
        self.max_value = max_value

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing value distribution within range."""
        valid_values = data[self.column].dropna()

        # Filter to values within range
        in_range = valid_values[
            (valid_values >= self.min_value) &
            (valid_values <= self.max_value)
        ]

        if len(in_range) > 0:
            self.range_stats = {
                'mean': in_range.mean(),
                'std': in_range.std(),
                'median': in_range.median()
            }
        else:
            self.range_stats = {
                'mean': (self.min_value + self.max_value) / 2,
                'std': (self.max_value - self.min_value) / 6,
                'median': (self.min_value + self.max_value) / 2
            }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform to normalized [0, 1] space."""
        result = data.copy()

        valid_mask = result[self.column].notna()

        if valid_mask.any():
            values = result.loc[valid_mask, self.column]

            # Normalize to [0, 1] range
            normalized_col = f"{self.column}_normalized"
            range_span = self.max_value - self.min_value

            if range_span > 0:
                normalized_values = (values - self.min_value) / range_span
                # Clamp to [0, 1] range
                normalized_values = np.clip(normalized_values, 0, 1)

                result[normalized_col] = np.nan
                result.loc[valid_mask, normalized_col] = normalized_values

                # Drop original column
                result = result.drop(columns=[self.column])

                self.logger.debug(f"Normalized {self.column} to [0,1] range")

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Reverse transform and apply range constraints."""
        result = data.copy()

        normalized_col = f"{self.column}_normalized"

        if normalized_col in result.columns:
            valid_mask = result[normalized_col].notna()

            if valid_mask.any():
                normalized_values = result.loc[valid_mask, normalized_col]

                # Clamp normalized values to [0, 1]
                normalized_values = np.clip(normalized_values, 0, 1)

                # Scale back to original range
                range_span = self.max_value - self.min_value
                values = self.min_value + normalized_values * range_span

                result[self.column] = np.nan
                result.loc[valid_mask, self.column] = values

                self.logger.debug(f"Denormalized {normalized_col} back to range [{self.min_value}, {self.max_value}]")

            # Drop normalized column
            result = result.drop(columns=[normalized_col])

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if values are within range."""
        # Check if the required column exists
        if not self._has_column(data, self.column):
            self.logger.warning(f"Column {self.column} not found for range validation")
            return pd.Series(True, index=data.index)

        valid_mask = data[self.column].notna()

        within_range = (
            (data[self.column] >= self.min_value) &
            (data[self.column] <= self.max_value)
        )

        return valid_mask & within_range

    def get_updated_metadata(self, metadata):
        """Update metadata to reflect column transformation during training."""
        from copy import deepcopy

        # Deep copy to avoid modifying original
        updated_metadata = deepcopy(metadata)

        # For RangeConstConstraint: original_col → original_col_normalized during transform
        # Need to update metadata to reflect this change for SDV's data processor
        if hasattr(updated_metadata, 'tables') and len(updated_metadata.tables) > 0:
            table_name = list(updated_metadata.tables.keys())[0]
            columns = updated_metadata.tables[table_name].columns

            normalized_col = f"{self.column}_normalized"

            # Move metadata from original to normalized column
            if self.column in columns:
                original_metadata = columns[self.column]
                columns[normalized_col] = original_metadata.copy() if isinstance(original_metadata, dict) else {'sdtype': 'numerical'}
                del columns[self.column]
                self.logger.debug(f"Updated metadata: {self.column} → {normalized_col}")

        return updated_metadata


class CoOccurrenceConstraint(BaseProgrammableConstraint):
    """Enforce conditional logic: if condition A then condition B."""

    def __init__(self, condition_column: str, condition_value: Any,
                 target_column: str, target_value: Any):
        """Initialize co-occurrence constraint.

        Args:
            condition_column: Column name for condition
            condition_value: Value that triggers the constraint
            target_column: Column that must have target_value when condition is met
            target_value: Required value in target column
        """
        super().__init__(
            columns=[condition_column, target_column],
            constraint_name="CO_OCCURRENCE",
            condition_column=condition_column,
            condition_value=condition_value,
            target_column=target_column,
            target_value=target_value
        )
        self.condition_column = condition_column
        self.condition_value = condition_value
        self.target_column = target_column
        self.target_value = target_value

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing co-occurrence patterns."""
        valid_data = data[self.columns].dropna()

        # Analyze pattern compliance
        condition_met = valid_data[self.condition_column] == self.condition_value
        target_correct = valid_data[self.target_column] == self.target_value

        if condition_met.any():
            compliance_rate = (condition_met & target_correct).sum() / condition_met.sum()
            self.pattern_stats = {
                'compliance_rate': compliance_rate,
                'condition_frequency': condition_met.mean(),
                'target_frequency': target_correct.mean()
            }
        else:
            self.pattern_stats = {
                'compliance_rate': 1.0,
                'condition_frequency': 0.1,
                'target_frequency': 0.1
            }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by encoding logical relationship."""
        result = data.copy()

        # Create indicator for logical consistency
        valid_mask = result[self.columns].notna().all(axis=1)

        if valid_mask.any():
            condition_met = result.loc[valid_mask, self.condition_column] == self.condition_value
            target_correct = result.loc[valid_mask, self.target_column] == self.target_value

            # Create consistency indicator
            consistency_col = f"{self.condition_column}_{self.target_column}_consistent"
            result[consistency_col] = True

            # Mark inconsistent cases
            inconsistent = condition_met & ~target_correct
            result.loc[valid_mask & inconsistent, consistency_col] = False

            self.logger.debug(f"Created consistency indicator for co-occurrence constraint")

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce co-occurrence logic."""
        result = data.copy()

        consistency_col = f"{self.condition_column}_{self.target_column}_consistent"

        if consistency_col in result.columns:
            valid_mask = result[self.columns].notna().all(axis=1)

            if valid_mask.any():
                condition_met = result.loc[valid_mask, self.condition_column] == self.condition_value
                should_be_consistent = result.loc[valid_mask, consistency_col]

                # Where condition is met and should be consistent, set target value
                enforce_mask = valid_mask & condition_met & should_be_consistent
                if enforce_mask.any():
                    result.loc[enforce_mask, self.target_column] = self.target_value
                    self.logger.debug(f"Enforced co-occurrence for {enforce_mask.sum()} rows")

            # Drop consistency column
            result = result.drop(columns=[consistency_col])

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if co-occurrence constraint is satisfied."""
        # Check if required columns exist
        missing_cols = [col for col in self.columns if not self._has_column(data, col)]
        if missing_cols:
            self.logger.warning(f"Columns {missing_cols} not found for co-occurrence validation")
            return pd.Series(True, index=data.index)

        valid_mask = data[self.columns].notna().all(axis=1)
        result = pd.Series(True, index=data.index)

        if valid_mask.any():
            condition_met = data.loc[valid_mask, self.condition_column] == self.condition_value
            target_correct = data.loc[valid_mask, self.target_column] == self.target_value

            # Where condition is met, target must be correct
            constraint_satisfied = ~condition_met | target_correct
            result.loc[valid_mask] = constraint_satisfied

        return result

    def get_updated_metadata(self, metadata):
        """Update metadata to include the tracking column during transformation."""
        from copy import deepcopy

        # Deep copy to avoid modifying original
        updated_metadata = deepcopy(metadata)

        # For CoOccurrenceConstraint: adds consistency tracking column during transform
        if hasattr(updated_metadata, 'tables') and len(updated_metadata.tables) > 0:
            table_name = list(updated_metadata.tables.keys())[0]
            columns = updated_metadata.tables[table_name].columns

            consistency_col = f"{self.condition_column}_{self.target_column}_consistent"
            columns[consistency_col] = {'sdtype': 'boolean'}
            self.logger.debug(f"Added consistency tracking column: {consistency_col}")

        return updated_metadata


class CategoryMapConstraint(BaseProgrammableConstraint):
    """Enforce categorical dependencies through mapping."""

    def __init__(self, driver_column: str, dependent_column: str, category_map: Dict[Any, Any]):
        """Initialize category mapping constraint.

        Args:
            driver_column: Column that drives the mapping
            dependent_column: Column that depends on driver
            category_map: Dictionary mapping driver values to dependent values
        """
        super().__init__(
            columns=[driver_column, dependent_column],
            constraint_name="CATEGORY_MAP",
            driver_column=driver_column,
            dependent_column=dependent_column,
            category_map=category_map
        )
        self.driver_column = driver_column
        self.dependent_column = dependent_column
        self.category_map = category_map

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing mapping compliance."""
        valid_data = data[self.columns].dropna()

        if len(valid_data) > 0:
            # Check how well data follows the mapping
            compliance_count = 0
            total_mappable = 0

            for driver_val, expected_dependent in self.category_map.items():
                driver_mask = valid_data[self.driver_column] == driver_val
                if driver_mask.any():
                    total_mappable += driver_mask.sum()
                    correct_dependent = valid_data.loc[driver_mask, self.dependent_column] == expected_dependent
                    compliance_count += correct_dependent.sum()

            if total_mappable > 0:
                self.compliance_rate = compliance_count / total_mappable
            else:
                self.compliance_rate = 1.0
        else:
            self.compliance_rate = 1.0

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by encoding mapping relationship."""
        result = data.copy()

        # Create indicator for mapping compliance
        valid_mask = result[self.columns].notna().all(axis=1)

        if valid_mask.any():
            mapping_correct_col = f"{self.driver_column}_{self.dependent_column}_mapped"
            result[mapping_correct_col] = True

            for driver_val, expected_dependent in self.category_map.items():
                driver_mask = result[self.driver_column] == driver_val
                dependent_incorrect = result[self.dependent_column] != expected_dependent

                incorrect_mapping = valid_mask & driver_mask & dependent_incorrect
                result.loc[incorrect_mapping, mapping_correct_col] = False

            self.logger.debug(f"Created mapping indicator for category constraint")

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce category mapping."""
        result = data.copy()

        mapping_correct_col = f"{self.driver_column}_{self.dependent_column}_mapped"

        if mapping_correct_col in result.columns:
            valid_mask = result[self.columns].notna().all(axis=1)
            should_map = result[mapping_correct_col]

            if valid_mask.any():
                for driver_val, expected_dependent in self.category_map.items():
                    driver_mask = result[self.driver_column] == driver_val
                    enforce_mask = valid_mask & driver_mask & should_map

                    if enforce_mask.any():
                        result.loc[enforce_mask, self.dependent_column] = expected_dependent
                        self.logger.debug(f"Enforced mapping {driver_val} -> {expected_dependent} for {enforce_mask.sum()} rows")

            # Drop mapping column
            result = result.drop(columns=[mapping_correct_col])

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if category mapping is satisfied."""
        # Check if required columns exist
        missing_cols = [col for col in self.columns if not self._has_column(data, col)]
        if missing_cols:
            self.logger.warning(f"Columns {missing_cols} not found for category mapping validation")
            return pd.Series(True, index=data.index)

        valid_mask = data[self.columns].notna().all(axis=1)
        result = pd.Series(True, index=data.index)

        if valid_mask.any():
            for driver_val, expected_dependent in self.category_map.items():
                driver_mask = data[self.driver_column] == driver_val
                dependent_correct = data[self.dependent_column] == expected_dependent

                # Where driver matches, dependent must be correct
                mapping_satisfied = ~driver_mask | dependent_correct
                result &= mapping_satisfied

        return result

    def get_updated_metadata(self, metadata):
        """Update metadata to include the tracking column during transformation."""
        from copy import deepcopy

        # Deep copy to avoid modifying original
        updated_metadata = deepcopy(metadata)

        # For CategoryMapConstraint: adds mapping tracking column during transform
        if hasattr(updated_metadata, 'tables') and len(updated_metadata.tables) > 0:
            table_name = list(updated_metadata.tables.keys())[0]
            columns = updated_metadata.tables[table_name].columns

            mapping_correct_col = f"{self.driver_column}_{self.dependent_column}_mapped"
            columns[mapping_correct_col] = {'sdtype': 'boolean'}
            self.logger.debug(f"Added mapping tracking column: {mapping_correct_col}")

        return updated_metadata



class UniqueCombinationsConstraint(BaseProgrammableConstraint):
    """Enforce unique combinations across columns using programmable constraint pattern."""

    def __init__(self, column_names: List[str]):
        """Initialize unique combinations constraint.

        Args:
            column_names: List of columns whose combinations must be unique
        """
        super().__init__(column_names, "UniqueCombinationsConstraint")
        self.column_names = column_names
        self.seen_combinations = set()

    def _fit(self, data: pd.DataFrame) -> None:
        """Learn unique combinations from training data."""
        if all(col in data.columns for col in self.column_names):
            combinations = data[self.column_names].apply(tuple, axis=1)
            self.seen_combinations = set(combinations.dropna())
            self.logger.info(f"Learned {len(self.seen_combinations)} unique combinations for columns {self.column_names}")

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform data - for uniqueness, we just pass through."""
        return data

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Reverse transform data - for uniqueness, we just pass through."""
        return data

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if data satisfies unique combinations constraint."""
        if data.empty:
            return pd.Series([], dtype=bool)

        if not all(col in data.columns for col in self.column_names):
            return pd.Series(True, index=data.index)

        # Check for duplicate combinations within generated data
        combinations = data[self.column_names].apply(tuple, axis=1)
        duplicated = combinations.duplicated(keep=False)

        return ~duplicated


class ValueInSetConstraint(BaseProgrammableConstraint):
    """Enforce that column values are in allowed set using programmable constraint pattern."""

    def __init__(self, column: str, value_set: List[str]):
        """Initialize value in set constraint.

        Args:
            column: Column name to constrain
            value_set: List of allowed values
        """
        super().__init__([column], "ValueInSetConstraint")
        self.column = column
        self.value_set = set(value_set)

    def _fit(self, data: pd.DataFrame) -> None:
        """Learn from training data."""
        if self.column in data.columns:
            actual_values = set(data[self.column].dropna().unique())
            self.logger.info(f"Column {self.column} has {len(actual_values)} unique values")

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform data - for value set, we just pass through."""
        return data

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Reverse transform data - for value set, we just pass through."""
        return data

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if data satisfies value in set constraint."""
        if data.empty:
            return pd.Series([], dtype=bool)

        if self.column not in data.columns:
            return pd.Series(True, index=data.index)

        # Check if values are in allowed set
        col_data = data[self.column]
        valid_mask = col_data.isin(self.value_set) | col_data.isna()

        return valid_mask


class RatioBoundConstraint(BaseProgrammableConstraint):
    """Enforce ratio bounds between two columns using programmable constraint pattern."""

    def __init__(self, numerator_column: str, denominator_column: str, min_ratio: float, max_ratio: float):
        """Initialize ratio bound constraint.

        Args:
            numerator_column: Numerator column name
            denominator_column: Denominator column name
            min_ratio: Minimum allowed ratio
            max_ratio: Maximum allowed ratio
        """
        super().__init__([numerator_column, denominator_column], "RatioBoundConstraint")
        self.numerator_column = numerator_column
        self.denominator_column = denominator_column
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio

    def _fit(self, data: pd.DataFrame) -> None:
        """Learn from training data."""
        if all(col in data.columns for col in [self.numerator_column, self.denominator_column]):
            num_data = data[self.numerator_column]
            den_data = data[self.denominator_column]

            # Calculate ratios where denominator is not zero
            valid_mask = (den_data != 0) & num_data.notna() & den_data.notna()
            if valid_mask.sum() > 0:
                ratios = num_data[valid_mask] / den_data[valid_mask]
                actual_min = ratios.min()
                actual_max = ratios.max()
                self.logger.info(f"Actual ratio range: {actual_min:.3f} to {actual_max:.3f}, "
                               f"target: {self.min_ratio:.3f} to {self.max_ratio:.3f}")

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform data - for ratio bounds, we just pass through."""
        return data

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Reverse transform data - for ratio bounds, we just pass through."""
        return data

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if data satisfies ratio bound constraint."""
        if data.empty:
            return pd.Series([], dtype=bool)

        if not all(col in data.columns for col in [self.numerator_column, self.denominator_column]):
            return pd.Series(True, index=data.index)

        num_data = data[self.numerator_column]
        den_data = data[self.denominator_column]

        # Handle cases where denominator is zero or either value is null
        invalid_mask = (den_data == 0) | num_data.isna() | den_data.isna()

        # Calculate ratios for valid cases
        ratios = pd.Series(np.nan, index=data.index)
        valid_idx = ~invalid_mask
        if valid_idx.sum() > 0:
            ratios.loc[valid_idx] = num_data.loc[valid_idx] / den_data.loc[valid_idx]

        # Check bounds for valid ratios
        valid_mask = pd.Series(True, index=data.index)
        valid_ratio_mask = ratios.notna()
        if valid_ratio_mask.sum() > 0:
            ratio_bounds_ok = (ratios >= self.min_ratio) & (ratios <= self.max_ratio)
            valid_mask.loc[valid_ratio_mask] = ratio_bounds_ok.loc[valid_ratio_mask]

        return valid_mask


class TimeGapRangeConstraint(BaseProgrammableConstraint):
    """Enforce temporal gaps within reasonable ranges using programmable constraint pattern."""

    def __init__(self, date_column: str, groupby_columns: List[str], min_gap_days: int = 0, max_gap_days: int = 365):
        """Initialize time gap range constraint.

        Args:
            date_column: Date/datetime column to analyze
            groupby_columns: Columns to group by
            min_gap_days: Minimum gap in days
            max_gap_days: Maximum gap in days
        """
        columns = [date_column] + groupby_columns
        super().__init__(columns, "TimeGapRangeConstraint")
        self.date_column = date_column
        self.groupby_columns = groupby_columns
        self.min_gap_days = min_gap_days
        self.max_gap_days = max_gap_days

    def _fit(self, data: pd.DataFrame) -> None:
        """Learn from training data."""
        if all(col in data.columns for col in self.columns):
            # Convert date column to datetime if needed
            date_data = pd.to_datetime(data[self.date_column], errors='coerce')
            if date_data.notna().sum() > 0:
                self.logger.info(f"Date column {self.date_column} converted to datetime")

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform data - for time gaps, we just pass through."""
        return data

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Reverse transform data - for time gaps, we just pass through."""
        return data

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if data satisfies time gap range constraint."""
        if data.empty:
            return pd.Series([], dtype=bool)

        if not all(col in data.columns for col in self.columns):
            return pd.Series(True, index=data.index)

        valid_mask = pd.Series(True, index=data.index)

        try:
            # Convert date column to datetime
            date_data = pd.to_datetime(data[self.date_column], errors='coerce')

            # Group by specified columns and check gaps within each group
            if self.groupby_columns:
                for group_vals, group_data in data.groupby(self.groupby_columns):
                    group_dates = date_data.loc[group_data.index].dropna().sort_values()

                    if len(group_dates) > 1:
                        # Calculate gaps between consecutive dates
                        gaps_days = group_dates.diff().dt.days.dropna()

                        # Check if any gaps violate constraints
                        invalid_gaps = (gaps_days < self.min_gap_days) | (gaps_days > self.max_gap_days)

                        if invalid_gaps.any():
                            # Mark all rows in this group as invalid if gaps are bad
                            valid_mask.loc[group_data.index] = False
            else:
                # No grouping - check gaps across entire dataset
                sorted_dates = date_data.dropna().sort_values()
                if len(sorted_dates) > 1:
                    gaps_days = sorted_dates.diff().dt.days.dropna()
                    invalid_gaps = (gaps_days < self.min_gap_days) | (gaps_days > self.max_gap_days)

                    if invalid_gaps.any():
                        valid_mask[:] = False

        except Exception as e:
            self.logger.warning(f"Time gap validation failed: {str(e)}")

        return valid_mask


class ChainedInequalityConstraint(BaseProgrammableConstraint):
    """Enforce chained inequalities across multiple columns using programmable constraint pattern."""

    def __init__(self, columns: List[str], strict: bool = False):
        """Initialize chained inequality constraint.

        Args:
            columns: Columns in order of inequality chain (col1 <= col2 <= col3...)
            strict: Use strict inequality (<)
        """
        super().__init__(columns, "ChainedInequalityConstraint")
        self.columns = columns
        self.strict = strict

    def _fit(self, data: pd.DataFrame) -> None:
        """Learn from training data."""
        if all(col in data.columns for col in self.columns):
            self.logger.info(f"Chained inequality constraint for columns: {self.columns}")

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform data - for chained inequality, we just pass through."""
        return data

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Reverse transform data - for chained inequality, we just pass through."""
        return data

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if data satisfies chained inequality constraint."""
        if data.empty:
            return pd.Series([], dtype=bool)

        if not all(col in data.columns for col in self.columns):
            return pd.Series(True, index=data.index)

        if len(self.columns) < 2:
            return pd.Series(True, index=data.index)

        valid_mask = pd.Series(True, index=data.index)

        # Check each adjacent pair in the chain
        for i in range(len(self.columns) - 1):
            col1 = self.columns[i]
            col2 = self.columns[i + 1]

            col1_data = data[col1]
            col2_data = data[col2]

            # Skip rows where either value is null
            valid_rows = col1_data.notna() & col2_data.notna()

            if valid_rows.sum() > 0:
                if self.strict:
                    pair_valid = col1_data < col2_data
                else:
                    pair_valid = col1_data <= col2_data

                # Only check constraint where both values are present
                pair_valid = pair_valid | ~valid_rows
                valid_mask &= pair_valid

        return valid_mask


class ScalarRangeConstraint(BaseProgrammableConstraint):
    """Enforce scalar value range bounds using programmable constraint pattern."""

    def __init__(self, column: str, min_value: float, max_value: float, strict_boundaries: bool = False):
        """Initialize scalar range constraint.

        Args:
            column: Column name to constrain
            min_value: Minimum allowed value
            max_value: Maximum allowed value
            strict_boundaries: Use strict inequality (< >)
        """
        super().__init__([column], "ScalarRangeConstraint")
        self.column = column
        self.min_value = min_value
        self.max_value = max_value
        self.strict_boundaries = strict_boundaries

    def _fit(self, data: pd.DataFrame) -> None:
        """Learn from training data."""
        if self.column in data.columns:
            col_data = data[self.column].dropna()
            if len(col_data) > 0:
                actual_min = col_data.min()
                actual_max = col_data.max()
                self.logger.info(f"Column {self.column} actual range: {actual_min:.3f} to {actual_max:.3f}, "
                               f"target: {self.min_value:.3f} to {self.max_value:.3f}")

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform data - for scalar range, we just pass through."""
        return data

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Reverse transform data - for scalar range, we just pass through."""
        return data

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if data satisfies scalar range constraint."""
        if data.empty:
            return pd.Series([], dtype=bool)

        if self.column not in data.columns:
            return pd.Series(True, index=data.index)

        col_data = data[self.column]

        # Handle null values (consider them valid)
        valid_mask = pd.Series(True, index=data.index)
        non_null_mask = col_data.notna()

        if non_null_mask.sum() > 0:
            if self.strict_boundaries:
                # Strict: min_value < column < max_value
                range_valid = (col_data > self.min_value) & (col_data < self.max_value)
            else:
                # Non-strict: min_value <= column <= max_value
                range_valid = (col_data >= self.min_value) & (col_data <= self.max_value)

            # Only check constraint where values are non-null
            range_valid = range_valid | ~non_null_mask
            valid_mask = range_valid

        return valid_mask