"""Advanced group constraint implementations for Phase 2."""

import logging
import uuid
from typing import Dict, List, Any, Optional, Union, Tuple
import pandas as pd
import numpy as np

from .programmable_constraints import BaseProgrammableConstraint




class GroupDistinctConstraint(BaseProgrammableConstraint):
    """Ensure distinct values within groups for specified columns."""

    def __init__(self, groupby_columns: List[str], target_column: str):
        """Initialize group distinct constraint.

        Args:
            groupby_columns: Columns to group by
            target_column: Column that must have distinct values within each group
        """
        all_columns = groupby_columns + [target_column]
        super().__init__(
            columns=all_columns,
            constraint_name="GROUP_DISTINCT",
            groupby_columns=groupby_columns,
            target_column=target_column
        )
        self.groupby_columns = groupby_columns
        self.target_column = target_column

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing distinctness patterns within groups."""
        if not self.groupby_columns or not self.target_column:
            self.distinctness_stats = {}
            return

        self.distinctness_stats = {}

        # Check distinctness within groups for target column
        group_distinctness = []
        for group_key, group_data in data.groupby(self.groupby_columns):
            values = group_data[self.target_column].dropna()
            if len(values) > 0:
                distinctness_ratio = len(values.unique()) / len(values)
                group_distinctness.append(distinctness_ratio)

        self.distinctness_stats[self.target_column] = {
            "avg_distinctness": np.mean(group_distinctness) if group_distinctness else 1.0,
            "min_distinctness": np.min(group_distinctness) if group_distinctness else 1.0,
            "groups_with_duplicates": sum(1 for d in group_distinctness if d < 1.0)
        }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding distinctness tracking."""
        result = data.copy()

        if not self.groupby_columns or not self.target_column:
            return result

        # Add distinctness indicator for target column
        distinct_col = f"{self.target_column}_group_distinct"
        result[distinct_col] = True

        # Mark rows with duplicates within groups
        for group_key, group_data in result.groupby(self.groupby_columns):
            group_indices = group_data.index
            values = group_data[self.target_column]

            # Find duplicated values
            duplicated_mask = values.duplicated(keep='first')
            if duplicated_mask.any():
                result.loc[group_indices[duplicated_mask], distinct_col] = False

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce distinctness by modifying duplicate values."""
        result = data.copy()

        modifications = []

        distinct_col = f"{self.target_column}_group_distinct"

        if distinct_col not in result.columns:
            return result

        # Process each group
        for group_key, group_data in result.groupby(self.groupby_columns):
                group_indices = group_data.index
                should_be_distinct = group_data[distinct_col]

                # Only process rows that should be distinct
                distinct_indices = group_indices[should_be_distinct]
                if len(distinct_indices) <= 1:
                    continue

                values = result.loc[distinct_indices, self.target_column]

                # Find and fix duplicates
                seen_values = set()
                for idx in distinct_indices:
                    original_value = result.at[idx, self.target_column]

                    if pd.isna(original_value):
                        continue

                    if original_value in seen_values:
                        # Generate a unique value
                        if isinstance(original_value, (int, float)):
                            # For numeric values, add small increment
                            new_value = original_value
                            increment = 1
                            while new_value in seen_values:
                                new_value = original_value + increment
                                increment += 1
                        else:
                            # For string values, add suffix
                            new_value = str(original_value)
                            suffix = 1
                            while new_value in seen_values:
                                new_value = f"{original_value}_{suffix}"
                                suffix += 1

                        result.at[idx, self.target_column] = new_value
                        modifications.append(f"Group {group_key}, {self.target_column}: {original_value} → {new_value}")
                        seen_values.add(new_value)
                    else:
                        seen_values.add(original_value)

        # Clean up tracking column
        if distinct_col in result.columns:
            result = result.drop(columns=[distinct_col])

        if modifications:
            self.logger.info(f"Group distinctness modifications: {len(modifications)} values changed")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if values are distinct within groups."""
        if not self.groupby_columns or not self.target_column:
            return pd.Series(True, index=data.index)

        # Check if required columns exist
        missing_groupby = [col for col in self.groupby_columns if not self._has_column(data, col)]
        if missing_groupby or not self._has_column(data, self.target_column):
            self.logger.warning(f"Missing columns for group distinct validation: {missing_groupby + [self.target_column] if not self._has_column(data, self.target_column) else missing_groupby}")
            return pd.Series(True, index=data.index)  # Can't validate, assume valid

        result = pd.Series(True, index=data.index)

        try:
            for group_key, group_data in data.groupby(self.groupby_columns):
                group_indices = group_data.index
                values = group_data[self.target_column].dropna()

                if len(values) > 0:
                    # Check if all values in group are distinct
                    has_duplicates = values.duplicated().any()
                    if has_duplicates:
                        result.loc[group_indices] = False
        except Exception as e:
            self.logger.warning(f"Group distinct validation failed: {e}")
            # Return all valid if validation fails
            return pd.Series(True, index=data.index)

        return result

    def get_updated_metadata(self, metadata):
        """Update metadata to include the tracking column during transformation."""
        from copy import deepcopy

        # Deep copy metadata to avoid modifying original
        updated_metadata = deepcopy(metadata)

        # For single-table constraints, handle Metadata object or dict
        if hasattr(updated_metadata, 'tables'):
            # It's a Metadata object
            tables = updated_metadata.tables
            table_name = list(tables.keys())[0]  # Single table
            columns = tables[table_name].columns
        else:
            # It's a dict
            if 'tables' in updated_metadata:
                table_name = list(updated_metadata['tables'].keys())[0]
                columns = updated_metadata['tables'][table_name]['columns']
            else:
                # Direct columns format
                columns = updated_metadata.get('columns', {})

        # Add the tracking column
        distinct_col = f"{self.target_column}_group_distinct"
        columns[distinct_col] = {'sdtype': 'boolean'}

        return updated_metadata


class GroupExistsInSetConstraint(BaseProgrammableConstraint):
    """Ensure group values exist in a predefined set."""

    def __init__(self, groupby_columns: List[str], target_column: str, allowed_values: List[Any]):
        """Initialize group exists in set constraint.

        Args:
            groupby_columns: Columns to group by
            target_column: Column whose values must be in allowed set
            allowed_values: Set of allowed values
        """
        all_columns = groupby_columns + [target_column]
        super().__init__(
            columns=all_columns,
            constraint_name="GROUP_EXISTS_IN_SET",
            groupby_columns=groupby_columns,
            target_column=target_column,
            allowed_values=allowed_values
        )
        self.groupby_columns = groupby_columns
        self.target_column = target_column
        self.allowed_values = set(allowed_values)

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing value compliance within groups."""
        if not self.groupby_columns:
            self.compliance_stats = {"overall_compliance": 1.0}
            return

        compliance_by_group = {}

        for group_key, group_data in data.groupby(self.groupby_columns):
            values = group_data[self.target_column].dropna()
            if len(values) > 0:
                compliant_values = sum(1 for v in values if v in self.allowed_values)
                compliance_rate = compliant_values / len(values)
                compliance_by_group[group_key] = compliance_rate

        self.compliance_stats = {
            "overall_compliance": np.mean(list(compliance_by_group.values())) if compliance_by_group else 1.0,
            "compliant_groups": sum(1 for rate in compliance_by_group.values() if rate == 1.0),
            "total_groups": len(compliance_by_group)
        }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding compliance tracking."""
        result = data.copy()

        # Add compliance indicator
        compliance_col = f"{self.target_column}_in_allowed_set"
        result[compliance_col] = result[self.target_column].isin(self.allowed_values)

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce membership by replacing invalid values."""
        result = data.copy()

        compliance_col = f"{self.target_column}_in_allowed_set"

        if compliance_col not in result.columns:
            return result

        # Replace non-compliant values
        should_be_compliant = result[compliance_col]
        non_compliant_mask = ~result[self.target_column].isin(self.allowed_values) & should_be_compliant

        if non_compliant_mask.any():
            # Replace with random allowed values
            replacement_values = np.random.choice(
                list(self.allowed_values),
                size=non_compliant_mask.sum()
            )
            result.loc[non_compliant_mask, self.target_column] = replacement_values

            self.logger.info(f"Replaced {non_compliant_mask.sum()} non-compliant values in {self.target_column}")

        # Clean up tracking column
        result = result.drop(columns=[compliance_col])

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if values are in the allowed set."""
        # Check if the required column exists
        if not self._has_column(data, self.target_column):
            self.logger.warning(f"Column {self.target_column} not found for allowed set validation")
            return pd.Series(True, index=data.index)

        return data[self.target_column].isin(self.allowed_values)

    def get_updated_metadata(self, metadata):
        """Update metadata to include the tracking column during transformation."""
        from copy import deepcopy

        # Deep copy to avoid modifying original
        updated_metadata = deepcopy(metadata)

        # For GroupExistsInSetConstraint: adds compliance tracking column during transform
        if hasattr(updated_metadata, 'tables') and len(updated_metadata.tables) > 0:
            table_name = list(updated_metadata.tables.keys())[0]
            columns = updated_metadata.tables[table_name].columns

            compliance_col = f"{self.target_column}_in_allowed_set"
            columns[compliance_col] = {'sdtype': 'boolean'}
            self.logger.debug(f"Added compliance tracking column: {compliance_col}")

        return updated_metadata


class GroupSumEqualsConstraint(BaseProgrammableConstraint):
    """Ensure sum of values within groups equals target values."""

    def __init__(self, groupby_columns: List[str], sum_columns: List[str],
                 target_column: str, tolerance: float = 1e-6):
        """Initialize group sum equals constraint.

        Args:
            groupby_columns: Columns to group by
            sum_columns: Columns to sum within each group
            target_column: Column containing target sum values
            tolerance: Tolerance for floating point comparison
        """
        all_columns = groupby_columns + sum_columns + [target_column]
        super().__init__(
            columns=all_columns,
            constraint_name="GROUP_SUM_EQUALS",
            groupby_columns=groupby_columns,
            sum_columns=sum_columns,
            target_column=target_column,
            tolerance=tolerance
        )
        self.groupby_columns = groupby_columns
        self.sum_columns = sum_columns
        self.target_column = target_column
        self.tolerance = tolerance

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing sum patterns within groups."""
        if not self.groupby_columns:
            self.sum_stats = {"avg_compliance": 1.0}
            return

        compliance_rates = []

        for group_key, group_data in data.groupby(self.groupby_columns):
            if len(group_data) == 0:
                continue

            # Calculate sum and compare to target
            actual_sum = group_data[self.sum_columns].sum().sum()
            target_sum = group_data[self.target_column].iloc[0]  # Assuming same target per group

            if not pd.isna(actual_sum) and not pd.isna(target_sum):
                within_tolerance = abs(actual_sum - target_sum) <= self.tolerance
                compliance_rates.append(1.0 if within_tolerance else 0.0)

        self.sum_stats = {
            "avg_compliance": np.mean(compliance_rates) if compliance_rates else 1.0,
            "groups_analyzed": len(compliance_rates)
        }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding sum tracking."""
        result = data.copy()

        if not self.groupby_columns:
            return result

        # Add group sum tracking
        group_sum_col = f"group_sum_{'-'.join(self.sum_columns)}"

        # Calculate actual sums per group
        group_sums = result.groupby(self.groupby_columns)[self.sum_columns].sum().sum(axis=1)
        result[group_sum_col] = result[self.groupby_columns].apply(
            lambda x: group_sums[tuple(x) if len(self.groupby_columns) > 1 else x.iloc[0]],
            axis=1
        )

        # Add difference from target
        diff_col = f"{group_sum_col}_diff"
        result[diff_col] = result[group_sum_col] - result[self.target_column]

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce sum equality by adjusting values proportionally."""
        result = data.copy()

        group_sum_col = f"group_sum_{'-'.join(self.sum_columns)}"
        diff_col = f"{group_sum_col}_diff"

        if group_sum_col not in result.columns:
            return result

        modifications = []

        # Process each group
        for group_key, group_data in result.groupby(self.groupby_columns):
            group_indices = group_data.index

            if len(group_indices) == 0:
                continue

            # Get target sum (should be same for all rows in group)
            target_sum = group_data[self.target_column].iloc[0]

            if pd.isna(target_sum):
                continue

            # Calculate current sum
            current_values = result.loc[group_indices, self.sum_columns]
            current_sum = current_values.sum().sum()

            if pd.isna(current_sum) or abs(current_sum - target_sum) <= self.tolerance:
                continue

            # Adjust values proportionally to match target
            if current_sum > 0:
                adjustment_factor = target_sum / current_sum

                for col in self.sum_columns:
                    original_values = result.loc[group_indices, col]
                    adjusted_values = original_values * adjustment_factor
                    result.loc[group_indices, col] = adjusted_values

                modifications.append(f"Group {group_key}: sum adjusted from {current_sum:.4f} to {target_sum:.4f}")

        # Clean up tracking columns
        if group_sum_col in result.columns:
            result = result.drop(columns=[group_sum_col])
        if diff_col in result.columns:
            result = result.drop(columns=[diff_col])

        if modifications:
            self.logger.info(f"Group sum adjustments: {modifications}")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if group sums match target values."""
        if not self.groupby_columns:
            return pd.Series(True, index=data.index)

        # Check if required columns exist
        all_required = self.groupby_columns + self.sum_columns + [self.target_column]
        missing_cols = [col for col in all_required if not self._has_column(data, col)]
        if missing_cols:
            self.logger.warning(f"Columns {missing_cols} not found for group sum validation")
            return pd.Series(True, index=data.index)

        result = pd.Series(True, index=data.index)

        for group_key, group_data in data.groupby(self.groupby_columns):
            group_indices = group_data.index

            if len(group_indices) == 0:
                continue

            # Calculate sum and compare to target
            actual_sum = group_data[self.sum_columns].sum().sum()
            target_sum = group_data[self.target_column].iloc[0]

            if not pd.isna(actual_sum) and not pd.isna(target_sum):
                within_tolerance = abs(actual_sum - target_sum) <= self.tolerance
                if not within_tolerance:
                    result.loc[group_indices] = False

        return result

    def get_updated_metadata(self, metadata):
        """Update metadata to include the tracking columns during transformation."""
        from copy import deepcopy

        # Deep copy to avoid modifying original
        updated_metadata = deepcopy(metadata)

        # For GroupSumEqualsConstraint: adds sum tracking columns during transform
        if hasattr(updated_metadata, 'tables') and len(updated_metadata.tables) > 0:
            table_name = list(updated_metadata.tables.keys())[0]
            columns = updated_metadata.tables[table_name].columns

            group_sum_col = f"group_sum_{'-'.join(self.sum_columns)}"
            diff_col = f"{group_sum_col}_diff"

            columns[group_sum_col] = {'sdtype': 'numerical'}
            columns[diff_col] = {'sdtype': 'numerical'}
            self.logger.debug(f"Added group sum tracking columns: {group_sum_col}, {diff_col}")

        return updated_metadata


class MonotonicWithinGroupConstraint(BaseProgrammableConstraint):
    """Ensure monotonic ordering within groups."""

    def __init__(self, groupby_columns: List[str], order_column: str,
                 direction: str = "ascending", strict: bool = False):
        """Initialize monotonic within group constraint.

        Args:
            groupby_columns: Columns to group by
            order_column: Column that should be monotonic within groups
            direction: "ascending" or "descending"
            strict: Use strict monotonicity (no equal consecutive values)
        """
        all_columns = groupby_columns + [order_column]
        super().__init__(
            columns=all_columns,
            constraint_name="MONOTONIC_WITHIN_GROUP",
            groupby_columns=groupby_columns,
            order_column=order_column,
            direction=direction,
            strict=strict
        )
        self.groupby_columns = groupby_columns
        self.order_column = order_column
        self.direction = direction
        self.strict = strict

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing monotonicity patterns."""
        if not self.groupby_columns:
            self.monotonicity_stats = {"compliance_rate": 1.0}
            return

        compliance_rates = []

        for group_key, group_data in data.groupby(self.groupby_columns):
            values = group_data[self.order_column].dropna()

            if len(values) <= 1:
                compliance_rates.append(1.0)
                continue

            # Check monotonicity
            if self.direction == "ascending":
                if self.strict:
                    is_monotonic = (values.diff().dropna() > 0).all()
                else:
                    is_monotonic = (values.diff().dropna() >= 0).all()
            else:  # descending
                if self.strict:
                    is_monotonic = (values.diff().dropna() < 0).all()
                else:
                    is_monotonic = (values.diff().dropna() <= 0).all()

            compliance_rates.append(1.0 if is_monotonic else 0.0)

        self.monotonicity_stats = {
            "compliance_rate": np.mean(compliance_rates) if compliance_rates else 1.0,
            "groups_analyzed": len(compliance_rates)
        }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding monotonicity tracking."""
        result = data.copy()

        if not self.groupby_columns:
            return result

        # Add monotonicity indicator
        monotonic_col = f"{self.order_column}_monotonic"
        result[monotonic_col] = True

        # Check each group and mark violations
        for group_key, group_data in result.groupby(self.groupby_columns):
            group_indices = group_data.index
            values = group_data[self.order_column]

            if len(values) <= 1:
                continue

            # Find violations
            if self.direction == "ascending":
                if self.strict:
                    violations = values.diff() <= 0
                else:
                    violations = values.diff() < 0
            else:  # descending
                if self.strict:
                    violations = values.diff() >= 0
                else:
                    violations = values.diff() > 0

            # Mark violating rows (skip first row as diff is NaN)
            violation_indices = group_indices[violations.fillna(False)]
            if len(violation_indices) > 0:
                result.loc[violation_indices, monotonic_col] = False

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce monotonicity by adjusting values."""
        result = data.copy()

        monotonic_col = f"{self.order_column}_monotonic"

        if monotonic_col not in result.columns:
            return result

        modifications = []

        # Process each group
        for group_key, group_data in result.groupby(self.groupby_columns):
            group_indices = group_data.index.tolist()
            should_be_monotonic = group_data[monotonic_col]

            if not should_be_monotonic.any() or len(group_indices) <= 1:
                continue

            # Sort indices to maintain group order
            group_indices.sort()
            values = result.loc[group_indices, self.order_column].copy()

            # Enforce monotonicity
            adjusted_values = values.copy()
            epsilon = 1e-6 if self.strict else 0

            for i in range(1, len(group_indices)):
                current_idx = group_indices[i]
                prev_idx = group_indices[i-1]

                if not should_be_monotonic.loc[current_idx]:
                    continue

                current_val = adjusted_values.loc[current_idx]
                prev_val = adjusted_values.loc[prev_idx]

                if pd.isna(current_val) or pd.isna(prev_val):
                    continue

                # Adjust value to maintain monotonicity
                if self.direction == "ascending":
                    if current_val <= prev_val:
                        new_val = prev_val + epsilon + (abs(prev_val) * 1e-6)
                        adjusted_values.loc[current_idx] = new_val
                        modifications.append(f"Group {group_key}[{i}]: {current_val} → {new_val}")
                else:  # descending
                    if current_val >= prev_val:
                        new_val = prev_val - epsilon - (abs(prev_val) * 1e-6)
                        adjusted_values.loc[current_idx] = new_val
                        modifications.append(f"Group {group_key}[{i}]: {current_val} → {new_val}")

            # Update the result
            result.loc[group_indices, self.order_column] = adjusted_values

        # Clean up tracking column
        result = result.drop(columns=[monotonic_col])

        if modifications:
            self.logger.info(f"Monotonicity adjustments: {len(modifications)} values changed")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if values are monotonic within groups."""
        if not self.groupby_columns:
            return pd.Series(True, index=data.index)

        # Check if required columns exist
        all_required = self.groupby_columns + [self.order_column]
        missing_cols = [col for col in all_required if not self._has_column(data, col)]
        if missing_cols:
            self.logger.warning(f"Columns {missing_cols} not found for monotonic validation")
            return pd.Series(True, index=data.index)

        result = pd.Series(True, index=data.index)

        for group_key, group_data in data.groupby(self.groupby_columns):
            group_indices = group_data.index
            values = group_data[self.order_column]

            if len(values) <= 1:
                continue

            # Check monotonicity
            if self.direction == "ascending":
                if self.strict:
                    violations = values.diff() <= 0
                else:
                    violations = values.diff() < 0
            else:  # descending
                if self.strict:
                    violations = values.diff() >= 0
                else:
                    violations = values.diff() > 0

            # Mark violating rows
            violation_mask = violations.fillna(False)
            if violation_mask.any():
                result.loc[group_indices[violation_mask]] = False

        return result

    def get_updated_metadata(self, metadata):
        """Update metadata to include the tracking column during transformation."""
        from copy import deepcopy

        # Deep copy to avoid modifying original
        updated_metadata = deepcopy(metadata)

        # For MonotonicWithinGroupConstraint: adds monotonic tracking column during transform
        if hasattr(updated_metadata, 'tables') and len(updated_metadata.tables) > 0:
            table_name = list(updated_metadata.tables.keys())[0]
            columns = updated_metadata.tables[table_name].columns

            monotonic_col = f"{self.order_column}_monotonic"
            columns[monotonic_col] = {'sdtype': 'boolean'}
            self.logger.debug(f"Added monotonic tracking column: {monotonic_col}")

        return updated_metadata


class LagRelationWithinGroupConstraint(BaseProgrammableConstraint):
    """Enforce relationships between lagged values within groups."""

    def __init__(self, groupby_columns: List[str], source_column: str,
                 target_column: str, lag: int = 1, relation: str = "equals",
                 tolerance: float = 1e-6):
        """Initialize lag relation constraint.

        Args:
            groupby_columns: Columns to group by
            source_column: Source column for lag relationship
            target_column: Target column that should relate to lagged source
            lag: Number of periods to lag (positive for backward lag)
            relation: Relationship type ("equals", "greater", "less", "ratio")
            tolerance: Tolerance for numeric comparisons
        """
        all_columns = groupby_columns + [source_column, target_column]
        super().__init__(
            columns=all_columns,
            constraint_name="LAG_RELATION_WITHIN_GROUP",
            groupby_columns=groupby_columns,
            source_column=source_column,
            target_column=target_column,
            lag=lag,
            relation=relation,
            tolerance=tolerance
        )
        self.groupby_columns = groupby_columns
        self.source_column = source_column
        self.target_column = target_column
        self.lag = lag
        self.relation = relation
        self.tolerance = tolerance

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing lag relationships."""
        if not self.groupby_columns:
            self.lag_stats = {"compliance_rate": 1.0}
            return

        compliance_rates = []

        for group_key, group_data in data.groupby(self.groupby_columns):
            if len(group_data) <= self.lag:
                compliance_rates.append(1.0)
                continue

            # Create lagged values
            source_values = group_data[self.source_column]
            target_values = group_data[self.target_column]
            lagged_source = source_values.shift(self.lag)

            # Check relationships (skip NaN values from lag)
            valid_mask = ~(lagged_source.isna() | target_values.isna())

            if not valid_mask.any():
                compliance_rates.append(1.0)
                continue

            lagged_vals = lagged_source[valid_mask]
            target_vals = target_values[valid_mask]

            # Evaluate relationship
            if self.relation == "equals":
                compliant = np.abs(target_vals - lagged_vals) <= self.tolerance
            elif self.relation == "greater":
                compliant = target_vals > (lagged_vals + self.tolerance)
            elif self.relation == "less":
                compliant = target_vals < (lagged_vals - self.tolerance)
            elif self.relation == "ratio":
                # Assume tolerance is the expected ratio
                compliant = np.abs(target_vals / lagged_vals - self.tolerance) <= 0.01
            else:
                compliant = pd.Series(True, index=target_vals.index)

            compliance_rate = compliant.mean() if len(compliant) > 0 else 1.0
            compliance_rates.append(compliance_rate)

        self.lag_stats = {
            "compliance_rate": np.mean(compliance_rates) if compliance_rates else 1.0,
            "groups_analyzed": len(compliance_rates)
        }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding lag relationship tracking."""
        result = data.copy()

        if not self.groupby_columns:
            return result

        # Add lag relationship indicator
        lag_col = f"{self.target_column}_lag_{self.relation}_{self.source_column}"
        result[lag_col] = True

        # Check each group for violations
        for group_key, group_data in result.groupby(self.groupby_columns):
            group_indices = group_data.index

            if len(group_indices) <= self.lag:
                continue

            source_values = group_data[self.source_column]
            target_values = group_data[self.target_column]
            lagged_source = source_values.shift(self.lag)

            # Find violations
            valid_mask = ~(lagged_source.isna() | target_values.isna())

            if not valid_mask.any():
                continue

            lagged_vals = lagged_source[valid_mask]
            target_vals = target_values[valid_mask]

            # Check relationship
            if self.relation == "equals":
                violations = np.abs(target_vals - lagged_vals) > self.tolerance
            elif self.relation == "greater":
                violations = target_vals <= (lagged_vals + self.tolerance)
            elif self.relation == "less":
                violations = target_vals >= (lagged_vals - self.tolerance)
            elif self.relation == "ratio":
                violations = np.abs(target_vals / lagged_vals - self.tolerance) > 0.01
            else:
                violations = pd.Series(False, index=target_vals.index)

            # Mark violating rows
            violating_indices = group_indices[valid_mask][violations]
            if len(violating_indices) > 0:
                result.loc[violating_indices, lag_col] = False

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce lag relationships by adjusting target values."""
        result = data.copy()

        lag_col = f"{self.target_column}_lag_{self.relation}_{self.source_column}"

        if lag_col not in result.columns:
            return result

        modifications = []

        # Process each group
        for group_key, group_data in result.groupby(self.groupby_columns):
            group_indices = group_data.index.tolist()
            group_indices.sort()  # Ensure proper order
            should_enforce = group_data[lag_col]

            if len(group_indices) <= self.lag:
                continue

            # Process rows that need enforcement
            for i, current_idx in enumerate(group_indices[self.lag:], start=self.lag):
                if not should_enforce.loc[current_idx]:
                    continue

                source_idx = group_indices[i - self.lag]
                source_val = result.at[source_idx, self.source_column]
                current_target = result.at[current_idx, self.target_column]

                if pd.isna(source_val) or pd.isna(current_target):
                    continue

                # Adjust target based on relationship
                if self.relation == "equals":
                    new_target = source_val
                elif self.relation == "greater":
                    new_target = source_val + self.tolerance + abs(source_val) * 1e-6
                elif self.relation == "less":
                    new_target = source_val - self.tolerance - abs(source_val) * 1e-6
                elif self.relation == "ratio":
                    new_target = source_val * self.tolerance
                else:
                    continue

                if new_target != current_target:
                    result.at[current_idx, self.target_column] = new_target
                    modifications.append(f"Group {group_key}, row {i}: {current_target} → {new_target}")

        # Clean up tracking column
        result = result.drop(columns=[lag_col])

        if modifications:
            self.logger.info(f"Lag relationship adjustments: {len(modifications)} values changed")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if lag relationships are satisfied."""
        if not self.groupby_columns:
            return pd.Series(True, index=data.index)

        # Check if required columns exist
        all_required = self.groupby_columns + [self.source_column, self.target_column]
        missing_cols = [col for col in all_required if not self._has_column(data, col)]
        if missing_cols:
            self.logger.warning(f"Columns {missing_cols} not found for lag relation validation")
            return pd.Series(True, index=data.index)

        result = pd.Series(True, index=data.index)

        for group_key, group_data in data.groupby(self.groupby_columns):
            group_indices = group_data.index

            if len(group_indices) <= self.lag:
                continue

            source_values = group_data[self.source_column]
            target_values = group_data[self.target_column]
            lagged_source = source_values.shift(self.lag)

            # Check relationships
            valid_mask = ~(lagged_source.isna() | target_values.isna())

            if not valid_mask.any():
                continue

            lagged_vals = lagged_source[valid_mask]
            target_vals = target_values[valid_mask]

            # Evaluate relationship
            if self.relation == "equals":
                violations = np.abs(target_vals - lagged_vals) > self.tolerance
            elif self.relation == "greater":
                violations = target_vals <= (lagged_vals + self.tolerance)
            elif self.relation == "less":
                violations = target_vals >= (lagged_vals - self.tolerance)
            elif self.relation == "ratio":
                violations = np.abs(target_vals / lagged_vals - self.tolerance) > 0.01
            else:
                violations = pd.Series(False, index=target_vals.index)

            # Mark violating rows
            violating_indices = group_indices[valid_mask][violations]
            if len(violating_indices) > 0:
                result.loc[violating_indices] = False

        return result

    def get_updated_metadata(self, metadata):
        """Update metadata to include the tracking column during transformation."""
        from copy import deepcopy

        # Deep copy to avoid modifying original
        updated_metadata = deepcopy(metadata)

        # For single-table constraints, handle Metadata object or dict
        if hasattr(updated_metadata, 'tables'):
            # It's a Metadata object
            tables = updated_metadata.tables
            table_name = list(tables.keys())[0]  # Single table
            columns = tables[table_name].columns
        else:
            # It's a dict
            if 'tables' in updated_metadata:
                table_name = list(updated_metadata['tables'].keys())[0]
                columns = updated_metadata['tables'][table_name]['columns']
            else:
                # Direct columns format
                columns = updated_metadata.get('columns', {})

        # Add the lag relationship tracking column (must match _transform method)
        lag_col = f"{self.target_column}_lag_{self.relation}_{self.source_column}"
        columns[lag_col] = {'sdtype': 'boolean'}

        return updated_metadata