"""Advanced group constraint implementations for Phase 2."""

import logging
import uuid
from typing import Dict, List, Any, Optional, Union, Tuple
import pandas as pd
import numpy as np

from .programmable_constraints import BaseProgrammableConstraint


class GroupCardinalityConstraint(BaseProgrammableConstraint):
    """Enforce specific group cardinalities with ID regeneration."""

    def __init__(self, groupby_columns: List[str], cardinality: int,
                 id_column: Optional[str] = None, id_template: str = "{group}-{seq:04d}"):
        """Initialize group cardinality constraint.

        Args:
            groupby_columns: Columns to group by
            cardinality: Required number of rows per group
            id_column: Column containing IDs to regenerate (optional)
            id_template: Template for generating new IDs
        """
        all_columns = groupby_columns + ([id_column] if id_column else [])
        super().__init__(
            columns=all_columns,
            constraint_name="GROUP_CARDINALITY",
            groupby_columns=groupby_columns,
            cardinality=cardinality,
            id_column=id_column,
            id_template=id_template
        )
        self.groupby_columns = groupby_columns
        self.cardinality = cardinality
        self.id_column = id_column
        self.id_template = id_template

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing existing group patterns."""
        if not self.groupby_columns:
            self.group_stats = {"total_groups": 0, "avg_cardinality": 0}
            return

        # Analyze group cardinalities
        group_sizes = data.groupby(self.groupby_columns).size()
        self.group_stats = {
            "total_groups": len(group_sizes),
            "avg_cardinality": group_sizes.mean(),
            "cardinality_distribution": group_sizes.value_counts().to_dict()
        }

        # Store group patterns for ID generation
        if self.id_column:
            self.group_patterns = {}
            for group_key, group_data in data.groupby(self.groupby_columns):
                if isinstance(group_key, tuple):
                    group_str = "-".join(str(x) for x in group_key)
                else:
                    group_str = str(group_key)

                self.group_patterns[group_key] = {
                    "group_str": group_str,
                    "original_ids": group_data[self.id_column].tolist(),
                    "size": len(group_data)
                }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by encoding group information."""
        result = data.copy()

        if not self.groupby_columns:
            return result

        # Add group cardinality tracking column
        cardinality_col = f"{'-'.join(self.groupby_columns)}_cardinality"
        group_sizes = result.groupby(self.groupby_columns).size()
        result[cardinality_col] = result[self.groupby_columns].apply(
            lambda x: group_sizes[tuple(x) if len(self.groupby_columns) > 1 else x.iloc[0]],
            axis=1
        )

        # Add cardinality deviation indicator
        deviation_col = f"{cardinality_col}_deviation"
        result[deviation_col] = result[cardinality_col] - self.cardinality

        self.logger.debug(f"Added group cardinality tracking columns")
        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce group cardinality by trimming/duplicating rows."""
        result = data.copy()

        cardinality_col = f"{'-'.join(self.groupby_columns)}_cardinality"
        deviation_col = f"{cardinality_col}_deviation"

        if cardinality_col not in result.columns or not self.groupby_columns:
            return result

        modifications = []

        # Process each group
        for group_key, group_data in result.groupby(self.groupby_columns):
            current_size = len(group_data)

            if current_size == self.cardinality:
                continue  # Group already has correct cardinality

            elif current_size > self.cardinality:
                # Trim excess rows (keep first N)
                keep_indices = group_data.index[:self.cardinality]
                drop_indices = group_data.index[self.cardinality:]
                result = result.drop(drop_indices)
                modifications.append(f"Trimmed group {group_key}: {current_size} → {self.cardinality}")

            else:
                # Duplicate rows to reach cardinality
                needed = self.cardinality - current_size

                # Select rows to duplicate (cycle through existing rows)
                duplicate_indices = np.tile(group_data.index, (needed // current_size) + 1)[:needed]

                # Create duplicated rows
                duplicated_rows = result.loc[duplicate_indices].copy()

                # Regenerate IDs if needed
                if self.id_column and self.id_column in duplicated_rows.columns:
                    if isinstance(group_key, tuple):
                        group_str = "-".join(str(x) for x in group_key)
                    else:
                        group_str = str(group_key)

                    # Generate new IDs for duplicated rows
                    for i, idx in enumerate(duplicated_rows.index):
                        new_id = self.id_template.format(
                            group=group_str,
                            seq=current_size + i + 1,
                            uuid=str(uuid.uuid4())[:8]
                        )
                        duplicated_rows.at[idx, self.id_column] = new_id

                # Add duplicated rows to result
                result = pd.concat([result, duplicated_rows], ignore_index=True)
                modifications.append(f"Expanded group {group_key}: {current_size} → {self.cardinality}")

        # Clean up tracking columns
        if cardinality_col in result.columns:
            result = result.drop(columns=[cardinality_col])
        if deviation_col in result.columns:
            result = result.drop(columns=[deviation_col])

        if modifications:
            self.logger.info(f"Group cardinality modifications: {modifications}")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if all groups have the required cardinality."""
        if not self.groupby_columns:
            return pd.Series(True, index=data.index)

        group_sizes = data.groupby(self.groupby_columns).size()

        # Map group sizes back to individual rows
        return data[self.groupby_columns].apply(
            lambda x: group_sizes[tuple(x) if len(self.groupby_columns) > 1 else x.iloc[0]] == self.cardinality,
            axis=1
        )


class GroupDistinctConstraint(BaseProgrammableConstraint):
    """Ensure distinct values within groups for specified columns."""

    def __init__(self, groupby_columns: List[str], distinct_columns: List[str]):
        """Initialize group distinct constraint.

        Args:
            groupby_columns: Columns to group by
            distinct_columns: Columns that must have distinct values within each group
        """
        all_columns = groupby_columns + distinct_columns
        super().__init__(
            columns=all_columns,
            constraint_name="GROUP_DISTINCT",
            groupby_columns=groupby_columns,
            distinct_columns=distinct_columns
        )
        self.groupby_columns = groupby_columns
        self.distinct_columns = distinct_columns

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing distinctness patterns within groups."""
        if not self.groupby_columns or not self.distinct_columns:
            self.distinctness_stats = {}
            return

        self.distinctness_stats = {}

        for col in self.distinct_columns:
            # Check distinctness within groups
            group_distinctness = []
            for group_key, group_data in data.groupby(self.groupby_columns):
                values = group_data[col].dropna()
                if len(values) > 0:
                    distinctness_ratio = len(values.unique()) / len(values)
                    group_distinctness.append(distinctness_ratio)

            self.distinctness_stats[col] = {
                "avg_distinctness": np.mean(group_distinctness) if group_distinctness else 1.0,
                "min_distinctness": np.min(group_distinctness) if group_distinctness else 1.0,
                "groups_with_duplicates": sum(1 for d in group_distinctness if d < 1.0)
            }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding distinctness tracking."""
        result = data.copy()

        if not self.groupby_columns or not self.distinct_columns:
            return result

        # Add distinctness indicators for each column
        for col in self.distinct_columns:
            distinct_col = f"{col}_group_distinct"
            result[distinct_col] = True

            # Mark rows with duplicates within groups
            for group_key, group_data in result.groupby(self.groupby_columns):
                group_indices = group_data.index
                values = group_data[col]

                # Find duplicated values
                duplicated_mask = values.duplicated(keep='first')
                if duplicated_mask.any():
                    result.loc[group_indices[duplicated_mask], distinct_col] = False

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce distinctness by modifying duplicate values."""
        result = data.copy()

        modifications = []

        for col in self.distinct_columns:
            distinct_col = f"{col}_group_distinct"

            if distinct_col not in result.columns:
                continue

            # Process each group
            for group_key, group_data in result.groupby(self.groupby_columns):
                group_indices = group_data.index
                should_be_distinct = group_data[distinct_col]

                # Only process rows that should be distinct
                distinct_indices = group_indices[should_be_distinct]
                if len(distinct_indices) <= 1:
                    continue

                values = result.loc[distinct_indices, col]

                # Find and fix duplicates
                seen_values = set()
                for idx in distinct_indices:
                    original_value = result.at[idx, col]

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

                        result.at[idx, col] = new_value
                        modifications.append(f"Group {group_key}, {col}: {original_value} → {new_value}")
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
        if not self.groupby_columns or not self.distinct_columns:
            return pd.Series(True, index=data.index)

        result = pd.Series(True, index=data.index)

        for col in self.distinct_columns:
            for group_key, group_data in data.groupby(self.groupby_columns):
                group_indices = group_data.index
                values = group_data[col].dropna()

                if len(values) > 0:
                    # Check if all values in group are distinct
                    has_duplicates = values.duplicated().any()
                    if has_duplicates:
                        result.loc[group_indices] = False

        return result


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
        return data[self.target_column].isin(self.allowed_values)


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