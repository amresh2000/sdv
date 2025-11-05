"""Global and pattern constraint implementations for Phase 2."""

import logging
from typing import Dict, List, Any, Optional, Union, Tuple, Set
import pandas as pd
import numpy as np
from collections import Counter

from .programmable_constraints import BaseProgrammableConstraint


class GlobalProportionHardConstraint(BaseProgrammableConstraint):
    """Enforce hard proportions across the entire dataset."""

    def __init__(self, column: str, target_proportions: Dict[Any, float],
                 tolerance: float = 0.01, adjustment_strategy: str = "proportional"):
        """Initialize global proportion constraint.

        Args:
            column: Column to enforce proportions on
            target_proportions: Dictionary mapping values to their required proportions (0-1)
            tolerance: Acceptable deviation from target proportions
            adjustment_strategy: How to adjust ("proportional", "random", "systematic")
        """
        super().__init__(
            columns=[column],
            constraint_name="GLOBAL_PROPORTION_HARD",
            column=column,
            target_proportions=target_proportions,
            tolerance=tolerance,
            adjustment_strategy=adjustment_strategy
        )
        self.column = column
        self.target_proportions = target_proportions
        self.tolerance = tolerance
        self.adjustment_strategy = adjustment_strategy

        # Validate proportions sum to 1.0
        total_proportion = sum(target_proportions.values())
        if abs(total_proportion - 1.0) > 1e-6:
            raise ValueError(f"Target proportions must sum to 1.0, got {total_proportion}")

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing current proportions."""
        values = data[self.column].dropna()
        total_count = len(values)

        if total_count == 0:
            self.current_proportions = {}
            self.compliance_stats = {"overall_compliance": 1.0}
            return

        # Calculate current proportions
        value_counts = values.value_counts()
        self.current_proportions = {
            value: count / total_count
            for value, count in value_counts.items()
        }

        # Calculate compliance
        compliance_scores = []
        for value, target_prop in self.target_proportions.items():
            current_prop = self.current_proportions.get(value, 0.0)
            deviation = abs(current_prop - target_prop)
            compliance_scores.append(1.0 if deviation <= self.tolerance else 0.0)

        self.compliance_stats = {
            "overall_compliance": np.mean(compliance_scores) if compliance_scores else 1.0,
            "total_rows": total_count,
            "values_analyzed": len(self.target_proportions)
        }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding proportion tracking."""
        result = data.copy()

        # Add proportion compliance indicator
        compliance_col = f"{self.column}_proportion_compliant"
        result[compliance_col] = True

        # Calculate current proportions
        values = result[self.column].dropna()
        total_count = len(values)

        if total_count > 0:
            value_counts = values.value_counts()
            current_proportions = {
                value: count / total_count
                for value, count in value_counts.items()
            }

            # Check if overall proportions are compliant
            overall_compliant = True
            for value, target_prop in self.target_proportions.items():
                current_prop = current_proportions.get(value, 0.0)
                if abs(current_prop - target_prop) > self.tolerance:
                    overall_compliant = False
                    break

            # Mark all rows as non-compliant if global proportions are off
            if not overall_compliant:
                result[compliance_col] = False

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce proportions by adjusting value distribution."""
        result = data.copy()

        compliance_col = f"{self.column}_proportion_compliant"

        if compliance_col not in result.columns:
            return result

        # Only adjust if proportions are not compliant
        should_adjust = (result[compliance_col] == False).any()

        if not should_adjust:
            result = result.drop(columns=[compliance_col])
            return result

        modifications = []

        # Get current distribution
        values = result[self.column].dropna()
        total_count = len(values)

        if total_count == 0:
            result = result.drop(columns=[compliance_col])
            return result

        # Calculate target counts
        target_counts = {
            value: int(round(prop * total_count))
            for value, prop in self.target_proportions.items()
        }

        # Adjust for rounding errors
        total_target = sum(target_counts.values())
        if total_target != total_count:
            # Distribute the difference
            diff = total_count - total_target
            # Add/subtract from the largest target
            largest_value = max(target_counts.keys(), key=lambda x: target_counts[x])
            target_counts[largest_value] += diff

        # Current counts
        current_counts = result[self.column].value_counts().to_dict()

        # Adjust values based on strategy
        if self.adjustment_strategy == "proportional":
            result = self._adjust_proportional(result, current_counts, target_counts, modifications)
        elif self.adjustment_strategy == "random":
            result = self._adjust_random(result, current_counts, target_counts, modifications)
        elif self.adjustment_strategy == "systematic":
            result = self._adjust_systematic(result, current_counts, target_counts, modifications)

        # Clean up tracking column
        result = result.drop(columns=[compliance_col])

        if modifications:
            self.logger.info(f"Global proportion adjustments: {modifications}")

        return result

    def _adjust_proportional(self, data: pd.DataFrame, current_counts: Dict[Any, int],
                           target_counts: Dict[Any, int], modifications: List[str]) -> pd.DataFrame:
        """Adjust proportions using proportional sampling."""
        result = data.copy()

        # Identify which values need adjustment
        for target_value, target_count in target_counts.items():
            current_count = current_counts.get(target_value, 0)

            if current_count > target_count:
                # Need to reduce this value
                excess = current_count - target_count
                # Find rows with this value and change some of them
                value_indices = result[result[self.column] == target_value].index

                if len(value_indices) >= excess:
                    # Randomly select indices to change
                    change_indices = np.random.choice(value_indices, size=excess, replace=False)

                    # Find a target value that needs more instances
                    for other_value, other_target in target_counts.items():
                        other_current = current_counts.get(other_value, 0)
                        if other_current < other_target:
                            # Change some instances to this value
                            needed = min(excess, other_target - other_current)
                            for idx in change_indices[:needed]:
                                result.at[idx, self.column] = other_value
                            modifications.append(f"Changed {needed} instances from {target_value} to {other_value}")
                            excess -= needed
                            current_counts[target_value] -= needed
                            current_counts[other_value] = current_counts.get(other_value, 0) + needed
                            if excess == 0:
                                break

        return result

    def _adjust_random(self, data: pd.DataFrame, current_counts: Dict[Any, int],
                      target_counts: Dict[Any, int], modifications: List[str]) -> pd.DataFrame:
        """Adjust proportions using random reassignment."""
        result = data.copy()

        # Create a list of target values with correct frequencies
        target_distribution = []
        for value, count in target_counts.items():
            target_distribution.extend([value] * count)

        # Randomly shuffle the target distribution
        np.random.shuffle(target_distribution)

        # Assign values to rows with non-null values
        non_null_indices = result[result[self.column].notna()].index.tolist()

        if len(non_null_indices) == len(target_distribution):
            old_values = result.loc[non_null_indices, self.column].tolist()
            result.loc[non_null_indices, self.column] = target_distribution

            # Count changes
            changes = sum(1 for old, new in zip(old_values, target_distribution) if old != new)
            modifications.append(f"Randomly reassigned {changes} values to meet proportions")

        return result

    def _adjust_systematic(self, data: pd.DataFrame, current_counts: Dict[Any, int],
                          target_counts: Dict[Any, int], modifications: List[str]) -> pd.DataFrame:
        """Adjust proportions using systematic approach."""
        result = data.copy()

        # Sort values by how far they are from target
        value_deviations = []
        for value, target_count in target_counts.items():
            current_count = current_counts.get(value, 0)
            deviation = current_count - target_count
            value_deviations.append((value, deviation, target_count, current_count))

        # Sort by deviation (largest positive first)
        value_deviations.sort(key=lambda x: x[1], reverse=True)

        # Systematically move instances from over-represented to under-represented
        for i, (over_value, over_dev, over_target, over_current) in enumerate(value_deviations):
            if over_dev <= 0:
                break  # No more over-represented values

            # Find under-represented values
            for j, (under_value, under_dev, under_target, under_current) in enumerate(value_deviations):
                if under_dev >= 0:
                    continue  # Not under-represented

                # Move instances from over_value to under_value
                move_count = min(over_dev, -under_dev)

                if move_count > 0:
                    # Find indices to change
                    over_indices = result[result[self.column] == over_value].index
                    if len(over_indices) >= move_count:
                        change_indices = over_indices[:move_count]
                        for idx in change_indices:
                            result.at[idx, self.column] = under_value

                        modifications.append(f"Moved {move_count} instances from {over_value} to {under_value}")

                        # Update deviations
                        value_deviations[i] = (over_value, over_dev - move_count, over_target, over_current - move_count)
                        value_deviations[j] = (under_value, under_dev + move_count, under_target, under_current + move_count)

                        over_dev -= move_count
                        if over_dev <= 0:
                            break

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if global proportions are satisfied - this is a dataset-level constraint."""
        # Check if the required column exists
        if not self._has_column(data, self.column):
            self.logger.warning(f"Column {self.column} not found for proportion validation")
            return pd.Series(True, index=data.index)  # Can't validate, assume valid

        try:
            values = data[self.column].dropna()
            total_count = len(values)

            if total_count == 0:
                return pd.Series(True, index=data.index)

            # Calculate current proportions
            value_counts = values.value_counts()
            current_proportions = {
                value: count / total_count
                for value, count in value_counts.items()
            }

            # Check if proportions are within tolerance
            proportions_valid = True
            max_deviation = 0.0
            for value, target_prop in self.target_proportions.items():
                current_prop = current_proportions.get(value, 0.0)
                deviation = abs(current_prop - target_prop)
                max_deviation = max(max_deviation, deviation)
                if deviation > self.tolerance:
                    proportions_valid = False

            # For global constraints, all rows share the same validity
            # But we should be more forgiving for small samples
            if total_count < 100:  # For small samples, use relaxed tolerance
                relaxed_tolerance = max(self.tolerance, 2.0 / total_count)  # At least 2 rows tolerance
                proportions_valid = max_deviation <= relaxed_tolerance

            self.logger.debug(f"Global proportion validation: {proportions_valid}, max_deviation: {max_deviation:.3f}, tolerance: {self.tolerance}")

            return pd.Series(proportions_valid, index=data.index)
        except Exception as e:
            self.logger.warning(f"Global proportion validation failed: {e}")
            return pd.Series(True, index=data.index)  # Can't validate, assume valid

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

        # Add the compliance tracking column
        compliance_col = f"{self.column}_proportion_compliant"
        columns[compliance_col] = {'sdtype': 'boolean'}

        return updated_metadata


class CoverageRequiredConstraint(BaseProgrammableConstraint):
    """Ensure all required values appear in the dataset."""

    def __init__(self, column: str, required_values: List[Any],
                 min_occurrences: int = 1, coverage_percentage: float = 1.0):
        """Initialize coverage required constraint.

        Args:
            column: Column that must contain the required values
            required_values: List of values that must appear
            min_occurrences: Minimum number of occurrences per required value
            coverage_percentage: Percentage of required values that must be covered (0-1)
        """
        super().__init__(
            columns=[column],
            constraint_name="COVERAGE_REQUIRED",
            column=column,
            required_values=required_values,
            min_occurrences=min_occurrences,
            coverage_percentage=coverage_percentage
        )
        self.column = column
        self.required_values = set(required_values)
        self.min_occurrences = min_occurrences
        self.coverage_percentage = coverage_percentage

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing coverage patterns."""
        values = data[self.column].dropna()
        value_counts = values.value_counts()

        # Check coverage
        covered_values = set()
        coverage_stats = {}

        for req_value in self.required_values:
            count = value_counts.get(req_value, 0)
            coverage_stats[req_value] = count

            if count >= self.min_occurrences:
                covered_values.add(req_value)

        required_count = len(self.required_values)
        covered_count = len(covered_values)
        actual_coverage = covered_count / required_count if required_count > 0 else 1.0

        self.coverage_stats = {
            "required_values": required_count,
            "covered_values": covered_count,
            "actual_coverage": actual_coverage,
            "target_coverage": self.coverage_percentage,
            "missing_values": list(self.required_values - covered_values),
            "coverage_details": coverage_stats
        }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding coverage tracking."""
        result = data.copy()

        # Add coverage compliance indicator
        coverage_col = f"{self.column}_coverage_compliant"

        # Check current coverage
        values = result[self.column].dropna()
        value_counts = values.value_counts()

        covered_values = set()
        for req_value in self.required_values:
            count = value_counts.get(req_value, 0)
            if count >= self.min_occurrences:
                covered_values.add(req_value)

        required_count = len(self.required_values)
        covered_count = len(covered_values)
        actual_coverage = covered_count / required_count if required_count > 0 else 1.0

        # Mark compliance based on coverage
        is_compliant = actual_coverage >= self.coverage_percentage
        result[coverage_col] = is_compliant

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce coverage by adding missing values."""
        result = data.copy()

        coverage_col = f"{self.column}_coverage_compliant"

        if coverage_col not in result.columns:
            return result

        # Only adjust if coverage is not compliant
        should_adjust = (result[coverage_col] == False).any()

        if not should_adjust:
            result = result.drop(columns=[coverage_col])
            return result

        modifications = []

        # Analyze current coverage
        values = result[result[self.column].notna()][self.column]
        value_counts = values.value_counts()

        # Find missing or under-represented values
        missing_values = []
        for req_value in self.required_values:
            count = value_counts.get(req_value, 0)
            if count < self.min_occurrences:
                needed = self.min_occurrences - count
                missing_values.extend([req_value] * needed)

        if missing_values:
            # Find rows to modify (prefer null values first, then least important values)
            null_indices = result[result[self.column].isna()].index.tolist()

            # If we have null values, use them first
            modification_indices = null_indices[:len(missing_values)]

            # If we need more modifications, use existing values
            if len(modification_indices) < len(missing_values):
                remaining_needed = len(missing_values) - len(modification_indices)

                # Find values that are not required or are over-represented
                non_null_indices = result[result[self.column].notna()].index.tolist()

                # Prioritize values not in required set
                expendable_indices = []
                for idx in non_null_indices:
                    if result.at[idx, self.column] not in self.required_values:
                        expendable_indices.append(idx)

                # Add indices for over-represented required values
                for req_value in self.required_values:
                    count = value_counts.get(req_value, 0)
                    if count > self.min_occurrences:
                        excess = count - self.min_occurrences
                        value_indices = result[result[self.column] == req_value].index.tolist()
                        expendable_indices.extend(value_indices[:excess])

                # Take what we need
                modification_indices.extend(expendable_indices[:remaining_needed])

            # Apply modifications
            for i, idx in enumerate(modification_indices):
                if i < len(missing_values):
                    old_value = result.at[idx, self.column]
                    new_value = missing_values[i]
                    result.at[idx, self.column] = new_value
                    modifications.append(f"Row {idx}: {old_value} → {new_value}")

        # Clean up tracking column
        result = result.drop(columns=[coverage_col])

        if modifications:
            self.logger.info(f"Coverage adjustments: {modifications}")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if coverage requirements are satisfied."""
        # Check if the required column exists
        if not self._has_column(data, self.column):
            self.logger.warning(f"Column {self.column} not found for coverage validation")
            return pd.Series(True, index=data.index)

        values = data[self.column].dropna()
        value_counts = values.value_counts()

        # Check coverage
        covered_values = set()
        for req_value in self.required_values:
            count = value_counts.get(req_value, 0)
            if count >= self.min_occurrences:
                covered_values.add(req_value)

        required_count = len(self.required_values)
        covered_count = len(covered_values)
        actual_coverage = covered_count / required_count if required_count > 0 else 1.0

        # Coverage is a global property, so all rows have same validity
        is_valid = actual_coverage >= self.coverage_percentage
        return pd.Series(is_valid, index=data.index)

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

        # Add the coverage tracking column
        coverage_col = f"{self.column}_coverage_compliant"
        columns[coverage_col] = {'sdtype': 'boolean'}

        return updated_metadata


class FixedNullCombinationsConstraint(BaseProgrammableConstraint):
    """Preserve null patterns observed in training data."""

    def __init__(self, columns: List[str], allow_new_patterns: bool = False,
                 min_pattern_frequency: int = 1):
        """Initialize fixed null combinations constraint.

        Args:
            columns: Columns to analyze for null patterns
            allow_new_patterns: Whether to allow null patterns not seen in training
            min_pattern_frequency: Minimum times a pattern must appear to be preserved
        """
        super().__init__(
            columns=columns,
            constraint_name="FIXED_NULL_COMBINATIONS",
            pattern_columns=columns,
            allow_new_patterns=allow_new_patterns,
            min_pattern_frequency=min_pattern_frequency
        )
        self.pattern_columns = columns
        self.allow_new_patterns = allow_new_patterns
        self.min_pattern_frequency = min_pattern_frequency

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by learning null patterns from training data."""
        # Create null pattern signatures
        pattern_counts = {}

        for _, row in data.iterrows():
            # Create pattern tuple (True = null, False = not null)
            pattern = tuple(pd.isna(row[col]) for col in self.pattern_columns)
            pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1

        # Filter patterns by minimum frequency
        self.valid_patterns = {
            pattern: count
            for pattern, count in pattern_counts.items()
            if count >= self.min_pattern_frequency
        }

        # Calculate pattern statistics
        total_rows = len(data)
        self.pattern_stats = {
            "total_patterns": len(pattern_counts),
            "valid_patterns": len(self.valid_patterns),
            "total_rows": total_rows,
            "pattern_distribution": {
                str(pattern): count / total_rows
                for pattern, count in self.valid_patterns.items()
            }
        }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding pattern validation."""
        result = data.copy()

        # Add pattern compliance indicator
        pattern_col = "null_pattern_valid"
        result[pattern_col] = True

        # Check each row's pattern
        for idx, row in result.iterrows():
            pattern = tuple(pd.isna(row[col]) for col in self.pattern_columns)

            if not self.allow_new_patterns and pattern not in self.valid_patterns:
                result.at[idx, pattern_col] = False

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce null patterns by adjusting invalid patterns."""
        result = data.copy()

        pattern_col = "null_pattern_valid"

        if pattern_col not in result.columns:
            return result

        violations = result[result[pattern_col] == False]
        modifications = []

        if len(violations) > 0 and self.valid_patterns:
            # Get pattern probabilities for replacement
            total_pattern_count = sum(self.valid_patterns.values())
            pattern_probs = {
                pattern: count / total_pattern_count
                for pattern, count in self.valid_patterns.items()
            }

            # For each violating row, assign a valid pattern
            for idx in violations.index:
                # Choose a valid pattern based on probabilities
                patterns = list(pattern_probs.keys())
                probabilities = list(pattern_probs.values())

                chosen_pattern = np.random.choice(
                    len(patterns),
                    p=probabilities
                )
                target_pattern = patterns[chosen_pattern]

                # Apply the pattern (True = set to null, False = keep value)
                changes = []
                for i, col in enumerate(self.pattern_columns):
                    should_be_null = target_pattern[i]
                    current_is_null = pd.isna(result.at[idx, col])

                    if should_be_null and not current_is_null:
                        # Set to null
                        result.at[idx, col] = np.nan
                        changes.append(f"{col}→null")
                    elif not should_be_null and current_is_null:
                        # Need to set a non-null value
                        # Use a common value from the column
                        non_null_values = data[col].dropna()
                        if len(non_null_values) > 0:
                            replacement = non_null_values.mode().iloc[0] if len(non_null_values.mode()) > 0 else non_null_values.iloc[0]
                            result.at[idx, col] = replacement
                            changes.append(f"{col}→{replacement}")

                if changes:
                    modifications.append(f"Row {idx}: {', '.join(changes)}")

        # Clean up tracking column
        result = result.drop(columns=[pattern_col])

        if modifications:
            self.logger.info(f"Null pattern adjustments: {modifications}")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if null patterns are valid."""
        # Check if required columns exist
        missing_cols = [col for col in self.pattern_columns if not self._has_column(data, col)]
        if missing_cols:
            self.logger.warning(f"Columns {missing_cols} not found for null pattern validation")
            return pd.Series(True, index=data.index)

        result = pd.Series(True, index=data.index)

        if not self.allow_new_patterns:
            for idx, row in data.iterrows():
                pattern = tuple(pd.isna(row[col]) for col in self.pattern_columns)
                if pattern not in self.valid_patterns:
                    result.at[idx] = False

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

        # Add the null pattern tracking column
        pattern_col = "null_pattern_valid"
        columns[pattern_col] = {'sdtype': 'boolean'}

        return updated_metadata


class DuplicatePolicyConstraint(BaseProgrammableConstraint):
    """Advanced duplicate handling with configurable policies."""

    def __init__(self, columns: List[str], policy: str = "remove",
                 keep: str = "first", similarity_threshold: float = 1.0,
                 id_columns: Optional[List[str]] = None):
        """Initialize duplicate policy constraint.

        Args:
            columns: Columns to check for duplicates
            policy: How to handle duplicates ("remove", "keep", "modify")
            keep: Which duplicate to keep ("first", "last", "random")
            similarity_threshold: Threshold for considering rows duplicates (0-1)
            id_columns: Columns to regenerate for duplicate rows
        """
        all_columns = columns + (id_columns or [])
        super().__init__(
            columns=all_columns,
            constraint_name="DUPLICATE_POLICY",
            duplicate_columns=columns,
            policy=policy,
            keep=keep,
            similarity_threshold=similarity_threshold,
            id_columns=id_columns or []
        )
        self.duplicate_columns = columns
        self.policy = policy
        self.keep = keep
        self.similarity_threshold = similarity_threshold
        self.id_columns = id_columns or []

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing duplicate patterns."""
        # Find exact duplicates
        duplicates = data.duplicated(subset=self.duplicate_columns, keep=False)
        duplicate_count = duplicates.sum()

        # Group duplicates
        duplicate_groups = []
        if duplicate_count > 0:
            duplicate_data = data[duplicates]
            for _, group in duplicate_data.groupby(self.duplicate_columns):
                if len(group) > 1:
                    duplicate_groups.append(group.index.tolist())

        self.duplicate_stats = {
            "total_rows": len(data),
            "duplicate_rows": duplicate_count,
            "duplicate_groups": len(duplicate_groups),
            "duplicate_rate": duplicate_count / len(data) if len(data) > 0 else 0.0,
            "largest_group_size": max(len(group) for group in duplicate_groups) if duplicate_groups else 0
        }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding duplicate tracking."""
        result = data.copy()

        # Add duplicate indicators
        is_duplicate_col = "is_duplicate"
        duplicate_group_col = "duplicate_group_id"

        result[is_duplicate_col] = result.duplicated(subset=self.duplicate_columns, keep=False)
        result[duplicate_group_col] = -1

        # Assign group IDs to duplicates
        group_id = 0
        for _, group in result.groupby(self.duplicate_columns):
            if len(group) > 1:  # Only for actual duplicate groups
                result.loc[group.index, duplicate_group_col] = group_id
                group_id += 1

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce duplicate policy."""
        result = data.copy()

        is_duplicate_col = "is_duplicate"
        duplicate_group_col = "duplicate_group_id"

        if is_duplicate_col not in result.columns:
            return result

        modifications = []

        # Process duplicate groups
        duplicate_groups = result[result[duplicate_group_col] >= 0].groupby(duplicate_group_col)

        for group_id, group_data in duplicate_groups:
            group_indices = group_data.index.tolist()

            if len(group_indices) <= 1:
                continue

            if self.policy == "remove":
                # Remove duplicates based on keep strategy
                if self.keep == "first":
                    keep_indices = [group_indices[0]]
                elif self.keep == "last":
                    keep_indices = [group_indices[-1]]
                elif self.keep == "random":
                    keep_indices = [np.random.choice(group_indices)]
                else:
                    keep_indices = [group_indices[0]]  # Default to first

                remove_indices = [idx for idx in group_indices if idx not in keep_indices]
                result = result.drop(remove_indices)
                modifications.append(f"Removed {len(remove_indices)} duplicates from group {group_id}")

            elif self.policy == "modify":
                # Modify duplicates to make them unique
                if self.id_columns:
                    # Regenerate ID columns for duplicates (keep first unchanged)
                    for i, idx in enumerate(group_indices[1:], 1):
                        for id_col in self.id_columns:
                            if id_col in result.columns:
                                # Generate new ID
                                base_id = result.at[group_indices[0], id_col]
                                if pd.notna(base_id):
                                    new_id = f"{base_id}_dup_{i}"
                                    result.at[idx, id_col] = new_id
                                    modifications.append(f"Row {idx}: regenerated {id_col} to {new_id}")

                # Add small noise to numeric columns to break ties
                for col in self.duplicate_columns:
                    if col not in self.id_columns and result[col].dtype in ['int64', 'float64']:
                        for i, idx in enumerate(group_indices[1:], 1):
                            original_value = result.at[idx, col]
                            if pd.notna(original_value):
                                # Add small noise
                                noise = original_value * 1e-10 * i
                                result.at[idx, col] = original_value + noise
                                modifications.append(f"Row {idx}: added noise to {col}")

            # For "keep" policy, do nothing (keep all duplicates)

        # Clean up tracking columns
        for col in [is_duplicate_col, duplicate_group_col]:
            if col in result.columns:
                result = result.drop(columns=[col])

        if modifications:
            self.logger.info(f"Duplicate policy enforcement: {modifications}")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if duplicate policy is satisfied."""
        # Check if required columns exist
        missing_cols = [col for col in self.duplicate_columns if not self._has_column(data, col)]
        if missing_cols:
            self.logger.warning(f"Columns {missing_cols} not found for duplicate policy validation")
            return pd.Series(True, index=data.index)

        if self.policy == "keep":
            # All rows are valid if we keep duplicates
            return pd.Series(True, index=data.index)

        elif self.policy == "remove":
            # Only non-duplicates are valid
            return ~data.duplicated(subset=self.duplicate_columns, keep=self.keep)

        elif self.policy == "modify":
            # Rows are valid if they're unique after considering modifications
            # For this validation, we assume modifications haven't been applied yet
            # So we check if there are duplicates that would need modification
            duplicates = data.duplicated(subset=self.duplicate_columns, keep=False)
            return ~duplicates

        else:
            return pd.Series(True, index=data.index)

    def get_updated_metadata(self, metadata):
        """Update metadata to include the tracking columns during transformation."""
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

        # Add the duplicate tracking columns
        columns["is_duplicate"] = {'sdtype': 'boolean'}
        columns["duplicate_group_id"] = {'sdtype': 'numerical'}

        return updated_metadata