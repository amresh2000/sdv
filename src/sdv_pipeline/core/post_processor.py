"""10-stage post-processing engine for constraint enforcement."""

from typing import Dict, List, Any, Tuple, Optional
import pandas as pd
import numpy as np

from .compiler import EnforcementAction
from .logging_config import get_logger, BankingLogEvents, log_banking_event


class ConstraintEnforcer:
    """Individual constraint enforcement methods."""

    def __init__(self, seed: int = 42):
        """Initialize enforcer.

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        self.logger = get_logger(__name__)
        np.random.seed(seed)

    def enforce_inequality(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce INEQUALITY constraint with epsilon nudging (vectorized).

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        low_col = params["low"]
        high_col = params["high"]
        strict = params.get("strict", False)

        if low_col not in df.columns or high_col not in df.columns:
            return df, {"repaired": 0, "error": f"Missing columns: {low_col} or {high_col}"}

        result = df.copy()
        epsilon = 1e-6

        # Vectorized approach
        low_vals = result[low_col]
        high_vals = result[high_col]

        # Identify violations (vectorized)
        valid_mask = ~(low_vals.isna() | high_vals.isna())

        if strict:
            violation_mask = valid_mask & (low_vals >= high_vals)
        else:
            violation_mask = valid_mask & (low_vals > high_vals)

        repairs = violation_mask.sum()

        if repairs > 0:
            # Vectorized repair
            violating_low = low_vals[violation_mask]
            violating_high = high_vals[violation_mask]

            if strict:
                # Ensure low < high
                mid_vals = (violating_low + violating_high) / 2
                result.loc[violation_mask, low_col] = mid_vals - epsilon
                result.loc[violation_mask, high_col] = mid_vals + epsilon
            else:
                # Ensure low <= high
                mid_vals = (violating_low + violating_high) / 2
                result.loc[violation_mask, low_col] = mid_vals
                result.loc[violation_mask, high_col] = mid_vals

        return result, {"repaired": repairs}

    def enforce_fixed_increments(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce FIXED_INCREMENTS constraint (vectorized).

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        column = params["column"]
        increment = params["increment"]

        if column not in df.columns:
            return df, {"repaired": 0, "error": f"Missing column: {column}"}

        result = df.copy()
        values = result[column]

        # Vectorized approach - only process non-null values
        valid_mask = values.notna()
        valid_values = values[valid_mask]

        # Round to nearest increment (vectorized)
        rounded_values = (valid_values / increment).round() * increment

        # Identify repairs needed (vectorized)
        repair_mask = (valid_values - rounded_values).abs() > 1e-10
        repairs = repair_mask.sum()

        # Apply repairs (vectorized)
        if repairs > 0:
            result.loc[valid_mask, column] = rounded_values

        return result, {"repaired": repairs}

    def enforce_one_hot_encoding(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce ONE_HOT_ENCODING constraint (vectorized).

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        columns = params["columns"]
        exactly_one = params.get("exactly_one", True)

        # Check if columns exist
        existing_cols = [col for col in columns if col in df.columns]
        if not existing_cols:
            return df, {"repaired": 0, "error": f"No columns found: {columns}"}

        result = df.copy()

        # Convert NaN to 0 and ensure integer values (vectorized)
        for col in existing_cols:
            result[col] = result[col].fillna(0).astype(int)

        # Calculate active count per row (vectorized)
        active_counts = result[existing_cols].sum(axis=1)

        if exactly_one:
            # Find rows that don't have exactly one active column
            violation_mask = active_counts != 1
            repairs = violation_mask.sum()

            if repairs > 0:
                # For violating rows, set random column to 1, others to 0
                violating_indices = result.index[violation_mask]
                for idx in violating_indices:
                    chosen_col_idx = np.random.randint(0, len(existing_cols))
                    for i, col in enumerate(existing_cols):
                        result.at[idx, col] = 1 if i == chosen_col_idx else 0
        else:
            # At least one should be active
            violation_mask = active_counts == 0
            repairs = violation_mask.sum()

            if repairs > 0:
                # Set first column to 1 for violating rows
                result.loc[violation_mask, existing_cols[0]] = 1

        return result, {"repaired": repairs}

    def enforce_sign_constraint(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce SIGN_CONSTRAINT (vectorized).

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        column = params["column"]
        sign = params["sign"]

        if column not in df.columns:
            return df, {"repaired": 0, "error": f"Missing column: {column}"}

        result = df.copy()
        values = result[column]

        # Only process non-null values
        valid_mask = values.notna()
        valid_values = values[valid_mask]

        repairs = 0

        if sign == "nonneg":
            # Non-negative: convert negative values to positive
            violation_mask = valid_values < 0
            repairs = violation_mask.sum()
            if repairs > 0:
                result.loc[valid_mask & (values < 0), column] = values[valid_mask & (values < 0)].abs()

        elif sign == "nonpos":
            # Non-positive: convert positive values to negative
            violation_mask = valid_values > 0
            repairs = violation_mask.sum()
            if repairs > 0:
                result.loc[valid_mask & (values > 0), column] = -values[valid_mask & (values > 0)].abs()

        elif sign == "pos":
            # Positive: convert non-positive values to positive
            violation_mask = valid_values <= 0
            repairs = violation_mask.sum()
            if repairs > 0:
                # For zero values, set to 1; for negative values, take absolute value
                zero_mask = valid_mask & (values == 0)
                neg_mask = valid_mask & (values < 0)

                result.loc[zero_mask, column] = 1
                result.loc[neg_mask, column] = values[neg_mask].abs()

        return result, {"repaired": repairs}

    def enforce_group_cardinality(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce GROUP_CARDINALITY constraint by adjusting group sizes.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        groupby_columns = params.get("groupby_columns", [])
        cardinality = params.get("cardinality", 2)

        if not groupby_columns:
            return df, {"repaired": 0, "error": "No groupby columns specified"}

        # Convert single column to list if needed
        if isinstance(groupby_columns, str):
            groupby_columns = [groupby_columns]

        # Check if all groupby columns exist
        missing_cols = [col for col in groupby_columns if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy().reset_index(drop=True)  # Reset index to avoid issues
        modifications = []
        rows_to_add = []

        # First pass: collect all groups and their modifications
        groups_to_trim = []

        for group_key, group_data in result.groupby(groupby_columns):
            current_size = len(group_data)

            if current_size == cardinality:
                continue  # Group already has correct cardinality

            elif current_size > cardinality:
                # Mark for trimming (keep first N)
                drop_indices = group_data.index[cardinality:]
                groups_to_trim.extend(drop_indices.tolist())
                modifications.append(f"Trimmed group {group_key}: {current_size} → {cardinality}")

            else:
                # Duplicate rows to reach cardinality
                needed = cardinality - current_size

                # Select rows to duplicate (cycle through existing rows)
                import numpy as np
                group_indices = group_data.index.tolist()
                duplicate_indices = (group_indices * ((needed // current_size) + 1))[:needed]

                # Create duplicated rows
                for idx in duplicate_indices:
                    new_row = result.iloc[idx].copy()
                    rows_to_add.append(new_row)

                modifications.append(f"Expanded group {group_key}: {current_size} → {cardinality}")

        # Apply modifications
        # First, remove excess rows
        if groups_to_trim:
            result = result.drop(groups_to_trim).reset_index(drop=True)

        # Then, add duplicated rows
        if rows_to_add:
            new_rows_df = pd.DataFrame(rows_to_add)
            result = pd.concat([result, new_rows_df], ignore_index=True)

        repairs = len(modifications)
        if repairs > 0:
            self.logger.info(f"Group cardinality repairs: {modifications}")

        return result, {"repaired": repairs, "modifications": modifications}

    def enforce_group_same_values(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce GROUP_SAME_VALUES constraint by making values identical within groups.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        groupby_columns = params.get("groupby_columns", [])
        target_columns = params.get("target_columns", [])

        if not groupby_columns:
            return df, {"repaired": 0, "error": "No groupby columns specified"}

        if not target_columns:
            return df, {"repaired": 0, "error": "No target columns specified"}

        # Convert single column to list if needed
        if isinstance(groupby_columns, str):
            groupby_columns = [groupby_columns]
        if isinstance(target_columns, str):
            target_columns = [target_columns]

        # Check if all columns exist
        missing_cols = [col for col in (groupby_columns + target_columns) if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        modifications = []

        # Process each group
        for group_key, group_data in result.groupby(groupby_columns):
            group_indices = group_data.index

            # For each target column, set all values in the group to the first value
            for col in target_columns:
                unique_values = group_data[col].unique()

                # If values are already the same, skip
                if len(unique_values) <= 1:
                    continue

                # Set all values in the group to the first row's value
                first_value = group_data[col].iloc[0]
                result.loc[group_indices, col] = first_value

                modifications.append(f"Group {group_key}, {col}: standardized to '{first_value}' ({len(unique_values)} unique → 1)")

        repairs = len(modifications)
        if repairs > 0:
            self.logger.info(f"Group same values repairs: {modifications}")

        return result, {"repaired": repairs, "modifications": modifications}

    def enforce_value_in_set(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce VALUE_IN_SET constraint by replacing invalid values with random valid ones.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        column = params.get("column")
        value_set = params.get("value_set", [])

        if not column:
            return df, {"repaired": 0, "error": "No column specified"}

        if column not in df.columns:
            return df, {"repaired": 0, "error": f"Missing column: {column}"}

        if not value_set:
            return df, {"repaired": 0, "error": "No value_set specified"}

        result = df.copy()
        values = result[column]

        # Vectorized approach - identify violations
        valid_mask = values.isin(value_set)
        violation_mask = ~valid_mask

        # Handle NaN values - they're violations unless None is in value_set
        if values.isna().any():
            nan_mask = values.isna()
            if None in value_set or pd.isna(value_set).any():
                # NaN is allowed, don't count as violation
                violation_mask = violation_mask & ~nan_mask
            else:
                # NaN is not allowed, include in violations
                violation_mask = violation_mask | nan_mask

        repairs = violation_mask.sum()

        if repairs > 0:
            # Vectorized replacement with random valid values
            num_violations = repairs
            # Remove None/NaN from value_set for replacement
            clean_value_set = [v for v in value_set if v is not None and not pd.isna(v)]

            if clean_value_set:
                # Generate random replacements (deterministic based on seed)
                np.random.seed(self.seed)
                replacement_values = np.random.choice(clean_value_set, size=num_violations, replace=True)
                result.loc[violation_mask, column] = replacement_values
            else:
                # If only None/NaN is valid, replace with None
                result.loc[violation_mask, column] = None

        return result, {"repaired": repairs}

    def enforce_regex_match(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce REGEX_MATCH constraint by applying regex pattern validation.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        column = params.get("column")
        pattern = params.get("pattern")
        replacement_strategy = params.get("replacement_strategy", "remove_invalid")

        if not column:
            return df, {"repaired": 0, "error": "No column specified"}

        if column not in df.columns:
            return df, {"repaired": 0, "error": f"Missing column: {column}"}

        if not pattern:
            return df, {"repaired": 0, "error": "No pattern specified"}

        import re
        try:
            regex = re.compile(pattern)
        except re.error as e:
            return df, {"repaired": 0, "error": f"Invalid regex pattern: {e}"}

        result = df.copy()
        values = result[column].astype(str)

        # Vectorized approach - identify violations
        valid_mask = values.str.match(pattern, na=False)
        violation_mask = ~valid_mask

        repairs = violation_mask.sum()

        if repairs > 0:
            if replacement_strategy == "remove_invalid":
                # Try to extract matching parts, fall back to generating valid values
                extracted = values[violation_mask].str.extract(f'({pattern})')[0]

                # For rows where extraction fails (NaN), generate valid replacement values
                nan_mask = extracted.isna()
                if nan_mask.any():
                    # Use existing valid values as templates for replacement
                    valid_values = result[~violation_mask][column].dropna()
                    if not valid_values.empty:
                        np.random.seed(self.seed)
                        replacement_count = nan_mask.sum()
                        replacements = np.random.choice(valid_values, size=replacement_count, replace=True)
                        extracted[nan_mask] = replacements
                    else:
                        # No valid values to use as template, set to a default
                        extracted[nan_mask] = params.get("default_value", "")

                result.loc[violation_mask, column] = extracted
            elif replacement_strategy == "set_null":
                # Set invalid values to null
                result.loc[violation_mask, column] = None
            elif replacement_strategy == "set_default":
                # Set to a default value if provided
                default_value = params.get("default_value", "")
                result.loc[violation_mask, column] = default_value

        return result, {"repaired": repairs}

    def enforce_group_distinct(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce GROUP_DISTINCT constraint ensuring distinct values within groups.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        groupby_columns = params.get("groupby_columns", [])
        # Handle both target_column (single) and target_columns (array) parameter names
        target_column = params.get("target_column")
        if not target_column:
            target_columns = params.get("target_columns", [])
            target_column = target_columns[0] if target_columns else None

        if not groupby_columns:
            return df, {"repaired": 0, "error": "No groupby columns specified"}

        if not target_column:
            return df, {"repaired": 0, "error": "No target column specified"}

        # Convert single column to list if needed
        if isinstance(groupby_columns, str):
            groupby_columns = [groupby_columns]

        # Check if all columns exist
        missing_cols = [col for col in (groupby_columns + [target_column]) if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        total_repairs = 0

        # Process each group
        for group_key, group_data in result.groupby(groupby_columns):
            group_indices = group_data.index
            target_values = group_data[target_column]

            # Find duplicates within the group
            duplicated_mask = target_values.duplicated(keep='first')

            if duplicated_mask.any():
                duplicate_indices = group_indices[duplicated_mask]

                # Generate unique suffixes for duplicates
                for i, idx in enumerate(duplicate_indices):
                    original_value = str(result.loc[idx, target_column])
                    suffix_counter = 1

                    # Keep adding suffix until unique within group
                    while True:
                        new_value = f"{original_value}_{suffix_counter}"

                        # Check if this new value is unique within the current group
                        current_group_values = result.loc[group_indices, target_column].astype(str)
                        if new_value not in current_group_values.values:
                            result.loc[idx, target_column] = new_value
                            total_repairs += 1
                            break
                        suffix_counter += 1

        return result, {"repaired": total_repairs}

    def enforce_co_occurrence(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce CO_OCCURRENCE constraint ensuring conditional value relationships.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        condition_column = params.get("condition_column")
        condition_value = params.get("condition_value")
        target_column = params.get("target_column")
        target_value = params.get("target_value")
        enforcement_strategy = params.get("enforcement_strategy", "set_target")

        if not all([condition_column, target_column]):
            return df, {"repaired": 0, "error": "Missing condition_column or target_column"}

        if condition_column not in df.columns or target_column not in df.columns:
            return df, {"repaired": 0, "error": f"Missing columns: {condition_column} or {target_column}"}

        result = df.copy()

        # Vectorized approach - find rows that meet condition but violate target
        condition_mask = result[condition_column] == condition_value

        # Handle the case where target_value is None (checking for null violations)
        if target_value is None:
            target_violation_mask = result[target_column].isna()
        else:
            target_violation_mask = result[target_column] != target_value

        violation_mask = condition_mask & target_violation_mask

        repairs = violation_mask.sum()

        if repairs > 0:
            if enforcement_strategy == "set_target":
                # Set target column to required value
                # If target_value is None and we have a replacement_value, use that
                if target_value is None and "replacement_value" in params:
                    replacement = params["replacement_value"]
                else:
                    replacement = target_value
                result.loc[violation_mask, target_column] = replacement
            elif enforcement_strategy == "clear_condition":
                # Clear the condition value (set to null or alternative)
                alternative_value = params.get("alternative_condition_value", None)
                result.loc[violation_mask, condition_column] = alternative_value

        return result, {"repaired": repairs}

    def enforce_not_null(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce NOT_NULL constraint by replacing null values.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        column = params.get("column")
        replacement_strategy = params.get("replacement_strategy", "mode")
        replacement_value = params.get("replacement_value")

        if not column:
            return df, {"repaired": 0, "error": "No column specified"}

        if column not in df.columns:
            return df, {"repaired": 0, "error": f"Missing column: {column}"}

        result = df.copy()
        null_mask = result[column].isnull()
        repairs = null_mask.sum()

        if repairs > 0:
            if replacement_strategy == "mode":
                # Use most frequent value
                mode_value = result[column].mode()
                if not mode_value.empty:
                    result.loc[null_mask, column] = mode_value.iloc[0]
                else:
                    # Fallback to a default based on dtype
                    if pd.api.types.is_numeric_dtype(result[column]):
                        result.loc[null_mask, column] = 0
                    else:
                        result.loc[null_mask, column] = "UNKNOWN"
            elif replacement_strategy == "mean":
                # Use mean (for numeric columns)
                if pd.api.types.is_numeric_dtype(result[column]):
                    mean_value = result[column].mean()
                    result.loc[null_mask, column] = mean_value
                else:
                    return df, {"repaired": 0, "error": "Cannot use mean strategy for non-numeric column"}
            elif replacement_strategy == "median":
                # Use median (for numeric columns)
                if pd.api.types.is_numeric_dtype(result[column]):
                    median_value = result[column].median()
                    result.loc[null_mask, column] = median_value
                else:
                    return df, {"repaired": 0, "error": "Cannot use median strategy for non-numeric column"}
            elif replacement_strategy == "custom":
                # Use provided replacement value
                if replacement_value is not None:
                    result.loc[null_mask, column] = replacement_value
                else:
                    return df, {"repaired": 0, "error": "Custom strategy requires replacement_value"}

        return result, {"repaired": repairs}

    def enforce_ratio_bound(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce RATIO_BOUND constraint ensuring ratio between columns stays within bounds.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        numerator_column = params.get("numerator_column")
        denominator_column = params.get("denominator_column")
        min_ratio = params.get("min_ratio")
        max_ratio = params.get("max_ratio")
        adjustment_strategy = params.get("adjustment_strategy", "adjust_numerator")

        if not all([numerator_column, denominator_column]):
            return df, {"repaired": 0, "error": "Missing numerator_column or denominator_column"}

        if numerator_column not in df.columns or denominator_column not in df.columns:
            return df, {"repaired": 0, "error": f"Missing columns: {numerator_column} or {denominator_column}"}

        result = df.copy()

        # Calculate ratios (vectorized)
        numerator = result[numerator_column]
        denominator = result[denominator_column]

        # Handle division by zero
        valid_mask = (denominator != 0) & denominator.notna() & numerator.notna()
        ratios = pd.Series(index=result.index, dtype=float)
        ratios[valid_mask] = numerator[valid_mask] / denominator[valid_mask]

        # Identify violations
        violation_mask = pd.Series([False] * len(result), index=result.index)

        if min_ratio is not None:
            min_violations = valid_mask & (ratios < min_ratio)
            violation_mask = violation_mask | min_violations

        if max_ratio is not None:
            max_violations = valid_mask & (ratios > max_ratio)
            violation_mask = violation_mask | max_violations

        repairs = violation_mask.sum()

        if repairs > 0:
            if adjustment_strategy == "adjust_numerator":
                # Adjust numerator to satisfy ratio bounds
                if min_ratio is not None:
                    min_violation_mask = valid_mask & (ratios < min_ratio)
                    result.loc[min_violation_mask, numerator_column] = (
                        result.loc[min_violation_mask, denominator_column] * min_ratio
                    )

                if max_ratio is not None:
                    max_violation_mask = valid_mask & (ratios > max_ratio)
                    result.loc[max_violation_mask, numerator_column] = (
                        result.loc[max_violation_mask, denominator_column] * max_ratio
                    )

            elif adjustment_strategy == "adjust_denominator":
                # Adjust denominator to satisfy ratio bounds
                if min_ratio is not None:
                    min_violation_mask = valid_mask & (ratios < min_ratio)
                    result.loc[min_violation_mask, denominator_column] = (
                        result.loc[min_violation_mask, numerator_column] / min_ratio
                    )

                if max_ratio is not None:
                    max_violation_mask = valid_mask & (ratios > max_ratio)
                    result.loc[max_violation_mask, denominator_column] = (
                        result.loc[max_violation_mask, numerator_column] / max_ratio
                    )

        return result, {"repaired": repairs}


class PostProcessor:
    """10-stage post-processing engine for constraint enforcement."""

    def __init__(self, seed: int = 42):
        """Initialize post-processor.

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        self.enforcer = ConstraintEnforcer(seed)
        self.logger = get_logger(__name__)

        # Define the 10 enforcement stages with deterministic ordering
        self.stage_names = {
            1: "Row Sanitation",
            2: "Temporal Order & Gaps",
            3: "Conditional Row Rules",
            4: "Binary/OHE Structure",
            5: "Membership/Combos/Nulls",
            6: "Group Structure & Arithmetic",
            7: "Quantization",
            8: "Hierarchy",
            9: "Global",
            10: "Duplicates/Final Polish"
        }

        # Deterministic constraint ordering within stages
        self.stage_priority_map = {
            "SIGN_CONSTRAINT": (1, 1),
            "RANGE_CONST": (1, 2),
            "REGEX_MATCH": (1, 3),
            "VALUE_IN_SET": (1, 4),
            "NOT_NULL": (1, 5),
            "RANGE_CONST_PROG": (1, 6),
            "SIGN_CONSTRAINT_PROG": (1, 7),

            "INEQUALITY": (2, 1),
            "INEQUALITY_PROG": (2, 2),
            "RANGE_BETWEEN_COLS": (2, 3),
            "RATIO_BOUND": (2, 4),
            "TIME_GAP_RANGE": (2, 5),
            "CHAINED_INEQUALITY": (2, 6),

            "SUM_EQUALS": (3, 1),
            "CO_OCCURRENCE": (3, 2),
            "CATEGORY_MAP": (3, 3),

            "ONE_HOT_ENCODING": (4, 1),

            "FIXED_COMBINATIONS": (5, 1),
            "FIXED_NULL_COMBINATIONS": (5, 2),
            "GROUP_EXISTS_IN_SET": (5, 3),

            "UNIQUE": (6, 1),
            "UNIQUE_COMBINATIONS": (6, 2),
            "COMPOSITE_KEY": (6, 3),
            "GROUP_CARDINALITY": (6, 4),
            "GROUP_SAME_VALUES": (6, 5),
            "GROUP_DISTINCT": (6, 5),
            "GROUP_SUM_EQUALS": (6, 6),
            "MONOTONIC_WITHIN_GROUP": (6, 7),
            "LAG_RELATION_WITHIN_GROUP": (6, 8),

            "FIXED_INCREMENTS": (7, 1),
            "PRECISION_STEP": (7, 2),

            "SELF_REFERENTIAL_HIERARCHY": (8, 1),
            "HIERARCHY_DEPTH_CAP": (8, 2),

            "GLOBAL_PROPORTION_HARD": (9, 1),
            "COVERAGE_REQUIRED": (9, 2),

            "DUPLICATE_POLICY": (10, 1)
        }

    def _apply_when_conditions(self, df: pd.DataFrame, when_conditions: List[Dict[str, Any]]) -> pd.Series:
        """Apply when conditions to get row mask.

        Args:
            df: Input dataframe
            when_conditions: List of condition dictionaries

        Returns:
            Boolean series indicating which rows meet conditions
        """
        if not when_conditions:
            return pd.Series([True] * len(df), index=df.index)

        mask = pd.Series([True] * len(df), index=df.index)

        for condition in when_conditions:
            column = condition["column"]
            op = condition["op"]
            value = condition["value"]

            if column not in df.columns:
                continue

            col_series = df[column]

            if op == "=":
                condition_mask = col_series == value
            elif op == "!=":
                condition_mask = col_series != value
            elif op == "in":
                condition_mask = col_series.isin(value if isinstance(value, list) else [value])
            elif op == "not in":
                condition_mask = ~col_series.isin(value if isinstance(value, list) else [value])
            elif op == ">":
                condition_mask = col_series > value
            elif op == ">=":
                condition_mask = col_series >= value
            elif op == "<":
                condition_mask = col_series < value
            elif op == "<=":
                condition_mask = col_series <= value
            elif op == "isnull":
                condition_mask = col_series.isnull()
            elif op == "notnull":
                condition_mask = col_series.notnull()
            else:
                continue

            mask = mask & condition_mask

        return mask

    def _enforce_constraint(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce a single constraint.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        # Apply when conditions if present
        if action.when_conditions:
            # Convert ConstraintPredicate objects to dict format
            when_dict_list = []
            for pred in action.when_conditions:
                when_dict_list.append({
                    "column": pred.column,
                    "op": pred.op,
                    "value": pred.value
                })
            mask = self._apply_when_conditions(df, when_dict_list)
            # Create a subset dataframe for processing
            subset_df = df[mask].copy()
            if subset_df.empty:
                return df, {"repaired": 0, "note": "No rows matched when conditions"}
        else:
            mask = None
            subset_df = df.copy()

        # Apply constraint enforcement based on constraint type
        if action.constraint_name == "INEQUALITY":
            modified_subset, stats = self.enforcer.enforce_inequality(subset_df, action)
        elif action.constraint_name == "FIXED_INCREMENTS":
            modified_subset, stats = self.enforcer.enforce_fixed_increments(subset_df, action)
        elif action.constraint_name == "ONE_HOT_ENCODING":
            modified_subset, stats = self.enforcer.enforce_one_hot_encoding(subset_df, action)
        elif action.constraint_name == "SIGN_CONSTRAINT":
            modified_subset, stats = self.enforcer.enforce_sign_constraint(subset_df, action)
        elif action.constraint_name == "GROUP_CARDINALITY":
            modified_subset, stats = self.enforcer.enforce_group_cardinality(subset_df, action)
        elif action.constraint_name == "GROUP_SAME_VALUES":
            modified_subset, stats = self.enforcer.enforce_group_same_values(subset_df, action)
        elif action.constraint_name == "VALUE_IN_SET":
            modified_subset, stats = self.enforcer.enforce_value_in_set(subset_df, action)
        elif action.constraint_name == "REGEX_MATCH":
            modified_subset, stats = self.enforcer.enforce_regex_match(subset_df, action)
        elif action.constraint_name == "GROUP_DISTINCT":
            modified_subset, stats = self.enforcer.enforce_group_distinct(subset_df, action)
        elif action.constraint_name == "CO_OCCURRENCE":
            modified_subset, stats = self.enforcer.enforce_co_occurrence(subset_df, action)
        elif action.constraint_name == "NOT_NULL":
            modified_subset, stats = self.enforcer.enforce_not_null(subset_df, action)
        elif action.constraint_name == "RATIO_BOUND":
            modified_subset, stats = self.enforcer.enforce_ratio_bound(subset_df, action)
        else:
            # Unsupported constraint for now
            return df, {"repaired": 0, "note": f"Unsupported constraint: {action.constraint_name}"}

        # Merge changes back to original dataframe if when conditions were used
        if mask is not None:
            # Use deterministic update for reproducibility
            original_df = df.copy()
            original_df.loc[mask] = modified_subset
            return original_df, stats
        else:
            return modified_subset, stats

    def process(self, df: pd.DataFrame, actions: List[EnforcementAction]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Apply deterministic 10-stage constraint enforcement.

        Args:
            df: Input dataframe
            actions: List of enforcement actions

        Returns:
            Tuple of (processed_df, processing_report)
        """
        # Safety check for None input
        if df is None:
            raise ValueError("Input dataframe cannot be None")

        correlation_id = self.logger.new_correlation_id()
        log_banking_event(
            self.logger,
            BankingLogEvents.CONSTRAINT_ENFORCEMENT_START,
            "Starting deterministic 10-stage post-processing",
            seed=self.seed,
            total_constraints=len(actions),
            correlation_id=correlation_id
        )

        # Sort actions deterministically by stage and priority
        sorted_actions = self._sort_actions_deterministically(actions)

        # Group actions by stage after sorting
        stages = {}
        for action in sorted_actions:
            if action.stage not in stages:
                stages[action.stage] = []
            stages[action.stage].append(action)

        # Process report with deterministic execution info
        report = {
            "stages_processed": [],
            "total_repairs": 0,
            "constraint_stats": {},
            "execution_metadata": {
                "seed": self.seed,
                "total_constraints": len(actions),
                "deterministic_order": True
            }
        }

        modified_df = df.copy()
        start_checksum = self._calculate_dataframe_checksum(modified_df)

        # Process each stage in order
        for stage_num in sorted(stages.keys()):
            stage_actions = stages[stage_num]
            stage_name = self.stage_names.get(stage_num, f"Stage {stage_num}")

            log_banking_event(
                self.logger,
                "stage_processing_start",
                f"Processing {stage_name} (Stage {stage_num})",
                stage_number=stage_num,
                stage_name=stage_name,
                constraint_count=len(stage_actions)
            )
            stage_start_checksum = self._calculate_dataframe_checksum(modified_df)

            stage_repairs = 0

            for action in stage_actions:
                try:
                    pre_constraint_checksum = self._calculate_dataframe_checksum(modified_df)

                    # Execute constraint with error recovery
                    from .error_recovery import ErrorRecoveryManager, BANKING_RECOVERY_STRATEGIES
                    recovery_manager = ErrorRecoveryManager(BANKING_RECOVERY_STRATEGIES["constraint_enforcement"])

                    def constraint_operation():
                        return self._enforce_constraint(modified_df, action)

                    result = recovery_manager.execute_with_recovery(
                        constraint_operation,
                        f"constraint_{action.constraint_name}",
                        context={
                            "constraint_name": action.constraint_name,
                            "stage": stage_num,
                            "operation_name": "constraint_enforcement"
                        }
                    )

                    if result is None:  # Constraint was skipped due to errors
                        log_banking_event(
                            self.logger,
                            "constraint_skipped",
                            f"Constraint skipped due to recovery: {action.constraint_name}",
                            constraint_name=action.constraint_name,
                            stage=stage_num
                        )
                        continue

                    modified_df, constraint_stats = result
                    post_constraint_checksum = self._calculate_dataframe_checksum(modified_df)

                    repairs = constraint_stats.get("repaired", 0)
                    stage_repairs += repairs

                    # Record constraint statistics with checksums for reproducibility
                    constraint_key = f"{action.constraint_name}_{action.severity}"
                    constraint_stats["checksums"] = {
                        "pre": pre_constraint_checksum,
                        "post": post_constraint_checksum
                    }
                    report["constraint_stats"][constraint_key] = constraint_stats

                    if repairs > 0:
                        log_banking_event(
                            self.logger,
                            BankingLogEvents.CONSTRAINT_REPAIR_APPLIED,
                            f"Constraint repairs applied: {action.constraint_name}",
                            constraint_name=action.constraint_name,
                            repairs_count=repairs,
                            severity=action.severity,
                            checksum=post_constraint_checksum,
                            stage=stage_num
                        )

                except Exception as e:
                    log_banking_event(
                        self.logger,
                        "constraint_enforcement_error",
                        f"Failed to enforce constraint: {action.constraint_name}",
                        constraint_name=action.constraint_name,
                        error_message=str(e),
                        severity=action.severity,
                        stage=stage_num,
                        checksum_at_failure=self._calculate_dataframe_checksum(modified_df)
                    )
                    report["constraint_stats"][f"{action.constraint_name}_ERROR"] = {
                        "error": str(e),
                        "checksum_at_failure": self._calculate_dataframe_checksum(modified_df)
                    }

            stage_end_checksum = self._calculate_dataframe_checksum(modified_df)
            report["stages_processed"].append({
                "stage": stage_num,
                "name": stage_name,
                "constraints": len(stage_actions),
                "repairs": stage_repairs,
                "checksums": {
                    "start": stage_start_checksum,
                    "end": stage_end_checksum
                }
            })

            report["total_repairs"] += stage_repairs
            log_banking_event(
                self.logger,
                "stage_processing_complete",
                f"Stage {stage_num} completed",
                stage_number=stage_num,
                stage_name=stage_name,
                total_repairs=stage_repairs,
                checksum=stage_end_checksum
            )

        final_checksum = self._calculate_dataframe_checksum(modified_df)
        report["execution_metadata"]["checksums"] = {
            "start": start_checksum,
            "final": final_checksum
        }

        log_banking_event(
            self.logger,
            BankingLogEvents.CONSTRAINT_ENFORCEMENT_COMPLETE,
            "Deterministic post-processing completed",
            total_repairs=report['total_repairs'],
            stages_processed=len(report['stages_processed']),
            final_checksum=final_checksum,
            execution_time_correlation_id=correlation_id
        )

        return modified_df, report

    def _sort_actions_deterministically(self, actions: List[EnforcementAction]) -> List[EnforcementAction]:
        """Sort actions deterministically by stage and priority.

        Args:
            actions: List of enforcement actions

        Returns:
            Sorted list of actions
        """
        def get_sort_key(action):
            # Get stage and priority from mapping, fallback to constraint name for unknown constraints
            stage_priority = self.stage_priority_map.get(action.constraint_name)
            if stage_priority:
                return (stage_priority[0], stage_priority[1], action.constraint_name)
            else:
                # Fallback for unmapped constraints
                return (action.stage, 999, action.constraint_name)

        return sorted(actions, key=get_sort_key)

    def _calculate_dataframe_checksum(self, df: pd.DataFrame) -> str:
        """Calculate deterministic checksum for dataframe state.

        Args:
            df: DataFrame to checksum

        Returns:
            Hex string checksum
        """
        import hashlib

        # Create deterministic representation
        sorted_columns = sorted(df.columns)
        data_str = ""

        for col in sorted_columns:
            col_data = df[col].astype(str).fillna('__NULL__')
            data_str += f"{col}:" + "|".join(col_data.values) + ";"

        return hashlib.md5(data_str.encode()).hexdigest()[:12]