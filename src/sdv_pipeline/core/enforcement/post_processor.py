"""10-stage post-processing engine for constraint enforcement."""

from typing import Dict, List, Any, Tuple, Optional
import pandas as pd
import numpy as np

from ..constraints.compiler import EnforcementAction
from ..shared.logging_config import get_logger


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

    def enforce_unique(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce UNIQUE constraint by regenerating duplicate IDs.

        Args:
            df: Input dataframe
            action: Enforcement action with params: {"column_names": [list of columns]}

        Returns:
            Tuple of (modified_dataframe, report_dict)
        """
        column_names = action.params.get("column_names", [])
        if not column_names:
            return df, {"error": "No column names provided for UNIQUE constraint"}

        result = df.copy()
        total_duplicates_fixed = 0
        modifications = []

        for column in column_names:
            if column not in result.columns:
                modifications.append(f"Column '{column}' not found, skipping")
                continue

            # Find duplicates
            duplicated_mask = result[column].duplicated(keep='first')
            num_duplicates = duplicated_mask.sum()

            if num_duplicates == 0:
                modifications.append(f"Column '{column}': No duplicates found")
                continue

            # Generate new unique IDs for duplicates
            duplicate_indices = result[duplicated_mask].index

            for i, idx in enumerate(duplicate_indices):
                # Extract pattern from column name and original values
                if column.endswith('_id') or 'id' in column.lower():
                    # Try to maintain format (e.g., T0001 -> T0999, T1000, etc.)
                    original_value = str(result.at[idx, column])
                    if len(original_value) >= 4:
                        prefix = original_value[0]  # e.g., 'T'
                        try:
                            # Find max existing number
                            existing_values = result[column].astype(str)
                            existing_numbers = []
                            for val in existing_values:
                                if val.startswith(prefix) and len(val) > 1:
                                    try:
                                        num = int(val[1:])
                                        existing_numbers.append(num)
                                    except ValueError:
                                        continue

                            if existing_numbers:
                                max_num = max(existing_numbers)
                                new_num = max_num + i + 1
                                new_id = f"{prefix}{new_num:04d}"
                            else:
                                new_id = f"{prefix}{1000 + i:04d}"
                        except:
                            # Fallback: simple incremental ID
                            new_id = f"{prefix}{9000 + i:04d}"
                    else:
                        # Simple fallback
                        new_id = f"UNIQUE_{i+1:04d}"
                else:
                    # Non-ID column: append suffix
                    original_value = str(result.at[idx, column])
                    new_id = f"{original_value}_DUP_{i+1}"

                result.at[idx, column] = new_id
                total_duplicates_fixed += 1

            modifications.append(f"Column '{column}': Fixed {num_duplicates} duplicates")

        report = {
            "constraint_name": "UNIQUE",
            "total_duplicates_fixed": total_duplicates_fixed,
            "modifications": modifications,
            "columns_processed": column_names
        }

        if total_duplicates_fixed > 0:
            self.logger.info(f"UNIQUE: Fixed {total_duplicates_fixed} duplicates across {len(column_names)} columns")

        return result, report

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
        cardinality = params.get("cardinality")
        id_column = params.get("id_column")

        if not groupby_columns or cardinality is None:
            return df, {"repaired": 0, "error": "Missing groupby_columns or cardinality"}

        if cardinality <= 0:
            return df, {"repaired": 0, "error": "cardinality must be positive"}

        # Convert single column to list if needed
        if isinstance(groupby_columns, str):
            groupby_columns = [groupby_columns]

        # Check if all columns exist
        missing_cols = [col for col in groupby_columns if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        repairs = 0

        # GROUP_CARDINALITY enforces number of unique values in id_column per group
        if not id_column or id_column not in df.columns:
            return df, {"repaired": 0, "error": f"id_column '{id_column}' not found"}

        # Check current cardinality per group
        current_cardinalities = result.groupby(groupby_columns)[id_column].nunique()

        new_rows = []

        for group_key, group_data in result.groupby(groupby_columns):
            current_unique_count = group_data[id_column].nunique()

            if current_unique_count == cardinality:
                # Perfect cardinality, keep as is
                new_rows.append(group_data)
            elif current_unique_count > cardinality:
                # Too many unique values, keep only first N unique values
                unique_ids = group_data[id_column].unique()[:cardinality]
                filtered_data = group_data[group_data[id_column].isin(unique_ids)]
                new_rows.append(filtered_data)
                repairs += current_unique_count - cardinality
            else:
                # Too few unique values, duplicate some
                needed = cardinality - current_unique_count

                # Take existing unique values and duplicate them
                existing_unique_ids = group_data[id_column].unique()

                for i in range(needed):
                    # Pick a random existing ID to duplicate
                    np.random.seed(self.seed + i)
                    base_id = np.random.choice(existing_unique_ids)

                    # Find rows with this ID
                    base_rows = group_data[group_data[id_column] == base_id]

                    # Create duplicates with new IDs
                    duplicates = base_rows.copy()
                    group_str = "-".join(str(group_key) if not isinstance(group_key, tuple) else str(x) for x in group_key)
                    new_id = f"{group_str}-dup-{i:03d}"
                    duplicates[id_column] = new_id

                    # Add to group data
                    group_data = pd.concat([group_data, duplicates], ignore_index=False)

                new_rows.append(group_data)
                repairs += needed

        if new_rows:
            result = pd.concat(new_rows, ignore_index=True)

        return result, {"repaired": repairs}

    def enforce_category_map(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce CATEGORY_MAP constraint by fixing categorical dependencies.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        driver_column = params.get("driver_column")
        dependent_column = params.get("dependent_column")
        category_map = params.get("category_map", {})

        if not all([driver_column, dependent_column]):
            return df, {"repaired": 0, "error": "Missing driver_column or dependent_column"}

        if not category_map:
            return df, {"repaired": 0, "error": "category_map cannot be empty"}

        missing_cols = [col for col in [driver_column, dependent_column] if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        repairs = 0

        # Find violations where dependent value doesn't match expected mapping
        for driver_value, expected_dependent in category_map.items():
            mask = result[driver_column] == driver_value
            violation_mask = mask & (result[dependent_column] != expected_dependent)

            violation_count = violation_mask.sum()
            if violation_count > 0:
                result.loc[violation_mask, dependent_column] = expected_dependent
                repairs += violation_count

        return result, {"repaired": repairs}

    def enforce_global_proportion_hard(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce GLOBAL_PROPORTION_HARD constraint by adjusting value distributions.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        column = params.get("column")
        proportions = params.get("proportions", {})
        tolerance = params.get("tolerance", 0.01)

        if not column:
            return df, {"repaired": 0, "error": "No column specified"}

        if column not in df.columns:
            return df, {"repaired": 0, "error": f"Missing column: {column}"}

        if not proportions:
            return df, {"repaired": 0, "error": "proportions cannot be empty"}

        result = df.copy()
        total_rows = len(result)
        repairs = 0

        # Calculate target counts for each value
        target_counts = {}
        total_target = 0
        for value, proportion in proportions.items():
            count = int(total_rows * proportion)
            target_counts[value] = count
            total_target += count

        # Adjust for rounding errors
        if total_target < total_rows:
            # Add remaining rows to the largest proportion value
            largest_value = max(proportions.items(), key=lambda x: x[1])[0]
            target_counts[largest_value] += total_rows - total_target

        # Create new distribution by sampling
        new_values = []
        for value, count in target_counts.items():
            new_values.extend([value] * count)

        # Shuffle to randomize assignment
        np.random.seed(self.seed)
        np.random.shuffle(new_values)

        # Ensure we have exactly the right number of values
        if len(new_values) > total_rows:
            new_values = new_values[:total_rows]
        elif len(new_values) < total_rows:
            # Pad with the most common value
            most_common = max(target_counts.items(), key=lambda x: x[1])[0]
            new_values.extend([most_common] * (total_rows - len(new_values)))

        # Count changes
        original_values = result[column].values
        repairs = sum(1 for old, new in zip(original_values, new_values) if old != new)

        # Apply new distribution
        result[column] = new_values

        return result, {"repaired": repairs}

    def enforce_coverage_required(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce COVERAGE_REQUIRED constraint by ensuring required values are present.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        column = params.get("column")
        required_values = params.get("required_values", [])
        min_coverage = params.get("min_coverage", 1.0)

        if not column:
            return df, {"repaired": 0, "error": "No column specified"}

        if column not in df.columns:
            return df, {"repaired": 0, "error": f"Missing column: {column}"}

        if not required_values:
            return df, {"repaired": 0, "error": "required_values cannot be empty"}

        result = df.copy()
        repairs = 0

        # Check which required values are missing
        existing_values = set(result[column].unique())
        missing_values = [v for v in required_values if v not in existing_values]

        required_count = int(len(required_values) * min_coverage)
        missing_count = len(missing_values)

        if missing_count > (len(required_values) - required_count):
            # Need to add some missing values
            values_to_add = missing_values[:missing_count - (len(required_values) - required_count)]

            for value_to_add in values_to_add:
                # Find a random row to replace
                if len(result) > 0:
                    np.random.seed(self.seed)
                    replace_idx = np.random.choice(result.index)
                    result.at[replace_idx, column] = value_to_add
                    repairs += 1

        return result, {"repaired": repairs}

    def enforce_group_exists_in_set(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce GROUP_EXISTS_IN_SET constraint by validating group values.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        groupby_columns = params.get("groupby_columns", [])
        target_column = params.get("target_column")
        allowed_values = params.get("allowed_values", [])

        if not groupby_columns or not target_column:
            return df, {"repaired": 0, "error": "Missing groupby_columns or target_column"}

        if not allowed_values:
            return df, {"repaired": 0, "error": "allowed_values cannot be empty"}

        # Convert single column to list if needed
        if isinstance(groupby_columns, str):
            groupby_columns = [groupby_columns]

        # Check if all columns exist
        missing_cols = [col for col in (groupby_columns + [target_column]) if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        allowed_set = set(allowed_values)

        # Find violations
        violation_mask = ~result[target_column].isin(allowed_set)
        repairs = violation_mask.sum()

        if repairs > 0:
            # Replace invalid values with random allowed values
            np.random.seed(self.seed)
            replacement_values = np.random.choice(allowed_values, size=repairs, replace=True)
            result.loc[violation_mask, target_column] = replacement_values

        return result, {"repaired": repairs}

    def enforce_fixed_null_combinations(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce FIXED_NULL_COMBINATIONS constraint by fixing null patterns.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        columns = params.get("columns", [])
        null_patterns = params.get("null_patterns", [])

        if not columns:
            return df, {"repaired": 0, "error": "No columns specified"}

        if not null_patterns:
            return df, {"repaired": 0, "error": "null_patterns cannot be empty"}

        # Check if all columns exist
        missing_cols = [col for col in columns if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        repairs = 0

        # Convert null patterns to tuples for comparison
        allowed_patterns = set()
        for pattern in null_patterns:
            if len(pattern) == len(columns):
                allowed_patterns.add(tuple(pattern))

        # Check each row's null pattern
        for idx in result.index:
            current_pattern = tuple(result.loc[idx, col] is None or pd.isna(result.loc[idx, col]) for col in columns)

            if current_pattern not in allowed_patterns:
                # Fix by applying the first allowed pattern
                if allowed_patterns:
                    target_pattern = next(iter(allowed_patterns))
                    for i, col in enumerate(columns):
                        if target_pattern[i]:
                            # Should be null
                            result.at[idx, col] = None
                        else:
                            # Should not be null - if it is, use a default value
                            if pd.isna(result.at[idx, col]):
                                # Use mode or first non-null value
                                non_null_values = result[col].dropna()
                                if not non_null_values.empty:
                                    result.at[idx, col] = non_null_values.iloc[0]
                                else:
                                    result.at[idx, col] = "default"
                    repairs += 1

        return result, {"repaired": repairs}

    def enforce_duplicate_policy(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce DUPLICATE_POLICY constraint by handling duplicates.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        columns = params.get("columns", [])
        policy = params.get("policy", "keep_first")
        max_duplicates = params.get("max_duplicates", 0)

        if not columns:
            return df, {"repaired": 0, "error": "No columns specified"}

        # Check if all columns exist
        missing_cols = [col for col in columns if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        initial_count = len(result)

        # Apply duplicate policy
        if policy == "keep_first":
            result = result.drop_duplicates(subset=columns, keep='first')
        elif policy == "keep_last":
            result = result.drop_duplicates(subset=columns, keep='last')
        elif policy == "remove_all":
            # Remove all duplicates including the first occurrence
            duplicated_mask = result.duplicated(subset=columns, keep=False)
            result = result[~duplicated_mask]

        # Check if we're within max_duplicates limit
        remaining_duplicates = result.duplicated(subset=columns).sum()
        if remaining_duplicates > max_duplicates:
            # Need to remove more duplicates
            excess = remaining_duplicates - max_duplicates
            duplicate_mask = result.duplicated(subset=columns, keep='first')
            duplicate_indices = result[duplicate_mask].index

            if len(duplicate_indices) >= excess:
                np.random.seed(self.seed)
                remove_indices = np.random.choice(duplicate_indices, size=excess, replace=False)
                result = result.drop(remove_indices)

        repairs = initial_count - len(result)
        return result, {"repaired": repairs}

    def enforce_group_all_different(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce GROUP_ALL_DIFFERENT constraint - all rows in group differ across listed columns.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        groupby_columns = params.get("groupby", [])
        target_columns = params.get("columns", [])

        if not groupby_columns or not target_columns:
            return df, {"repaired": 0, "error": "Missing groupby or target columns"}

        # Ensure groupby_columns is a list
        if isinstance(groupby_columns, str):
            groupby_columns = [groupby_columns]

        # Check if all columns exist
        all_columns = groupby_columns + target_columns
        missing_cols = [col for col in all_columns if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        repairs = 0

        # For each group, ensure all rows have different values across target columns
        for group_key, group_data in result.groupby(groupby_columns):
            if len(group_data) <= 1:
                continue

            # Check for duplicates in target columns within this group
            duplicated_mask = group_data.duplicated(subset=target_columns, keep=False)

            if duplicated_mask.any():
                # Find rows that need to be made different
                duplicate_groups = group_data[duplicated_mask].groupby(target_columns)

                for dup_values, dup_rows in duplicate_groups:
                    if len(dup_rows) > 1:
                        # Keep first row, modify others
                        indices_to_modify = dup_rows.index[1:]

                        for idx in indices_to_modify:
                            # Try to make this row different by modifying target columns
                            for col in target_columns:
                                if col in df.columns:
                                    current_val = result.at[idx, col]

                                    # Generate unique values for this group
                                    existing_values = set(group_data[col].values)

                                    # Try to find a different value
                                    if isinstance(current_val, str):
                                        # For strings, append a suffix
                                        counter = 1
                                        new_val = f"{current_val}_v{counter}"
                                        while new_val in existing_values:
                                            counter += 1
                                            new_val = f"{current_val}_v{counter}"
                                        result.at[idx, col] = new_val
                                    elif isinstance(current_val, (int, float)):
                                        # For numbers, add small increments
                                        new_val = current_val + 1
                                        while new_val in existing_values:
                                            new_val += 1
                                        result.at[idx, col] = new_val

                                    existing_values.add(result.at[idx, col])
                                    repairs += 1
                                    break  # Only modify one column per row

        return result, {"repaired": repairs}

    def enforce_at_least_one_true(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce AT_LEAST_ONE_TRUE constraint - row-sum >= 1 for binary columns.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        columns = params.get("columns", [])

        if not columns:
            return df, {"repaired": 0, "error": "No columns specified"}

        # Check if all columns exist
        missing_cols = [col for col in columns if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        repairs = 0

        # For each row, ensure at least one column is True
        for idx in result.index:
            row_values = [result.at[idx, col] for col in columns]

            # Convert to boolean and check if any is True
            bool_values = [bool(val) for val in row_values]

            if not any(bool_values):
                # Set the first column to True
                result.at[idx, columns[0]] = True
                repairs += 1

        return result, {"repaired": repairs}

    def enforce_at_most_one_true(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce AT_MOST_ONE_TRUE constraint - row-sum <= 1 for binary columns.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        columns = params.get("columns", [])

        if not columns:
            return df, {"repaired": 0, "error": "No columns specified"}

        # Check if all columns exist
        missing_cols = [col for col in columns if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        repairs = 0

        # For each row, ensure at most one column is True
        for idx in result.index:
            row_values = [result.at[idx, col] for col in columns]

            # Convert to boolean and count True values
            bool_values = [bool(val) for val in row_values]
            true_count = sum(bool_values)

            if true_count > 1:
                # Keep only the first True, set others to False
                found_first_true = False
                for col in columns:
                    if bool(result.at[idx, col]) and not found_first_true:
                        found_first_true = True
                    elif bool(result.at[idx, col]):
                        result.at[idx, col] = False
                        repairs += 1

        return result, {"repaired": repairs}

    def enforce_value_not_in_set(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce VALUE_NOT_IN_SET constraint - disallow listed values (blacklist).

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        column = params.get("column")
        disallowed_values = params.get("values", [])

        if not column or not disallowed_values:
            return df, {"repaired": 0, "error": "Missing column or disallowed values"}

        if column not in df.columns:
            return df, {"repaired": 0, "error": f"Column {column} not found"}

        result = df.copy()
        repairs = 0

        # Find violations
        violation_mask = result[column].isin(disallowed_values)

        if violation_mask.any():
            # Get all unique values in the column
            all_values = set(result[column].unique())
            allowed_values = all_values - set(disallowed_values)

            if allowed_values:
                # Replace disallowed values with random allowed values
                for idx in result[violation_mask].index:
                    current_val = result.at[idx, column]
                    if current_val in disallowed_values:
                        # Pick a random allowed value
                        np.random.seed(self.seed + idx)
                        new_val = np.random.choice(list(allowed_values))
                        result.at[idx, column] = new_val
                        repairs += 1
            else:
                # No allowed values available, use default
                for idx in result[violation_mask].index:
                    result.at[idx, column] = "allowed_value"
                    repairs += 1

        return result, {"repaired": repairs}

    def enforce_length_pattern(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce LENGTH_PATTERN constraint - string length and optional prefix/suffix.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        column = params.get("column")
        required_length = params.get("length")
        prefix = params.get("prefix")
        suffix = params.get("suffix")

        if not column or required_length is None:
            return df, {"repaired": 0, "error": "Missing column or length"}

        if column not in df.columns:
            return df, {"repaired": 0, "error": f"Column {column} not found"}

        result = df.copy()
        repairs = 0

        for idx in result.index:
            current_val = str(result.at[idx, column])
            needs_repair = False

            # Check length
            if len(current_val) != required_length:
                needs_repair = True

            # Check prefix
            if prefix and not current_val.startswith(prefix):
                needs_repair = True

            # Check suffix
            if suffix and not current_val.endswith(suffix):
                needs_repair = True

            if needs_repair:
                # Construct new value
                new_val = ""

                if prefix:
                    new_val += prefix

                # Calculate remaining length for middle part
                remaining_length = required_length - len(prefix or "") - len(suffix or "")

                if remaining_length > 0:
                    # Use part of original value or pad with characters
                    middle_part = current_val.replace(prefix or "", "").replace(suffix or "", "")
                    if len(middle_part) >= remaining_length:
                        new_val += middle_part[:remaining_length]
                    else:
                        new_val += middle_part + "X" * (remaining_length - len(middle_part))

                if suffix:
                    new_val += suffix

                # Ensure exact length
                if len(new_val) > required_length:
                    new_val = new_val[:required_length]
                elif len(new_val) < required_length:
                    new_val += "X" * (required_length - len(new_val))

                result.at[idx, column] = new_val
                repairs += 1

        return result, {"repaired": repairs}

    def enforce_difference_bound(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce DIFFERENCE_BOUND constraint - min <= a - b <= max.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        col_a = params.get("a")
        col_b = params.get("b")
        min_diff = params.get("min")
        max_diff = params.get("max")

        if not all([col_a, col_b, min_diff is not None, max_diff is not None]):
            return df, {"repaired": 0, "error": "Missing required parameters"}

        missing_cols = [col for col in [col_a, col_b] if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        repairs = 0

        for idx in result.index:
            val_a = result.at[idx, col_a]
            val_b = result.at[idx, col_b]

            try:
                diff = float(val_a) - float(val_b)

                if diff < min_diff:
                    # Adjust col_a to meet minimum difference
                    result.at[idx, col_a] = float(val_b) + min_diff
                    repairs += 1
                elif diff > max_diff:
                    # Adjust col_a to meet maximum difference
                    result.at[idx, col_a] = float(val_b) + max_diff
                    repairs += 1

            except (ValueError, TypeError):
                # Skip non-numeric values
                continue

        return result, {"repaired": repairs}

    def enforce_time_gap_range(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce TIME_GAP_RANGE constraint - min_days <= end - start <= max_days.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        start_col = params.get("start")
        end_col = params.get("end")
        min_days = params.get("min_days", 0)
        max_days = params.get("max_days", 365)

        if not start_col or not end_col:
            return df, {"repaired": 0, "error": "Missing start or end column"}

        missing_cols = [col for col in [start_col, end_col] if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        repairs = 0

        for idx in result.index:
            try:
                start_date = pd.to_datetime(result.at[idx, start_col])
                end_date = pd.to_datetime(result.at[idx, end_col])

                gap_days = (end_date - start_date).days

                if gap_days < min_days:
                    # Adjust end date to meet minimum gap
                    new_end_date = start_date + pd.Timedelta(days=min_days)
                    result.at[idx, end_col] = new_end_date
                    repairs += 1
                elif gap_days > max_days:
                    # Adjust end date to meet maximum gap
                    new_end_date = start_date + pd.Timedelta(days=max_days)
                    result.at[idx, end_col] = new_end_date
                    repairs += 1

            except (ValueError, TypeError):
                # Skip invalid dates
                continue

        return result, {"repaired": repairs}

    def enforce_monotonic_within_group(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce MONOTONIC_WITHIN_GROUP constraint - column is monotonic within group.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        groupby_columns = params.get("groupby", [])
        order_by = params.get("order_by")
        column = params.get("column")
        direction = params.get("direction", "nondecreasing")

        if not groupby_columns or not order_by or not column:
            return df, {"repaired": 0, "error": "Missing required parameters"}

        # Ensure groupby_columns is a list
        if isinstance(groupby_columns, str):
            groupby_columns = [groupby_columns]

        all_columns = groupby_columns + [order_by, column]
        missing_cols = [col for col in all_columns if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        repairs = 0

        # Process each group
        for group_key, group_data in result.groupby(groupby_columns):
            # Sort by order_by column
            sorted_group = group_data.sort_values(order_by)

            if len(sorted_group) <= 1:
                continue

            # Enforce monotonicity
            indices = sorted_group.index.tolist()

            for i in range(1, len(indices)):
                current_idx = indices[i]
                prev_idx = indices[i-1]

                current_val = result.at[current_idx, column]
                prev_val = result.at[prev_idx, column]

                try:
                    current_num = float(current_val)
                    prev_num = float(prev_val)

                    if direction == "nondecreasing" and current_num < prev_num:
                        result.at[current_idx, column] = prev_val
                        repairs += 1
                    elif direction == "nonincreasing" and current_num > prev_num:
                        result.at[current_idx, column] = prev_val
                        repairs += 1

                except (ValueError, TypeError):
                    # Skip non-numeric values
                    continue

        return result, {"repaired": repairs}

    def enforce_group_quota(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce GROUP_QUOTA constraint - per-group category min/max counts.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        groupby_columns = params.get("groupby", [])
        column = params.get("column")
        min_counts = params.get("min_counts", {})
        max_counts = params.get("max_counts", {})

        if not groupby_columns or not column:
            return df, {"repaired": 0, "error": "Missing groupby or column"}

        # Ensure groupby_columns is a list
        if isinstance(groupby_columns, str):
            groupby_columns = [groupby_columns]

        all_columns = groupby_columns + [column]
        missing_cols = [col for col in all_columns if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        repairs = 0

        # Process each group
        for group_key, group_data in result.groupby(groupby_columns):
            group_indices = group_data.index

            # Count current category distribution
            category_counts = group_data[column].value_counts().to_dict()

            # Enforce minimum counts
            for category, min_count in min_counts.items():
                current_count = category_counts.get(category, 0)

                if current_count < min_count:
                    # Need to add more of this category
                    needed = min_count - current_count

                    # Find rows to modify (prefer rows with other categories)
                    other_category_mask = group_data[column] != category
                    if other_category_mask.any():
                        candidates = group_data[other_category_mask].index

                        # Randomly select rows to change
                        np.random.seed(self.seed)
                        if len(candidates) >= needed:
                            to_change = np.random.choice(candidates, size=needed, replace=False)
                        else:
                            to_change = candidates

                        for idx in to_change:
                            result.at[idx, column] = category
                            repairs += 1

            # Enforce maximum counts (remove excess)
            updated_counts = result[result.index.isin(group_indices)][column].value_counts().to_dict()

            for category, max_count in max_counts.items():
                current_count = updated_counts.get(category, 0)

                if current_count > max_count:
                    # Need to remove excess of this category
                    excess = current_count - max_count

                    # Find rows with this category
                    category_mask = (result.index.isin(group_indices)) & (result[column] == category)
                    candidates = result[category_mask].index

                    if len(candidates) >= excess:
                        # Randomly select rows to change to other categories
                        np.random.seed(self.seed)
                        to_change = np.random.choice(candidates, size=excess, replace=False)

                        # Find alternative categories
                        other_categories = [cat for cat in category_counts.keys() if cat != category]
                        if other_categories:
                            for idx in to_change:
                                new_category = np.random.choice(other_categories)
                                result.at[idx, column] = new_category
                                repairs += 1

        return result, {"repaired": repairs}

    def enforce_precision_step(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce PRECISION_STEP constraint - decimal precision limit or step size.

        Args:
            df: Input dataframe
            action: Enforcement action

        Returns:
            Tuple of (modified_df, repair_stats)
        """
        params = action.params
        column = params.get("column")
        decimals = params.get("decimals")
        step = params.get("step")

        if not column:
            return df, {"repaired": 0, "error": "Missing column"}

        if column not in df.columns:
            return df, {"repaired": 0, "error": f"Column {column} not found"}

        result = df.copy()
        repairs = 0

        for idx in result.index:
            try:
                current_val = float(result.at[idx, column])
                new_val = current_val

                # Apply step constraint
                if step is not None and step > 0:
                    new_val = round(current_val / step) * step

                # Apply decimal precision constraint
                if decimals is not None:
                    new_val = round(new_val, decimals)

                if new_val != current_val:
                    result.at[idx, column] = new_val
                    repairs += 1

            except (ValueError, TypeError):
                # Skip non-numeric values
                continue

        return result, {"repaired": repairs}

    def enforce_sum_equals(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce SUM_EQUALS constraint - sum of columns equals target column."""
        params = action.params
        sum_columns = params["sum_columns"]
        target_column = params["target_column"]
        tolerance = params.get("tolerance", 1e-6)

        # Validate columns exist
        missing_cols = [col for col in sum_columns + [target_column] if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        repairs = 0

        # Calculate sum of specified columns
        sum_values = result[sum_columns].sum(axis=1, skipna=True)
        target_values = pd.to_numeric(result[target_column], errors='coerce')

        # Find violations (where sum != target within tolerance)
        violations_mask = (abs(sum_values - target_values) > tolerance) & target_values.notna()
        repairs = violations_mask.sum()

        if repairs > 0:
            # Repair by setting target column to calculated sum
            result.loc[violations_mask, target_column] = sum_values[violations_mask]

        return result, {
            "repaired": repairs,
            "constraint": "SUM_EQUALS",
            "details": f"Fixed {repairs} sum mismatches (tolerance: {tolerance})"
        }

    def enforce_group_sum_equals(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce GROUP_SUM_EQUALS constraint - group-wise sum relationships."""
        params = action.params
        groupby_columns = params["groupby_columns"]
        sum_columns = params["sum_columns"]
        target_column = params["target_column"]
        tolerance = params.get("tolerance", 1e-6)

        # Validate columns exist
        all_columns = groupby_columns + sum_columns + [target_column]
        missing_cols = [col for col in all_columns if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        repairs = 0

        # Group and calculate sums
        for group_values, group_df in result.groupby(groupby_columns):
            group_indices = group_df.index

            # Calculate sum within group
            group_sum = group_df[sum_columns].sum(axis=1, skipna=True)
            target_values = pd.to_numeric(group_df[target_column], errors='coerce')

            # Find violations within this group
            violations_mask = (abs(group_sum - target_values) > tolerance) & target_values.notna()
            group_repairs = violations_mask.sum()

            if group_repairs > 0:
                # Repair by setting target to calculated group sum
                violation_indices = group_indices[violations_mask]
                result.loc[violation_indices, target_column] = group_sum[violations_mask].values
                repairs += group_repairs

        return result, {
            "repaired": repairs,
            "constraint": "GROUP_SUM_EQUALS",
            "details": f"Fixed {repairs} group sum mismatches (tolerance: {tolerance})"
        }

    def enforce_lag_relation_within_group(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce LAG_RELATION_WITHIN_GROUP constraint - relationships between current and lagged values."""
        params = action.params
        groupby_columns = params["groupby_columns"]
        target_column = params["target_column"]
        lag = params.get("lag", 1)
        operation = params.get("operation", "ge")  # ge, le, gt, lt, eq

        # Validate columns exist
        all_columns = groupby_columns + [target_column]
        missing_cols = [col for col in all_columns if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        result = df.copy()
        repairs = 0

        # Process each group
        for group_values, group_df in result.groupby(groupby_columns):
            if len(group_df) <= lag:
                continue  # Skip groups too small for lag operation

            group_indices = group_df.index
            current_values = pd.to_numeric(group_df[target_column], errors='coerce')

            # Calculate lagged values
            lagged_values = current_values.shift(lag)

            # Skip NaN values in lag comparison
            valid_mask = current_values.notna() & lagged_values.notna()

            if not valid_mask.any():
                continue

            # Apply operation check
            if operation == "ge":
                violations = (current_values < lagged_values) & valid_mask
            elif operation == "le":
                violations = (current_values > lagged_values) & valid_mask
            elif operation == "gt":
                violations = (current_values <= lagged_values) & valid_mask
            elif operation == "lt":
                violations = (current_values >= lagged_values) & valid_mask
            elif operation == "eq":
                violations = (current_values != lagged_values) & valid_mask
            else:
                continue

            group_repairs = violations.sum()

            if group_repairs > 0:
                # Repair by adjusting current values to satisfy relation
                violation_indices = group_indices[violations]

                for idx in violation_indices:
                    lag_idx_position = group_indices.get_loc(idx) - lag
                    if lag_idx_position >= 0:
                        lag_idx = group_indices[lag_idx_position]
                        lag_value = result.loc[lag_idx, target_column]

                        if pd.notna(lag_value):
                            if operation == "ge":
                                result.loc[idx, target_column] = lag_value
                            elif operation == "le":
                                result.loc[idx, target_column] = lag_value
                            elif operation == "gt":
                                result.loc[idx, target_column] = lag_value + 0.01  # Small increment
                            elif operation == "lt":
                                result.loc[idx, target_column] = lag_value - 0.01  # Small decrement
                            elif operation == "eq":
                                result.loc[idx, target_column] = lag_value

                repairs += group_repairs

        return result, {
            "repaired": repairs,
            "constraint": "LAG_RELATION_WITHIN_GROUP",
            "details": f"Fixed {repairs} lag relation violations (operation: {operation}, lag: {lag})"
        }

    def enforce_chained_inequality(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce CHAINED_INEQUALITY constraint - chained inequalities across multiple columns."""
        params = action.params
        columns = params["columns"]
        strict = params.get("strict", False)

        # Validate columns exist
        missing_cols = [col for col in columns if col not in df.columns]
        if missing_cols:
            return df, {"repaired": 0, "error": f"Missing columns: {missing_cols}"}

        if len(columns) < 2:
            return df, {"repaired": 0, "error": "Need at least 2 columns for chained inequality"}

        result = df.copy()
        repairs = 0

        # Convert all columns to numeric
        numeric_data = {}
        for col in columns:
            numeric_data[col] = pd.to_numeric(result[col], errors='coerce')

        # Check and repair chain violations row by row
        for idx in result.index:
            row_values = [numeric_data[col].loc[idx] for col in columns]

            # Skip rows with NaN values
            if any(pd.isna(val) for val in row_values):
                continue

            # Check if chain is violated
            violation_found = False
            for i in range(len(row_values) - 1):
                if strict:
                    if row_values[i] >= row_values[i + 1]:
                        violation_found = True
                        break
                else:
                    if row_values[i] > row_values[i + 1]:
                        violation_found = True
                        break

            if violation_found:
                # Repair by creating a proper chain
                # Start with the first value and create increasing sequence
                base_value = row_values[0]
                increment = 0.01 if strict else 0.0

                for i, col in enumerate(columns):
                    if i == 0:
                        continue  # Keep first value as is

                    new_value = base_value + (i * increment) + (i * 0.1)  # Small increments
                    result.loc[idx, col] = new_value

                repairs += 1

        return result, {
            "repaired": repairs,
            "constraint": "CHAINED_INEQUALITY",
            "details": f"Fixed {repairs} chain violations (strict: {strict})"
        }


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
        if action.constraint_name == "UNIQUE":
            modified_subset, stats = self.enforcer.enforce_unique(subset_df, action)
        elif action.constraint_name == "INEQUALITY":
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
        elif action.constraint_name == "CATEGORY_MAP":
            modified_subset, stats = self.enforcer.enforce_category_map(subset_df, action)
        elif action.constraint_name == "GLOBAL_PROPORTION_HARD":
            modified_subset, stats = self.enforcer.enforce_global_proportion_hard(subset_df, action)
        elif action.constraint_name == "COVERAGE_REQUIRED":
            modified_subset, stats = self.enforcer.enforce_coverage_required(subset_df, action)
        elif action.constraint_name == "GROUP_EXISTS_IN_SET":
            modified_subset, stats = self.enforcer.enforce_group_exists_in_set(subset_df, action)
        elif action.constraint_name == "FIXED_NULL_COMBINATIONS":
            modified_subset, stats = self.enforcer.enforce_fixed_null_combinations(subset_df, action)
        elif action.constraint_name == "DUPLICATE_POLICY":
            modified_subset, stats = self.enforcer.enforce_duplicate_policy(subset_df, action)
        elif action.constraint_name == "GROUP_ALL_DIFFERENT":
            modified_subset, stats = self.enforcer.enforce_group_all_different(subset_df, action)
        elif action.constraint_name == "AT_LEAST_ONE_TRUE":
            modified_subset, stats = self.enforcer.enforce_at_least_one_true(subset_df, action)
        elif action.constraint_name == "AT_MOST_ONE_TRUE":
            modified_subset, stats = self.enforcer.enforce_at_most_one_true(subset_df, action)
        elif action.constraint_name == "VALUE_NOT_IN_SET":
            modified_subset, stats = self.enforcer.enforce_value_not_in_set(subset_df, action)
        elif action.constraint_name == "LENGTH_PATTERN":
            modified_subset, stats = self.enforcer.enforce_length_pattern(subset_df, action)
        elif action.constraint_name == "DIFFERENCE_BOUND":
            modified_subset, stats = self.enforcer.enforce_difference_bound(subset_df, action)
        elif action.constraint_name == "TIME_GAP_RANGE":
            modified_subset, stats = self.enforcer.enforce_time_gap_range(subset_df, action)
        elif action.constraint_name == "MONOTONIC_WITHIN_GROUP":
            modified_subset, stats = self.enforcer.enforce_monotonic_within_group(subset_df, action)
        elif action.constraint_name == "GROUP_QUOTA":
            modified_subset, stats = self.enforcer.enforce_group_quota(subset_df, action)
        elif action.constraint_name == "PRECISION_STEP":
            modified_subset, stats = self.enforcer.enforce_precision_step(subset_df, action)
        elif action.constraint_name == "SUM_EQUALS":
            modified_subset, stats = self.enforcer.enforce_sum_equals(subset_df, action)
        elif action.constraint_name == "GROUP_SUM_EQUALS":
            modified_subset, stats = self.enforcer.enforce_group_sum_equals(subset_df, action)
        elif action.constraint_name == "LAG_RELATION_WITHIN_GROUP":
            modified_subset, stats = self.enforcer.enforce_lag_relation_within_group(subset_df, action)
        elif action.constraint_name == "CHAINED_INEQUALITY":
            modified_subset, stats = self.enforcer.enforce_chained_inequality(subset_df, action)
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

        correlation_id = "test_correlation_id"
        self.logger.info(
            self.logger,
            "constraint_enforcement_start",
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

            self.logger.info(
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
                    from ..shared.error_recovery import ErrorRecoveryManager, BANKING_RECOVERY_STRATEGIES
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
                        self.logger.info(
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
                        self.logger.info(
                            self.logger,
                            "constraint_repair_applied",
                            f"Constraint repairs applied: {action.constraint_name}",
                            constraint_name=action.constraint_name,
                            repairs_count=repairs,
                            severity=action.severity,
                            checksum=post_constraint_checksum,
                            stage=stage_num
                        )

                except Exception as e:
                    self.logger.info(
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
            self.logger.info(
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

        self.logger.info(
            self.logger,
            "constraint_enforcement_complete",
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