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
            "RANGE_CONST_PROG": (1, 4),
            "SIGN_CONSTRAINT_PROG": (1, 5),

            "INEQUALITY": (2, 1),
            "INEQUALITY_PROG": (2, 2),
            "RANGE_BETWEEN_COLS": (2, 3),
            "TIME_GAP_RANGE": (2, 4),
            "CHAINED_INEQUALITY": (2, 5),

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
            mask = self._apply_when_conditions(df, action.when_conditions)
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