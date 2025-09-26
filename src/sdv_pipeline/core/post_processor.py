"""10-stage post-processing engine for constraint enforcement."""

import logging
from typing import Dict, List, Any, Tuple, Optional
import pandas as pd
import numpy as np

from .compiler import EnforcementAction


class ConstraintEnforcer:
    """Individual constraint enforcement methods."""

    def __init__(self, seed: int = 42):
        """Initialize enforcer.

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        self.logger = logging.getLogger(__name__)
        np.random.seed(seed)

    def enforce_inequality(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce INEQUALITY constraint with epsilon nudging.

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

        repairs = 0
        epsilon = 1e-6

        for idx in df.index:
            low_val = df.at[idx, low_col]
            high_val = df.at[idx, high_col]

            # Skip if either value is null
            if pd.isna(low_val) or pd.isna(high_val):
                continue

            violation = False
            if strict:
                violation = low_val >= high_val
            else:
                violation = low_val > high_val

            if violation:
                # Minimal change repair
                if strict:
                    # Ensure low < high
                    mid_val = (low_val + high_val) / 2
                    df.at[idx, low_col] = mid_val - epsilon
                    df.at[idx, high_col] = mid_val + epsilon
                else:
                    # Ensure low <= high
                    mid_val = (low_val + high_val) / 2
                    df.at[idx, low_col] = mid_val
                    df.at[idx, high_col] = mid_val

                repairs += 1

        return df, {"repaired": repairs}

    def enforce_fixed_increments(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce FIXED_INCREMENTS constraint.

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

        repairs = 0

        for idx in df.index:
            value = df.at[idx, column]

            if pd.isna(value):
                continue

            # Round to nearest increment
            rounded_value = round(value / increment) * increment
            if abs(value - rounded_value) > 1e-10:  # Avoid floating point precision issues
                df.at[idx, column] = rounded_value
                repairs += 1

        return df, {"repaired": repairs}

    def enforce_one_hot_encoding(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce ONE_HOT_ENCODING constraint.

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

        repairs = 0

        for idx in df.index:
            # Get values for this row
            values = []
            for col in existing_cols:
                val = df.at[idx, col]
                if pd.isna(val):
                    val = 0
                values.append(int(val))

            active_count = sum(values)

            if exactly_one:
                if active_count != 1:
                    # Fix by setting exactly one column to 1, others to 0
                    # Choose randomly or first column
                    chosen_idx = np.random.randint(0, len(existing_cols))
                    for i, col in enumerate(existing_cols):
                        df.at[idx, col] = 1 if i == chosen_idx else 0
                    repairs += 1
            else:
                # At least one should be active
                if active_count == 0:
                    # Set first column to 1
                    df.at[idx, existing_cols[0]] = 1
                    repairs += 1

        return df, {"repaired": repairs}

    def enforce_sign_constraint(self, df: pd.DataFrame, action: EnforcementAction) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Enforce SIGN_CONSTRAINT.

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

        repairs = 0

        for idx in df.index:
            value = df.at[idx, column]

            if pd.isna(value):
                continue

            violation = False
            if sign == "nonneg" and value < 0:
                df.at[idx, column] = abs(value)
                violation = True
            elif sign == "nonpos" and value > 0:
                df.at[idx, column] = -abs(value)
                violation = True
            elif sign == "pos" and value <= 0:
                df.at[idx, column] = abs(value) if value != 0 else 1
                violation = True

            if violation:
                repairs += 1

        return df, {"repaired": repairs}


class PostProcessor:
    """10-stage post-processing engine for constraint enforcement."""

    def __init__(self, seed: int = 42):
        """Initialize post-processor.

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        self.enforcer = ConstraintEnforcer(seed)
        self.logger = logging.getLogger(__name__)

        # Define the 10 enforcement stages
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
        else:
            # Unsupported constraint for now
            return df, {"repaired": 0, "note": f"Unsupported constraint: {action.constraint_name}"}

        # Merge changes back to original dataframe if when conditions were used
        if mask is not None:
            df.update(modified_subset)
            return df, stats
        else:
            return modified_subset, stats

    def process(self, df: pd.DataFrame, actions: List[EnforcementAction]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Apply 10-stage constraint enforcement.

        Args:
            df: Input dataframe
            actions: List of enforcement actions

        Returns:
            Tuple of (processed_df, processing_report)
        """
        self.logger.info("Starting 10-stage post-processing...")

        # Group actions by stage
        stages = {}
        for action in actions:
            if action.stage not in stages:
                stages[action.stage] = []
            stages[action.stage].append(action)

        # Process report
        report = {
            "stages_processed": [],
            "total_repairs": 0,
            "constraint_stats": {}
        }

        modified_df = df.copy()

        # Process each stage in order
        for stage_num in sorted(stages.keys()):
            stage_actions = stages[stage_num]
            stage_name = self.stage_names.get(stage_num, f"Stage {stage_num}")

            self.logger.info(f"Processing {stage_name} (Stage {stage_num}): {len(stage_actions)} constraints")

            stage_repairs = 0

            for action in stage_actions:
                try:
                    modified_df, constraint_stats = self._enforce_constraint(modified_df, action)

                    repairs = constraint_stats.get("repaired", 0)
                    stage_repairs += repairs

                    # Record constraint statistics
                    constraint_key = f"{action.constraint_name}_{action.severity}"
                    report["constraint_stats"][constraint_key] = constraint_stats

                    if repairs > 0:
                        self.logger.info(f"  {action.constraint_name}: {repairs} repairs")

                except Exception as e:
                    self.logger.error(f"Failed to enforce {action.constraint_name}: {str(e)}")
                    report["constraint_stats"][f"{action.constraint_name}_ERROR"] = {"error": str(e)}

            report["stages_processed"].append({
                "stage": stage_num,
                "name": stage_name,
                "constraints": len(stage_actions),
                "repairs": stage_repairs
            })

            report["total_repairs"] += stage_repairs
            self.logger.info(f"Stage {stage_num} completed: {stage_repairs} total repairs")

        self.logger.info(f"Post-processing completed: {report['total_repairs']} total repairs across {len(report['stages_processed'])} stages")

        return modified_df, report