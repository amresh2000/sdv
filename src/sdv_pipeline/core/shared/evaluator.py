"""CSR calculation and constraint evaluation."""

import logging
from typing import Dict, List, Any, Tuple
import pandas as pd
import numpy as np

from ..constraints.compiler import EnforcementAction
from ...models.constraints import ConstraintSpec


class ConstraintSatisfactionEvaluator:
    """Calculate Constraint Satisfaction Rate (CSR) per constraint."""

    def __init__(self):
        """Initialize evaluator."""
        self.logger = logging.getLogger(__name__)

    def _check_when_conditions(self, df: pd.DataFrame, when_conditions: List[Dict[str, Any]]) -> pd.Series:
        """Check which rows meet when conditions.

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

    def _evaluate_inequality_csr(self, df: pd.DataFrame, action: EnforcementAction) -> float:
        """Evaluate CSR for INEQUALITY constraint.

        Args:
            df: Dataframe to evaluate
            action: Enforcement action

        Returns:
            CSR (0.0 to 1.0)
        """
        params = action.params
        low_col = params["low"]
        high_col = params["high"]
        strict = params.get("strict", False)

        if low_col not in df.columns or high_col not in df.columns:
            return 0.0

        # Apply when conditions if present
        if action.when_conditions:
            applicable_mask = self._check_when_conditions(df, action.when_conditions)
            applicable_df = df[applicable_mask]
        else:
            applicable_df = df

        if applicable_df.empty:
            return 1.0

        satisfied_count = 0
        total_count = 0

        for _, row in applicable_df.iterrows():
            low_val = row[low_col]
            high_val = row[high_col]

            # Skip null values
            if pd.isna(low_val) or pd.isna(high_val):
                continue

            total_count += 1

            if strict:
                if low_val < high_val:
                    satisfied_count += 1
            else:
                if low_val <= high_val:
                    satisfied_count += 1

        return satisfied_count / total_count if total_count > 0 else 1.0

    def _evaluate_fixed_increments_csr(self, df: pd.DataFrame, action: EnforcementAction) -> float:
        """Evaluate CSR for FIXED_INCREMENTS constraint.

        Args:
            df: Dataframe to evaluate
            action: Enforcement action

        Returns:
            CSR (0.0 to 1.0)
        """
        params = action.params
        column = params["column"]
        increment = params["increment"]

        if column not in df.columns:
            return 0.0

        # Apply when conditions if present
        if action.when_conditions:
            applicable_mask = self._check_when_conditions(df, action.when_conditions)
            applicable_df = df[applicable_mask]
        else:
            applicable_df = df

        if applicable_df.empty:
            return 1.0

        satisfied_count = 0
        total_count = 0

        for value in applicable_df[column]:
            if pd.isna(value):
                continue

            total_count += 1

            # Check if value is a multiple of increment (within floating point precision)
            remainder = value % increment
            if abs(remainder) < 1e-10 or abs(remainder - increment) < 1e-10:
                satisfied_count += 1

        return satisfied_count / total_count if total_count > 0 else 1.0

    def _evaluate_one_hot_encoding_csr(self, df: pd.DataFrame, action: EnforcementAction) -> float:
        """Evaluate CSR for ONE_HOT_ENCODING constraint.

        Args:
            df: Dataframe to evaluate
            action: Enforcement action

        Returns:
            CSR (0.0 to 1.0)
        """
        params = action.params
        columns = params["columns"]
        exactly_one = params.get("exactly_one", True)

        # Check if columns exist
        existing_cols = [col for col in columns if col in df.columns]
        if not existing_cols:
            return 0.0

        # Apply when conditions if present
        if action.when_conditions:
            applicable_mask = self._check_when_conditions(df, action.when_conditions)
            applicable_df = df[applicable_mask]
        else:
            applicable_df = df

        if applicable_df.empty:
            return 1.0

        satisfied_count = 0
        total_count = len(applicable_df)

        for _, row in applicable_df.iterrows():
            # Count active columns
            active_count = 0
            for col in existing_cols:
                val = row[col]
                if not pd.isna(val) and val != 0:
                    active_count += 1

            if exactly_one:
                if active_count == 1:
                    satisfied_count += 1
            else:
                # At least one should be active
                if active_count >= 1:
                    satisfied_count += 1

        return satisfied_count / total_count if total_count > 0 else 1.0

    def _evaluate_sign_constraint_csr(self, df: pd.DataFrame, action: EnforcementAction) -> float:
        """Evaluate CSR for SIGN_CONSTRAINT.

        Args:
            df: Dataframe to evaluate
            action: Enforcement action

        Returns:
            CSR (0.0 to 1.0)
        """
        params = action.params
        column = params["column"]
        sign = params["sign"]

        if column not in df.columns:
            return 0.0

        # Apply when conditions if present
        if action.when_conditions:
            applicable_mask = self._check_when_conditions(df, action.when_conditions)
            applicable_df = df[applicable_mask]
        else:
            applicable_df = df

        if applicable_df.empty:
            return 1.0

        satisfied_count = 0
        total_count = 0

        for value in applicable_df[column]:
            if pd.isna(value):
                continue

            total_count += 1

            if sign == "nonneg" and value >= 0:
                satisfied_count += 1
            elif sign == "nonpos" and value <= 0:
                satisfied_count += 1
            elif sign == "pos" and value > 0:
                satisfied_count += 1

        return satisfied_count / total_count if total_count > 0 else 1.0

    def evaluate_constraint_csr(self, df: pd.DataFrame, action: EnforcementAction) -> float:
        """Evaluate CSR for a specific constraint.

        Args:
            df: Dataframe to evaluate
            action: Enforcement action

        Returns:
            CSR (0.0 to 1.0)
        """
        try:
            if action.constraint_name == "INEQUALITY":
                return self._evaluate_inequality_csr(df, action)
            elif action.constraint_name == "FIXED_INCREMENTS":
                return self._evaluate_fixed_increments_csr(df, action)
            elif action.constraint_name == "ONE_HOT_ENCODING":
                return self._evaluate_one_hot_encoding_csr(df, action)
            elif action.constraint_name == "SIGN_CONSTRAINT":
                return self._evaluate_sign_constraint_csr(df, action)
            elif action.constraint_name == "UNIQUE":
                return self._evaluate_unique_csr(df, action)
            elif action.constraint_name == "GROUP_CARDINALITY":
                return self._evaluate_group_cardinality_csr(df, action)
            elif action.constraint_name == "GROUP_SAME_VALUES":
                return self._evaluate_group_same_values_csr(df, action)
            elif action.constraint_name == "SCALAR_RANGE":
                return self._evaluate_scalar_range_csr(df, action)
            elif action.constraint_name == "VALUE_IN_SET":
                return self._evaluate_value_in_set_csr(df, action)
            elif action.constraint_name == "REGEX_MATCH":
                return self._evaluate_regex_match_csr(df, action)
            else:
                self.logger.warning(f"CSR evaluation not implemented for {action.constraint_name}")
                return 0.0  # Return 0.0 for missing implementations to properly indicate failure
        except Exception as e:
            self.logger.error(f"Error evaluating CSR for {action.constraint_name}: {str(e)}")
            return 0.0

    def evaluate_all_constraints(
        self,
        df: pd.DataFrame,
        actions: List[EnforcementAction],
        csr_threshold: float = 0.995
    ) -> Dict[str, Any]:
        """Evaluate CSR for all constraints.

        Args:
            df: Dataframe to evaluate
            actions: List of enforcement actions
            csr_threshold: Minimum CSR threshold for HARD constraints

        Returns:
            Evaluation report with CSR per constraint and pass/fail status
        """
        self.logger.info("Evaluating constraint satisfaction rates...")

        constraint_results = {}
        hard_constraints_passed = 0
        hard_constraints_failed = 0
        soft_constraints_passed = 0
        soft_constraints_failed = 0

        for action in actions:
            csr = self.evaluate_constraint_csr(df, action)

            constraint_key = f"{action.constraint_name}_{action.severity}"

            passed = csr >= csr_threshold

            constraint_results[constraint_key] = {
                "constraint_name": action.constraint_name,
                "severity": action.severity,
                "csr": csr,
                "threshold": csr_threshold,
                "passed": passed,
                "params": action.params
            }

            if action.severity == "HARD":
                if passed:
                    hard_constraints_passed += 1
                else:
                    hard_constraints_failed += 1
            else:
                if passed:
                    soft_constraints_passed += 1
                else:
                    soft_constraints_failed += 1

            status = "✓" if passed else "✗"
            self.logger.info(f"  {action.constraint_name} ({action.severity}): CSR={csr:.4f} {status}")

        # Overall pass/fail determination
        overall_passed = hard_constraints_failed == 0

        # Calculate overall compliance rate
        total_constraints = len(actions)
        total_passed = hard_constraints_passed + soft_constraints_passed
        overall_compliance = total_passed / total_constraints if total_constraints > 0 else 0.0

        report = {
            "constraint_results": constraint_results,
            "overall_compliance": overall_compliance,
            "summary": {
                "total_constraints": len(actions),
                "hard_constraints_passed": hard_constraints_passed,
                "hard_constraints_failed": hard_constraints_failed,
                "soft_constraints_passed": soft_constraints_passed,
                "soft_constraints_failed": soft_constraints_failed,
                "overall_passed": overall_passed,
                "overall_compliance": overall_compliance,
                "csr_threshold": csr_threshold
            }
        }

        if overall_passed:
            self.logger.info(f"✓ All HARD constraints passed CSR threshold ({csr_threshold})")
        else:
            self.logger.warning(f"✗ {hard_constraints_failed} HARD constraints failed CSR threshold")

        return report

    def _evaluate_unique_csr(self, df: pd.DataFrame, action: EnforcementAction) -> float:
        """Evaluate CSR for UNIQUE constraint."""
        try:
            column_names = action.params.get('column_names', [])
            if not column_names:
                return 0.0

            total_violations = 0
            total_rows = len(df)

            for column in column_names:
                if column in df.columns:
                    duplicates = df[column].duplicated().sum()
                    total_violations += duplicates

            if total_rows == 0:
                return 1.0

            violation_rate = total_violations / total_rows
            return max(0.0, 1.0 - violation_rate)
        except Exception as e:
            self.logger.error(f"Error evaluating UNIQUE CSR: {e}")
            return 0.0

    def _evaluate_group_cardinality_csr(self, df: pd.DataFrame, action: EnforcementAction) -> float:
        """Evaluate CSR for GROUP_CARDINALITY constraint."""
        try:
            groupby_columns = action.params.get('groupby_columns', [])
            target_cardinality = action.params.get('cardinality', 2)

            if not groupby_columns or not all(col in df.columns for col in groupby_columns):
                return 0.0

            group_counts = df.groupby(groupby_columns).size()
            correct_cardinality = (group_counts == target_cardinality).sum()
            total_groups = len(group_counts)

            if total_groups == 0:
                return 1.0

            return correct_cardinality / total_groups
        except Exception as e:
            self.logger.error(f"Error evaluating GROUP_CARDINALITY CSR: {e}")
            return 0.0

    def _evaluate_group_same_values_csr(self, df: pd.DataFrame, action: EnforcementAction) -> float:
        """Evaluate CSR for GROUP_SAME_VALUES constraint."""
        try:
            groupby_columns = action.params.get('groupby_columns', [])
            target_columns = action.params.get('target_columns', [])

            if not groupby_columns or not target_columns:
                return 0.0

            if not all(col in df.columns for col in groupby_columns + target_columns):
                return 0.0

            violations = 0
            total_groups = 0

            for _, group in df.groupby(groupby_columns):
                total_groups += 1
                for target_col in target_columns:
                    if target_col in group.columns:
                        unique_values = group[target_col].nunique()
                        if unique_values > 1:
                            violations += 1

            if total_groups == 0:
                return 1.0

            max_possible_violations = total_groups * len(target_columns)
            violation_rate = violations / max_possible_violations
            return max(0.0, 1.0 - violation_rate)
        except Exception as e:
            self.logger.error(f"Error evaluating GROUP_SAME_VALUES CSR: {e}")
            return 0.0

    def _evaluate_scalar_range_csr(self, df: pd.DataFrame, action: EnforcementAction) -> float:
        """Evaluate CSR for SCALAR_RANGE constraint."""
        try:
            column = action.params.get('column')
            min_value = action.params.get('min_value')
            max_value = action.params.get('max_value')

            if not column or column not in df.columns:
                return 0.0

            col_data = df[column]
            if len(col_data) == 0:
                return 1.0

            violations = 0
            if min_value is not None:
                violations += (col_data < min_value).sum()
            if max_value is not None:
                violations += (col_data > max_value).sum()

            violation_rate = violations / len(col_data)
            return max(0.0, 1.0 - violation_rate)
        except Exception as e:
            self.logger.error(f"Error evaluating SCALAR_RANGE CSR: {e}")
            return 0.0

    def _evaluate_value_in_set_csr(self, df: pd.DataFrame, action: EnforcementAction) -> float:
        """Evaluate CSR for VALUE_IN_SET constraint."""
        try:
            column = action.params.get('column')
            value_set = action.params.get('value_set', [])

            if not column or column not in df.columns or not value_set:
                return 0.0

            col_data = df[column]
            if len(col_data) == 0:
                return 1.0

            valid_values = col_data.isin(value_set).sum()
            return valid_values / len(col_data)
        except Exception as e:
            self.logger.error(f"Error evaluating VALUE_IN_SET CSR: {e}")
            return 0.0

    def _evaluate_regex_match_csr(self, df: pd.DataFrame, action: EnforcementAction) -> float:
        """Evaluate CSR for REGEX_MATCH constraint."""
        try:
            import re
            column = action.params.get('column')
            pattern = action.params.get('pattern')

            if not column or column not in df.columns or not pattern:
                return 0.0

            col_data = df[column].astype(str)
            if len(col_data) == 0:
                return 1.0

            matches = col_data.str.match(pattern).sum()
            return matches / len(col_data)
        except Exception as e:
            self.logger.error(f"Error evaluating REGEX_MATCH CSR: {e}")
            return 0.0