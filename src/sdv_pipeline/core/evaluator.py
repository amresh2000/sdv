"""CSR calculation and constraint evaluation."""

import logging
from typing import Dict, List, Any, Tuple
import pandas as pd
import numpy as np

from .compiler import EnforcementAction
from ..models.constraints import ConstraintSpec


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
            else:
                self.logger.warning(f"CSR evaluation not implemented for {action.constraint_name}")
                return 1.0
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

        report = {
            "constraint_results": constraint_results,
            "summary": {
                "total_constraints": len(actions),
                "hard_constraints_passed": hard_constraints_passed,
                "hard_constraints_failed": hard_constraints_failed,
                "soft_constraints_passed": soft_constraints_passed,
                "soft_constraints_failed": soft_constraints_failed,
                "overall_passed": overall_passed,
                "csr_threshold": csr_threshold
            }
        }

        if overall_passed:
            self.logger.info(f"✓ All HARD constraints passed CSR threshold ({csr_threshold})")
        else:
            self.logger.warning(f"✗ {hard_constraints_failed} HARD constraints failed CSR threshold")

        return report