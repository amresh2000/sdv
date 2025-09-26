"""Drift evaluator for detecting distribution changes between real and synthetic data."""

import logging
from typing import Dict, List, Any, Tuple, Optional
import pandas as pd
import numpy as np
from scipy import stats
from scipy.spatial.distance import jensenshannon
import warnings


class DriftEvaluator:
    """Drift detection with KS test (numeric) and Jensen-Shannon divergence (categorical)."""

    def __init__(self, ks_threshold: float = 0.05, js_threshold: float = 0.3):
        """Initialize drift evaluator.

        Args:
            ks_threshold: P-value threshold for KS test (lower = more sensitive)
            js_threshold: Jensen-Shannon distance threshold (lower = more sensitive)
        """
        self.ks_threshold = ks_threshold
        self.js_threshold = js_threshold
        self.logger = logging.getLogger(__name__)

    def _calculate_ks_test(self, real_data: np.ndarray, synthetic_data: np.ndarray) -> Dict[str, Any]:
        """Calculate Kolmogorov-Smirnov test for numeric distributions.

        Args:
            real_data: Real data array
            synthetic_data: Synthetic data array

        Returns:
            Dictionary with KS test results
        """
        try:
            # Remove NaN values
            real_clean = real_data[~np.isnan(real_data)]
            synthetic_clean = synthetic_data[~np.isnan(synthetic_data)]

            if len(real_clean) == 0 or len(synthetic_clean) == 0:
                return {
                    "ks_statistic": 1.0,
                    "p_value": 0.0,
                    "drift_detected": True,
                    "error": "Insufficient data after cleaning"
                }

            # Perform KS test
            ks_statistic, p_value = stats.ks_2samp(real_clean, synthetic_clean)

            # Drift detected if p-value < threshold
            drift_detected = p_value < self.ks_threshold

            return {
                "ks_statistic": float(ks_statistic),
                "p_value": float(p_value),
                "drift_detected": drift_detected,
                "threshold": self.ks_threshold,
                "sample_size_real": len(real_clean),
                "sample_size_synthetic": len(synthetic_clean)
            }

        except Exception as e:
            self.logger.error(f"KS test failed: {str(e)}")
            return {
                "ks_statistic": 1.0,
                "p_value": 0.0,
                "drift_detected": True,
                "error": str(e)
            }

    def _calculate_jensen_shannon_divergence(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray
    ) -> Dict[str, Any]:
        """Calculate Jensen-Shannon divergence for categorical distributions.

        Args:
            real_data: Real data array
            synthetic_data: Synthetic data array

        Returns:
            Dictionary with JS divergence results
        """
        try:
            # Get unique categories from both datasets
            all_categories = np.unique(np.concatenate([real_data, synthetic_data]))

            if len(all_categories) <= 1:
                return {
                    "js_distance": 0.0,
                    "js_divergence": 0.0,
                    "drift_detected": False,
                    "error": "Insufficient categories for comparison"
                }

            # Calculate probability distributions
            real_counts = pd.Series(real_data).value_counts()
            synthetic_counts = pd.Series(synthetic_data).value_counts()

            # Align distributions to same categories
            real_probs = np.zeros(len(all_categories))
            synthetic_probs = np.zeros(len(all_categories))

            for i, category in enumerate(all_categories):
                real_probs[i] = real_counts.get(category, 0) / len(real_data)
                synthetic_probs[i] = synthetic_counts.get(category, 0) / len(synthetic_data)

            # Add small epsilon to avoid log(0) issues
            epsilon = 1e-10
            real_probs = real_probs + epsilon
            synthetic_probs = synthetic_probs + epsilon

            # Normalize to ensure probabilities sum to 1
            real_probs = real_probs / np.sum(real_probs)
            synthetic_probs = synthetic_probs / np.sum(synthetic_probs)

            # Calculate Jensen-Shannon distance
            js_distance = jensenshannon(real_probs, synthetic_probs)
            js_divergence = js_distance ** 2  # Square to get divergence from distance

            # Drift detected if distance > threshold
            drift_detected = js_distance > self.js_threshold

            return {
                "js_distance": float(js_distance),
                "js_divergence": float(js_divergence),
                "drift_detected": drift_detected,
                "threshold": self.js_threshold,
                "num_categories": len(all_categories),
                "sample_size_real": len(real_data),
                "sample_size_synthetic": len(synthetic_data)
            }

        except Exception as e:
            self.logger.error(f"Jensen-Shannon calculation failed: {str(e)}")
            return {
                "js_distance": 1.0,
                "js_divergence": 1.0,
                "drift_detected": True,
                "error": str(e)
            }

    def _detect_column_type(self, column_data: pd.Series) -> str:
        """Detect if column is numeric or categorical for drift testing.

        Args:
            column_data: Column data to analyze

        Returns:
            'numeric' or 'categorical'
        """
        if pd.api.types.is_numeric_dtype(column_data):
            # Check if it's actually categorical (low cardinality integers)
            unique_count = column_data.nunique()
            total_count = len(column_data.dropna())

            if unique_count <= 20 and unique_count / max(total_count, 1) < 0.1:
                return 'categorical'  # Low cardinality numeric treated as categorical
            else:
                return 'numeric'
        else:
            return 'categorical'

    def evaluate_drift(
        self,
        real_df: pd.DataFrame,
        synthetic_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Comprehensive drift evaluation across all columns.

        Args:
            real_df: Real training dataframe
            synthetic_df: Synthetic dataframe

        Returns:
            Complete drift evaluation report
        """
        self.logger.info("Starting comprehensive drift evaluation...")

        # Find common columns
        common_columns = list(set(real_df.columns) & set(synthetic_df.columns))
        if not common_columns:
            return {
                "drift_detected": False,
                "columns_analyzed": 0,
                "common_columns": [],
                "column_results": {},
                "summary": {
                    "numeric_columns_analyzed": 0,
                    "categorical_columns_analyzed": 0,
                    "columns_with_drift": 0,
                    "overall_drift_detected": False
                }
            }

        column_results = {}
        numeric_count = 0
        categorical_count = 0
        drift_count = 0

        for column in common_columns:
            self.logger.debug(f"Analyzing drift for column: {column}")

            # Extract column data
            real_column = real_df[column].dropna()
            synthetic_column = synthetic_df[column].dropna()

            if len(real_column) == 0 or len(synthetic_column) == 0:
                column_results[column] = {
                    "type": "unknown",
                    "drift_detected": True,
                    "error": "No data available after removing nulls"
                }
                drift_count += 1
                continue

            # Detect column type
            column_type = self._detect_column_type(real_column)

            if column_type == 'numeric':
                # Perform KS test
                result = self._calculate_ks_test(
                    real_column.values,
                    synthetic_column.values
                )
                result["type"] = "numeric"
                result["test_method"] = "kolmogorov_smirnov"
                numeric_count += 1

            else:  # categorical
                # Perform Jensen-Shannon divergence test
                result = self._calculate_jensen_shannon_divergence(
                    real_column.values,
                    synthetic_column.values
                )
                result["type"] = "categorical"
                result["test_method"] = "jensen_shannon"
                categorical_count += 1

            column_results[column] = result

            if result.get("drift_detected", False):
                drift_count += 1
                self.logger.warning(f"Drift detected in column '{column}' ({column_type})")

        # Calculate overall drift assessment
        overall_drift_detected = drift_count > 0
        drift_percentage = (drift_count / len(common_columns)) * 100 if common_columns else 0

        drift_report = {
            "drift_detected": overall_drift_detected,
            "columns_analyzed": len(common_columns),
            "common_columns": common_columns,
            "column_results": column_results,
            "summary": {
                "numeric_columns_analyzed": numeric_count,
                "categorical_columns_analyzed": categorical_count,
                "columns_with_drift": drift_count,
                "drift_percentage": drift_percentage,
                "overall_drift_detected": overall_drift_detected
            },
            "thresholds": {
                "ks_threshold": self.ks_threshold,
                "js_threshold": self.js_threshold
            }
        }

        if overall_drift_detected:
            self.logger.warning(f"✗ Drift detected in {drift_count}/{len(common_columns)} columns ({drift_percentage:.1f}%)")
        else:
            self.logger.info(f"✓ No drift detected across {len(common_columns)} columns")

        return drift_report

    def get_drift_summary(self, drift_report: Dict[str, Any]) -> Dict[str, Any]:
        """Extract key drift metrics for reporting.

        Args:
            drift_report: Full drift evaluation report

        Returns:
            Simplified drift summary for integration
        """
        summary = drift_report.get("summary", {})

        return {
            "drift_detected": drift_report.get("drift_detected", False),
            "columns_analyzed": drift_report.get("columns_analyzed", 0),
            "columns_with_drift": summary.get("columns_with_drift", 0),
            "drift_percentage": summary.get("drift_percentage", 0.0),
            "numeric_columns": summary.get("numeric_columns_analyzed", 0),
            "categorical_columns": summary.get("categorical_columns_analyzed", 0),
            "worst_drift_columns": self._get_worst_drift_columns(drift_report),
            "thresholds": drift_report.get("thresholds", {})
        }

    def _get_worst_drift_columns(self, drift_report: Dict[str, Any], top_n: int = 3) -> List[Dict[str, Any]]:
        """Get columns with worst drift for summary reporting.

        Args:
            drift_report: Full drift evaluation report
            top_n: Number of worst columns to return

        Returns:
            List of worst drift columns with metrics
        """
        column_results = drift_report.get("column_results", {})

        # Collect drift scores for sorting
        drift_scores = []

        for column, result in column_results.items():
            if not result.get("drift_detected", False):
                continue

            if result.get("type") == "numeric":
                # Use 1 - p_value as drift score (higher = worse)
                score = 1.0 - result.get("p_value", 1.0)
                metric_name = "p_value"
                metric_value = result.get("p_value", 1.0)
            else:  # categorical
                # Use JS distance as drift score
                score = result.get("js_distance", 0.0)
                metric_name = "js_distance"
                metric_value = result.get("js_distance", 0.0)

            drift_scores.append({
                "column": column,
                "type": result.get("type", "unknown"),
                "score": score,
                "metric_name": metric_name,
                "metric_value": metric_value,
                "test_method": result.get("test_method", "unknown")
            })

        # Sort by score (descending) and return top N
        drift_scores.sort(key=lambda x: x["score"], reverse=True)
        return drift_scores[:top_n]