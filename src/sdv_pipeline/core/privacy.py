"""Privacy engine for duplicate detection and distance validation."""

import logging
import re
from typing import Dict, List, Any, Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances


class PrivacyEngine:
    """Privacy validation with duplicate detection and k-NN distance checking."""

    def __init__(self, min_nn_distance: float = 0.1, distance_columns: Optional[List[str]] = None):
        """Initialize privacy engine.

        Args:
            min_nn_distance: Minimum nearest neighbor distance threshold
            distance_columns: Specific columns to use for distance calculation (auto-detect if None)
        """
        self.min_nn_distance = min_nn_distance
        self.distance_columns = distance_columns
        self.logger = logging.getLogger(__name__)

    def _detect_pii_patterns(self, synthetic_df: pd.DataFrame, faker_providers: Dict[str, str]) -> Dict[str, Any]:
        """Scan for PII patterns in synthetic data.

        Args:
            synthetic_df: Synthetic dataframe
            faker_providers: Dictionary mapping column names to faker providers

        Returns:
            Dictionary with PII scan results
        """
        pii_scan_results = {
            "columns_scanned": len(faker_providers),
            "violations": [],
            "compliant_columns": []
        }

        for column, provider in faker_providers.items():
            if column not in synthetic_df.columns:
                continue

            violations = []
            sample_values = synthetic_df[column].dropna().head(20).tolist()

            if provider == "email":
                # Check that emails match faker pattern (not real emails from training)
                email_pattern = r'^[a-zA-Z0-9._%+-]+@example\.(com|org|net)$'
                for value in sample_values:
                    if not re.match(email_pattern, str(value)):
                        violations.append(f"Non-faker email pattern: {value}")

            elif provider == "phone_number":
                # Check phone number patterns
                phone_pattern = r'^555-\d{4}$'
                for value in sample_values:
                    if not re.match(phone_pattern, str(value)):
                        violations.append(f"Non-faker phone pattern: {value}")

            elif provider == "credit_card_number":
                # Check credit card patterns (should be fake)
                cc_pattern = r'^\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}$'
                for value in sample_values:
                    if not re.match(cc_pattern, str(value)):
                        violations.append(f"Non-faker CC pattern: {value}")

            if violations:
                pii_scan_results["violations"].extend([
                    {"column": column, "provider": provider, "violation": v} for v in violations
                ])
            else:
                pii_scan_results["compliant_columns"].append({
                    "column": column,
                    "provider": provider,
                    "samples_checked": len(sample_values)
                })

        return pii_scan_results

    def _find_exact_duplicates(self, real_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> Dict[str, Any]:
        """Find exact duplicate rows between real and synthetic data.

        Args:
            real_df: Real training dataframe
            synthetic_df: Synthetic dataframe

        Returns:
            Dictionary with duplicate detection results
        """
        self.logger.info("Checking for exact duplicates against real data...")

        # Align columns
        common_columns = list(set(real_df.columns) & set(synthetic_df.columns))
        if not common_columns:
            return {
                "duplicates_found": 0,
                "duplicate_rows": [],
                "total_synthetic_rows": len(synthetic_df),
                "columns_compared": 0
            }

        # Compare only common columns
        real_subset = real_df[common_columns]
        synthetic_subset = synthetic_df[common_columns]

        # Find exact matches
        duplicates = []
        for idx, synthetic_row in synthetic_subset.iterrows():
            # Check if this synthetic row exists in real data
            matches = real_subset.eq(synthetic_row).all(axis=1)
            if matches.any():
                real_match_indices = real_subset[matches].index.tolist()
                duplicates.append({
                    "synthetic_row_index": idx,
                    "real_row_indices": real_match_indices,
                    "duplicate_data": synthetic_row.to_dict()
                })

        self.logger.info(f"Found {len(duplicates)} exact duplicates out of {len(synthetic_df)} synthetic rows")

        return {
            "duplicates_found": len(duplicates),
            "duplicate_rows": duplicates,
            "total_synthetic_rows": len(synthetic_df),
            "columns_compared": len(common_columns),
            "comparison_columns": common_columns
        }

    def _select_distance_columns(self, df: pd.DataFrame) -> List[str]:
        """Select appropriate columns for distance calculation.

        Args:
            df: Dataframe to analyze

        Returns:
            List of column names suitable for distance calculation
        """
        if self.distance_columns:
            # Use explicitly specified columns
            return [col for col in self.distance_columns if col in df.columns]

        # Auto-select numeric columns and low-cardinality categorical
        distance_cols = []

        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                # Include all numeric columns
                distance_cols.append(col)
            elif pd.api.types.is_categorical_dtype(df[col]) or df[col].dtype == 'object':
                # Include categorical columns with reasonable cardinality
                unique_count = df[col].nunique()
                total_count = len(df[col].dropna())
                if unique_count <= 20 and unique_count > 1 and total_count > 0:
                    distance_cols.append(col)

        return distance_cols

    def _prepare_data_for_distance(self, df: pd.DataFrame, columns: List[str]) -> np.ndarray:
        """Prepare dataframe for distance calculation.

        Args:
            df: Input dataframe
            columns: Columns to use

        Returns:
            Normalized numpy array for distance calculation
        """
        if not columns:
            return np.array([]).reshape(len(df), 0)

        # Extract and process columns
        data_list = []

        for col in columns:
            if col not in df.columns:
                continue

            series = df[col].copy()

            if pd.api.types.is_numeric_dtype(series):
                # Handle numeric columns
                series = series.fillna(series.median())
                data_list.append(series.values.reshape(-1, 1))

            else:
                # Handle categorical columns with one-hot encoding
                series = series.fillna('__MISSING__')
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                try:
                    encoded = le.fit_transform(series.astype(str))
                    data_list.append(encoded.reshape(-1, 1))
                except:
                    # Fallback: use hash of string values
                    encoded = [hash(str(val)) % 10000 for val in series]
                    data_list.append(np.array(encoded).reshape(-1, 1))

        if not data_list:
            return np.array([]).reshape(len(df), 0)

        # Combine all columns
        combined_data = np.hstack(data_list)

        # Normalize the data
        scaler = StandardScaler()
        try:
            normalized_data = scaler.fit_transform(combined_data)
        except:
            # Fallback if scaling fails
            normalized_data = combined_data

        return normalized_data

    def _calculate_nn_distances(
        self,
        real_df: pd.DataFrame,
        synthetic_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Calculate nearest neighbor distances between synthetic and real data.

        Args:
            real_df: Real training dataframe
            synthetic_df: Synthetic dataframe

        Returns:
            Dictionary with distance calculation results
        """
        self.logger.info("Calculating nearest neighbor distances...")

        # Select columns for distance calculation
        distance_columns = self._select_distance_columns(real_df)

        if not distance_columns:
            return {
                "min_distance": float('inf'),
                "mean_distance": float('inf'),
                "distances_below_threshold": 0,
                "total_synthetic_rows": len(synthetic_df),
                "distance_columns": [],
                "threshold": self.min_nn_distance
            }

        self.logger.info(f"Using {len(distance_columns)} columns for distance calculation: {distance_columns}")

        # Prepare data
        real_data = self._prepare_data_for_distance(real_df, distance_columns)
        synthetic_data = self._prepare_data_for_distance(synthetic_df, distance_columns)

        if real_data.shape[1] == 0 or synthetic_data.shape[1] == 0:
            return {
                "min_distance": float('inf'),
                "mean_distance": float('inf'),
                "distances_below_threshold": 0,
                "total_synthetic_rows": len(synthetic_df),
                "distance_columns": distance_columns,
                "threshold": self.min_nn_distance
            }

        # Calculate nearest neighbor distances
        try:
            # Use k=1 for nearest neighbor
            nbrs = NearestNeighbors(n_neighbors=1, algorithm='auto', metric='euclidean')
            nbrs.fit(real_data)

            # Find distances from synthetic to real data
            distances, indices = nbrs.kneighbors(synthetic_data)
            distances = distances.flatten()

            # Calculate statistics
            min_distance = float(np.min(distances))
            mean_distance = float(np.mean(distances))
            distances_below_threshold = int(np.sum(distances < self.min_nn_distance))

            self.logger.info(f"NN Distance stats: min={min_distance:.4f}, mean={mean_distance:.4f}, below_threshold={distances_below_threshold}")

            return {
                "min_distance": min_distance,
                "mean_distance": mean_distance,
                "distances_below_threshold": distances_below_threshold,
                "total_synthetic_rows": len(synthetic_df),
                "distance_columns": distance_columns,
                "threshold": self.min_nn_distance,
                "individual_distances": distances.tolist()[:100]  # Store first 100 for analysis
            }

        except Exception as e:
            self.logger.error(f"Error calculating NN distances: {str(e)}")
            return {
                "min_distance": 0.0,
                "mean_distance": 0.0,
                "distances_below_threshold": len(synthetic_df),
                "total_synthetic_rows": len(synthetic_df),
                "distance_columns": distance_columns,
                "threshold": self.min_nn_distance,
                "error": str(e)
            }

    def validate_privacy(
        self,
        real_df: pd.DataFrame,
        synthetic_df: pd.DataFrame,
        faker_providers: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """Comprehensive privacy validation.

        Args:
            real_df: Real training dataframe
            synthetic_df: Synthetic dataframe
            faker_providers: Dictionary mapping column names to faker providers

        Returns:
            Complete privacy validation report
        """
        self.logger.info("Starting comprehensive privacy validation...")

        # 1. Exact duplicate detection
        duplicate_results = self._find_exact_duplicates(real_df, synthetic_df)

        # 2. k-NN distance validation
        distance_results = self._calculate_nn_distances(real_df, synthetic_df)

        # 3. PII pattern validation
        pii_results = self._detect_pii_patterns(synthetic_df, faker_providers or {})

        # 4. Overall privacy assessment
        privacy_passed = (
            duplicate_results["duplicates_found"] == 0 and
            distance_results["min_distance"] >= self.min_nn_distance
        )

        privacy_report = {
            "privacy_passed": privacy_passed,
            "duplicate_detection": duplicate_results,
            "nn_distance_validation": distance_results,
            "pii_scan": pii_results,
            "summary": {
                "exact_duplicates": duplicate_results["duplicates_found"],
                "min_nn_distance": distance_results["min_distance"],
                "nn_threshold": self.min_nn_distance,
                "privacy_violations": len(pii_results["violations"]),
                "total_synthetic_rows": len(synthetic_df)
            }
        }

        if privacy_passed:
            self.logger.info("✓ Privacy validation passed")
        else:
            violations = []
            if duplicate_results["duplicates_found"] > 0:
                violations.append(f"{duplicate_results['duplicates_found']} exact duplicates")
            if distance_results["min_distance"] < self.min_nn_distance:
                violations.append(f"Min NN distance {distance_results['min_distance']:.4f} below threshold {self.min_nn_distance}")

            self.logger.warning(f"✗ Privacy validation failed: {', '.join(violations)}")

        return privacy_report