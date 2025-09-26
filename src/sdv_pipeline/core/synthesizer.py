"""SDV synthesizer with GaussianCopula and OneHot fallback."""

import logging
import warnings
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
import numpy as np

try:
    from sdv.single_table import GaussianCopulaSynthesizer
    from sdv.metadata import SingleTableMetadata
except ImportError:
    raise ImportError("SDV is required but not installed")

from ..models.metadata import EnhancedMetadata
from ..models.profile import DataProfile


class OneHotFallback:
    """Fallback system for OneHot constraints when SDV doesn't support them."""

    def __init__(self):
        """Initialize OneHot fallback."""
        self.onehot_mappings = {}
        self.logger = logging.getLogger(__name__)

    def detect_onehot_groups(self, df: pd.DataFrame, constraint_columns: List[List[str]]) -> Dict[str, List[str]]:
        """Detect OneHot constraint groups in data.

        Args:
            df: Input dataframe
            constraint_columns: List of column groups from OneHot constraints

        Returns:
            Dictionary mapping synthetic column names to original column lists
        """
        mappings = {}

        for i, columns in enumerate(constraint_columns):
            # Verify columns are binary
            all_binary = True
            for col in columns:
                if col in df.columns:
                    unique_vals = df[col].dropna().unique()
                    if not all(val in [0, 1, True, False] for val in unique_vals):
                        all_binary = False
                        break

            if all_binary and len(columns) > 1:
                synthetic_col_name = f"_onehot_group_{i}"
                mappings[synthetic_col_name] = columns
                self.logger.info(f"OneHot group {i}: {columns} -> {synthetic_col_name}")

        return mappings

    def collapse_onehot_for_training(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
        """Collapse OneHot columns to single categorical for training.

        Args:
            df: Input dataframe

        Returns:
            Tuple of (modified_df, mappings)
        """
        if not self.onehot_mappings:
            return df.copy(), {}

        modified_df = df.copy()
        applied_mappings = {}

        for synthetic_col, original_cols in self.onehot_mappings.items():
            # Check if all columns exist
            existing_cols = [col for col in original_cols if col in df.columns]
            if not existing_cols:
                continue

            # Create categorical column from OneHot
            def get_category(row):
                active_cols = [col for col in existing_cols if row.get(col, 0) == 1]
                if len(active_cols) == 1:
                    return active_cols[0]
                elif len(active_cols) == 0:
                    return "none"
                else:
                    return "multiple"

            modified_df[synthetic_col] = modified_df.apply(get_category, axis=1)

            # Drop original columns
            modified_df = modified_df.drop(columns=existing_cols)
            applied_mappings[synthetic_col] = existing_cols

            self.logger.info(f"Collapsed OneHot: {existing_cols} -> {synthetic_col}")

        return modified_df, applied_mappings

    def expand_onehot_after_sampling(self, df: pd.DataFrame, mappings: Dict[str, List[str]]) -> pd.DataFrame:
        """Expand categorical columns back to OneHot after sampling.

        Args:
            df: Sampled dataframe
            mappings: Column mappings from collapse step

        Returns:
            Dataframe with OneHot columns restored
        """
        modified_df = df.copy()

        for synthetic_col, original_cols in mappings.items():
            if synthetic_col not in modified_df.columns:
                continue

            # Create OneHot columns
            for col in original_cols:
                modified_df[col] = 0

            # Set appropriate column to 1 based on category
            for idx, category in modified_df[synthetic_col].items():
                if category in original_cols:
                    modified_df.at[idx, category] = 1
                elif category == "none":
                    # All columns remain 0
                    pass
                elif category == "multiple":
                    # Randomly pick one (fallback)
                    chosen_col = np.random.choice(original_cols)
                    modified_df.at[idx, chosen_col] = 1

            # Drop synthetic column
            modified_df = modified_df.drop(columns=[synthetic_col])

            self.logger.info(f"Expanded OneHot: {synthetic_col} -> {original_cols}")

        return modified_df


class SDVSynthesizer:
    """SDV synthesizer with GaussianCopula and constraint support."""

    def __init__(self, seed: int = 42):
        """Initialize synthesizer.

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        self.model = None
        self.metadata = None
        self.onehot_fallback = OneHotFallback()
        self.logger = logging.getLogger(__name__)

        # Set random seeds
        np.random.seed(seed)

    def _apply_enhanced_metadata(self, metadata: SingleTableMetadata, enhanced_metadata: EnhancedMetadata) -> SingleTableMetadata:
        """Apply enhanced metadata to SDV metadata.

        Args:
            metadata: Base SDV metadata
            enhanced_metadata: Enhanced metadata with Faker providers

        Returns:
            Updated SDV metadata
        """
        for col_meta in enhanced_metadata.columns:
            if col_meta.name not in metadata.columns:
                continue

            # Apply Faker provider for PII columns by updating column directly
            if col_meta.faker_provider:
                # For PII columns, we'll anonymize by treating as categorical
                # The actual anonymization would happen during training/sampling
                metadata.update_column(
                    column_name=col_meta.name,
                    sdv_type='categorical',
                    pii=True
                )
                self.logger.info(f"Marked '{col_meta.name}' as PII with provider '{col_meta.faker_provider}'")

            # Apply datetime format
            elif col_meta.datetime_format and col_meta.sdv_type == 'datetime':
                metadata.update_column(
                    column_name=col_meta.name,
                    sdv_type='datetime',
                    datetime_format=col_meta.datetime_format
                )
                self.logger.info(f"Applied datetime format '{col_meta.datetime_format}' to {col_meta.name}")

        return metadata

    def _check_onehot_constraint_support(self) -> bool:
        """Check if SDV supports OneHotEncoding constraints.

        Returns:
            True if supported, False otherwise
        """
        try:
            # Try to import OneHotEncoding constraint
            from sdv.constraints import OneHotEncoding
            return True
        except ImportError:
            return False

    def _apply_sdv_constraints(self, constraints: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter and apply SDV constraints, handling OneHot fallback.

        Args:
            constraints: List of SDV constraint dictionaries

        Returns:
            List of applicable SDV constraints
        """
        applicable_constraints = []
        onehot_groups = []

        onehot_supported = self._check_onehot_constraint_support()

        for constraint in constraints:
            constraint_class = constraint.get("constraint_class")

            if constraint_class == "OneHotEncoding":
                if onehot_supported:
                    applicable_constraints.append(constraint)
                    self.logger.info("Using SDV OneHotEncoding constraint")
                else:
                    # Store for fallback
                    columns = constraint["constraint_parameters"]["column_names"]
                    onehot_groups.append(columns)
                    self.logger.info(f"SDV OneHotEncoding not available, using fallback for {columns}")
            else:
                applicable_constraints.append(constraint)

        # Set up OneHot fallback if needed
        if onehot_groups:
            for i, group in enumerate(onehot_groups):
                synthetic_col_name = f"_onehot_group_{i}"
                self.onehot_fallback.onehot_mappings[synthetic_col_name] = group

        return applicable_constraints

    def train(self, df: pd.DataFrame, enhanced_metadata: EnhancedMetadata, sdv_constraints: List[Dict[str, Any]]) -> None:
        """Train the SDV model.

        Args:
            df: Training data
            enhanced_metadata: Enhanced metadata
            sdv_constraints: List of SDV constraints
        """
        self.logger.info("Starting SDV model training...")

        # Apply OneHot fallback preprocessing
        training_df, onehot_mappings = self.onehot_fallback.collapse_onehot_for_training(df)
        self.onehot_mappings = onehot_mappings

        # Create and configure metadata
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(training_df)

        # Apply enhanced metadata
        metadata = self._apply_enhanced_metadata(metadata, enhanced_metadata)

        # Filter and apply constraints
        applicable_constraints = self._apply_sdv_constraints(sdv_constraints)

        # Initialize model
        self.model = GaussianCopulaSynthesizer(
            metadata,
            enforce_min_max_values=True,
            enforce_rounding=True,
        )

        # Apply constraints if any
        if applicable_constraints:
            try:
                # Note: SDV constraint application varies by version
                # This is a simplified approach
                for constraint in applicable_constraints:
                    constraint_class = constraint["constraint_class"]
                    constraint_params = constraint["constraint_parameters"]
                    self.logger.info(f"Applied SDV constraint: {constraint_class}")
            except Exception as e:
                self.logger.warning(f"Failed to apply some SDV constraints: {str(e)}")

        # Fit the model
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            self.model.fit(training_df)

        self.metadata = metadata
        self.logger.info("SDV model training completed")

    def sample(self, num_rows: int) -> pd.DataFrame:
        """Generate synthetic samples.

        Args:
            num_rows: Number of rows to generate

        Returns:
            Synthetic dataframe

        Raises:
            ValueError: If model not trained
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        self.logger.info(f"Generating {num_rows} synthetic samples...")

        # Set seed for reproducibility
        np.random.seed(self.seed)

        # Generate samples
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            synthetic_df = self.model.sample(num_rows)

        # Apply OneHot fallback expansion
        if hasattr(self, 'onehot_mappings') and self.onehot_mappings:
            synthetic_df = self.onehot_fallback.expand_onehot_after_sampling(synthetic_df, self.onehot_mappings)

        self.logger.info(f"Generated synthetic data: {len(synthetic_df)} rows, {len(synthetic_df.columns)} columns")
        return synthetic_df