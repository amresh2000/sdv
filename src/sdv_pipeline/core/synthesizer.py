"""SDV synthesizer with GaussianCopula and OneHot fallback."""

import warnings
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
import numpy as np

try:
    from sdv.single_table import GaussianCopulaSynthesizer
    from sdv.metadata import SingleTableMetadata
    from sdv.constraints import Inequality, ScalarRange, Unique, FixedCombinations
except ImportError:
    raise ImportError("SDV is required but not installed")

from ..models.metadata import EnhancedMetadata
from ..models.profile import DataProfile
from .logging_config import get_logger, BankingLogEvents, log_banking_event
from .error_recovery import with_recovery, BANKING_RECOVERY_STRATEGIES, DataIntegrityChecker


class OneHotFallback:
    """Fallback system for OneHot constraints when SDV doesn't support them."""

    def __init__(self):
        """Initialize OneHot fallback."""
        self.onehot_mappings = {}
        self.logger = get_logger(__name__)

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

    def __init__(self, seed: int = 42, model_type: str = "gaussian"):
        """Initialize synthesizer.

        Args:
            seed: Random seed for reproducibility
            model_type: Type of synthesis model (gaussian, ctgan)
        """
        self.seed = seed
        self.model_type = model_type
        self.model = None
        self.metadata = None
        self.onehot_fallback = OneHotFallback()
        self.logger = get_logger(__name__)
        self.integrity_checker = DataIntegrityChecker()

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

    def _create_constraint_instance(self, constraint_dict: Dict[str, Any]) -> Any:
        """Create SDV constraint instance from dictionary specification.

        Args:
            constraint_dict: Dictionary with constraint_class and constraint_parameters

        Returns:
            SDV constraint instance

        Raises:
            ValueError: If constraint type is not supported
        """
        constraint_class = constraint_dict.get("constraint_class")
        params = constraint_dict.get("constraint_parameters", {})

        try:
            if constraint_class == "Inequality":
                return Inequality(
                    low_column_name=params["low_column_name"],
                    high_column_name=params["high_column_name"],
                    strict_boundaries=params.get("strict_boundaries", False)
                )

            elif constraint_class == "ScalarRange":
                return ScalarRange(
                    column_name=params["column_name"],
                    low_value=params["low_value"],
                    high_value=params["high_value"],
                    strict_boundaries=params.get("strict_boundaries", False)
                )

            elif constraint_class == "Unique":
                return Unique(
                    column_names=params["column_names"]
                )

            elif constraint_class == "FixedCombinations":
                return FixedCombinations(
                    column_names=params["column_names"]
                )

            elif constraint_class == "OneHotEncoding":
                # Handle OneHotEncoding import dynamically
                from sdv.constraints import OneHotEncoding
                return OneHotEncoding(
                    column_names=params["column_names"]
                )

            else:
                raise ValueError(f"Unsupported constraint class: {constraint_class}")

        except Exception as e:
            self.logger.error(f"Failed to create {constraint_class} constraint: {str(e)}")
            raise ValueError(f"Failed to instantiate {constraint_class}: {str(e)}")

    def _apply_sdv_constraints(self, constraints: List[Dict[str, Any]]) -> List[Any]:
        """Filter and instantiate SDV constraints, handling OneHot fallback.

        Args:
            constraints: List of SDV constraint dictionaries

        Returns:
            List of SDV constraint instances
        """
        constraint_instances = []
        onehot_groups = []

        onehot_supported = self._check_onehot_constraint_support()

        for constraint_dict in constraints:
            constraint_class = constraint_dict.get("constraint_class")

            if constraint_class == "OneHotEncoding":
                if onehot_supported:
                    try:
                        instance = self._create_constraint_instance(constraint_dict)
                        constraint_instances.append(instance)
                        self.logger.info("Created SDV OneHotEncoding constraint instance")
                    except Exception as e:
                        self.logger.warning(f"Failed to create OneHotEncoding constraint: {str(e)}")
                        # Fall back to manual handling
                        columns = constraint_dict["constraint_parameters"]["column_names"]
                        onehot_groups.append(columns)
                        self.logger.info(f"Using OneHot fallback for {columns}")
                else:
                    # Store for fallback
                    columns = constraint_dict["constraint_parameters"]["column_names"]
                    onehot_groups.append(columns)
                    self.logger.info(f"SDV OneHotEncoding not available, using fallback for {columns}")
            else:
                try:
                    instance = self._create_constraint_instance(constraint_dict)
                    constraint_instances.append(instance)
                    self.logger.info(f"Created SDV {constraint_class} constraint instance")
                except Exception as e:
                    self.logger.error(f"Failed to create {constraint_class} constraint: {str(e)}")
                    # Don't add to instances, but don't fail the entire pipeline

        # Set up OneHot fallback if needed
        if onehot_groups:
            for i, group in enumerate(onehot_groups):
                synthetic_col_name = f"_onehot_group_{i}"
                self.onehot_fallback.onehot_mappings[synthetic_col_name] = group

        return constraint_instances

    @with_recovery(
        operation_name="sdv_model_training",
        strategy=BANKING_RECOVERY_STRATEGIES["model_training"],
        context={"operation_name": "model_training"}
    )
    def train(self, df: pd.DataFrame, enhanced_metadata: EnhancedMetadata, sdv_constraints: List[Dict[str, Any]], programmable_constraints: List[Any] = None) -> None:
        """Train the SDV model with error recovery.

        Args:
            df: Training data
            enhanced_metadata: Enhanced metadata
            sdv_constraints: List of SDV constraints
            programmable_constraints: List of programmable constraint instances
        """
        correlation_id = self.logger.new_correlation_id()

        log_banking_event(
            self.logger,
            BankingLogEvents.DATA_GENERATION_START,
            "Starting SDV model training",
            data_shape=df.shape,
            sdv_constraints_count=len(sdv_constraints),
            programmable_constraints_count=len(programmable_constraints) if programmable_constraints else 0,
            correlation_id=correlation_id
        )

        # Validate input data integrity
        self.integrity_checker.validate_dataframe(df, "sdv_training_input")

        # Apply OneHot fallback preprocessing
        training_df, onehot_mappings = self.onehot_fallback.collapse_onehot_for_training(df)
        self.onehot_mappings = onehot_mappings

        # Create and configure metadata
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(training_df)

        # Apply enhanced metadata
        metadata = self._apply_enhanced_metadata(metadata, enhanced_metadata)

        # Filter and instantiate SDV built-in constraints
        sdv_constraint_instances = self._apply_sdv_constraints(sdv_constraints)

        # Store programmable constraints for manual enforcement
        self.programmable_constraints = programmable_constraints or []

        # Combine SDV built-in and programmable constraints
        all_constraints = []
        if sdv_constraint_instances:
            all_constraints.extend(sdv_constraint_instances)

        if programmable_constraints:
            all_constraints.extend(programmable_constraints)

        # Initialize model with all constraints
        try:
            if all_constraints:
                self.model = GaussianCopulaSynthesizer(
                    metadata,
                    constraints=all_constraints,
                    enforce_min_max_values=True,
                    enforce_rounding=True,
                )
                self.logger.info(f"Initialized GaussianCopulaSynthesizer with {len(all_constraints)} constraints "
                               f"({len(sdv_constraint_instances)} SDV built-in, "
                               f"{len(programmable_constraints) if programmable_constraints else 0} programmable)")
            else:
                self.model = GaussianCopulaSynthesizer(
                    metadata,
                    enforce_min_max_values=True,
                    enforce_rounding=True,
                )
                self.logger.info("Initialized GaussianCopulaSynthesizer with no constraints")
        except Exception as e:
            self.logger.warning(f"Failed to initialize with constraints, falling back to no constraints: {str(e)}")
            # Fallback to model without constraints
            self.model = GaussianCopulaSynthesizer(
                metadata,
                enforce_min_max_values=True,
                enforce_rounding=True,
            )

        # Fit the model
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            self.model.fit(training_df)

        self.metadata = metadata
        log_banking_event(
            self.logger,
            "sdv_model_training_complete",
            "SDV model training completed successfully",
            final_constraints=len(all_constraints) if all_constraints else 0,
            onehot_mappings=len(onehot_mappings) if onehot_mappings else 0
        )

    @with_recovery(
        operation_name="sdv_sampling",
        strategy=BANKING_RECOVERY_STRATEGIES["data_generation"],
        context={"operation_name": "data_generation"}
    )
    def sample(self, num_rows: int) -> pd.DataFrame:
        """Generate synthetic samples with error recovery.

        Args:
            num_rows: Number of rows to generate

        Returns:
            Synthetic dataframe

        Raises:
            ValueError: If model not trained
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        correlation_id = self.logger.new_correlation_id()

        log_banking_event(
            self.logger,
            BankingLogEvents.DATA_GENERATION_START,
            "Starting SDV synthetic sampling",
            num_rows=num_rows,
            correlation_id=correlation_id
        )

        # Set seed for reproducibility
        np.random.seed(self.seed)

        # Generate samples
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                synthetic_df = self.model.sample(num_rows)
        except Exception as e:
            log_banking_event(
                self.logger,
                "data_generation_error",
                f"SDV sampling failed: {str(e)}",
                error_type=type(e).__name__,
                num_rows=num_rows
            )
            raise ValueError(f"Synthesis sampling failed: {str(e)}")

        # Check if sampling produced data
        if synthetic_df is None:
            raise ValueError("SDV model.sample() returned None")

        print(f"DEBUG: Sampled data shape: {synthetic_df.shape}")

        # Apply OneHot fallback expansion
        if hasattr(self, 'onehot_mappings') and self.onehot_mappings:
            print(f"DEBUG: Applying OneHot expansion")
            synthetic_df = self.onehot_fallback.expand_onehot_after_sampling(synthetic_df, self.onehot_mappings)

        # Manually enforce programmable constraints
        if hasattr(self, 'programmable_constraints') and self.programmable_constraints:
            print(f"DEBUG: Applying {len(self.programmable_constraints)} programmable constraints")
            synthetic_df = self._enforce_programmable_constraints(synthetic_df)

        # Validate generated data integrity
        print(f"DEBUG: Validating data integrity")
        try:
            self.integrity_checker.validate_dataframe(synthetic_df, "sdv_sampling")
            print(f"DEBUG: Data validation passed")
        except Exception as e:
            print(f"DEBUG: Data validation failed: {e}")
            raise

        log_banking_event(
            self.logger,
            BankingLogEvents.DATA_GENERATION_COMPLETE,
            "SDV synthetic sampling completed successfully",
            generated_rows=len(synthetic_df),
            generated_columns=len(synthetic_df.columns),
            data_shape=synthetic_df.shape,
            onehot_expansions=len(self.onehot_mappings) if hasattr(self, 'onehot_mappings') and self.onehot_mappings else 0
        )

        return synthetic_df

    def _enforce_programmable_constraints(self, synthetic_df: pd.DataFrame) -> pd.DataFrame:
        """Manually enforce programmable constraints using reverse_transform.

        Args:
            synthetic_df: Synthetic data to enforce constraints on

        Returns:
            Data with constraints enforced
        """
        result_df = synthetic_df.copy()

        for constraint in self.programmable_constraints:
            try:
                # Apply transform first to prepare data
                transformed_df = constraint.transform(result_df)

                # Apply reverse_transform to enforce the constraint
                enforced_df = constraint.reverse_transform(transformed_df)

                result_df = enforced_df

                self.logger.info(f"Applied programmable constraint: {type(constraint).__name__}")

            except Exception as e:
                self.logger.error(f"Failed to apply programmable constraint {type(constraint).__name__}: {str(e)}")
                # Continue with other constraints even if one fails
                continue

        return result_df