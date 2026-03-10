"""Main SyntheticDataPipeline orchestrator for end-to-end synthetic data generation."""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path
import logging
import json
from datetime import datetime

# SDV imports
from sdv.metadata import Metadata
from sdv.single_table import GaussianCopulaSynthesizer

# Pipeline components
from .profiling.profiler import DataProfiler
from .profiling.llm_interface import BedrockLLMInterface
from .constraints.compiler import ConstraintCompiler
from .enforcement.post_processor import PostProcessor
from .constraints.factory import ProgrammableConstraintFactory
from ..models.profile import DataProfile
from ..models.metadata import EnhancedMetadata
from ..models.constraints import ConstraintSpec


class SyntheticDataPipeline:
    """End-to-end synthetic data generation pipeline with LLM-driven constraints."""

    def __init__(
        self,
        region: str = "us-east-1",
        model_id: str = "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
        seed: int = 42,
        artifacts_dir: str = "pipeline_artifacts"
    ):
        """Initialize the synthetic data pipeline.

        Args:
            region: AWS region for Bedrock
            model_id: Bedrock model ID for LLM
            seed: Random seed for reproducibility
            artifacts_dir: Directory to save pipeline artifacts
        """
        self.seed = seed
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(exist_ok=True)

        # Initialize logger
        self.logger = logging.getLogger(__name__)

        # Initialize pipeline components
        self.profiler = DataProfiler()
        self.llm_interface = BedrockLLMInterface(region=region, model_id=model_id)
        self.compiler = ConstraintCompiler()
        self.post_processor = PostProcessor(seed=seed)
        self.constraint_factory = ProgrammableConstraintFactory()

        # Set random seeds
        np.random.seed(seed)

        self.logger.info(f"SyntheticDataPipeline initialized with seed={seed}")

    def generate_synthetic_data(
        self,
        training_data: pd.DataFrame,
        business_rules: str,
        num_samples: int = None,
        id_regex_hints: str = "",
        save_artifacts: bool = True
    ) -> Dict[str, Any]:
        """Generate synthetic data from training data and business rules.

        Args:
            training_data: Original training data
            business_rules: Business rules in plain English
            num_samples: Number of synthetic samples to generate
            id_regex_hints: Optional regex hints for ID columns
            save_artifacts: Whether to save intermediate artifacts

        Returns:
            Dictionary containing synthetic data and pipeline metadata
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if num_samples is None:
            num_samples = len(training_data)

        self.logger.info(f"Starting synthetic data generation pipeline")
        self.logger.info(f"Training data shape: {training_data.shape}")
        self.logger.info(f"Target samples: {num_samples}")

        # Stage 1: Data Profiling
        self.logger.info("Stage 1: Data Profiling")
        profile = self.profiler.profile_dataset(training_data)

        if save_artifacts:
            profile_path = self.artifacts_dir / f"step_01_data_profile_{timestamp}.json"
            with open(profile_path, 'w') as f:
                json.dump(profile.dict(), f, indent=2, default=str)
            self.logger.info(f"Saved data profile to {profile_path}")

        # Stage 2: SDV Metadata Detection
        self.logger.info("Stage 2: SDV Metadata Detection")
        sdv_metadata = Metadata.detect_from_dataframe(training_data, table_name='training_data')
        raw_metadata = sdv_metadata.to_dict()

        if save_artifacts:
            metadata_path = self.artifacts_dir / f"step_02_sdv_metadata_{timestamp}.json"
            with open(metadata_path, 'w') as f:
                json.dump(raw_metadata, f, indent=2, default=str)
            self.logger.info(f"Saved SDV metadata to {metadata_path}")

        # Stage 3: LLM Constraint Generation
        self.logger.info("Stage 3: LLM Constraint Generation")
        try:
            enhanced_metadata, constraint_spec = self.llm_interface.generate_constraints(
                profile=profile,
                sdv_metadata=raw_metadata,
                user_rules=business_rules,
                id_regex_hints=id_regex_hints
            )

            if save_artifacts:
                llm_output_path = self.artifacts_dir / f"step_03_llm_output_{timestamp}.json"
                with open(llm_output_path, 'w') as f:
                    json.dump({
                        "enhanced_metadata": enhanced_metadata.dict(),
                        "constraint_spec": constraint_spec.dict()
                    }, f, indent=2)
                self.logger.info(f"Saved LLM output to {llm_output_path}")

        except Exception as e:
            self.logger.error(f"LLM constraint generation failed: {str(e)}")
            raise

        # Stage 4: Constraint Compilation
        self.logger.info("Stage 4: Constraint Compilation")
        try:
            sdv_constraints, programmable_constraints, post_processing_actions = self.compiler.compile_constraints(constraint_spec)

            compilation_summary = {
                "sdv_constraints": len(sdv_constraints),
                "programmable_constraints": len(programmable_constraints),
                "post_processing_actions": len(post_processing_actions),
                "sdv_constraints_list": [c.get("constraint_class", "unknown") for c in sdv_constraints],
                "programmable_constraints_list": [type(c).__name__ for c in programmable_constraints],
                "post_processing_list": [a.constraint_name for a in post_processing_actions]
            }

            self.logger.info(f"Compiled constraints: {compilation_summary}")

            if save_artifacts:
                compilation_path = self.artifacts_dir / f"step_04_constraint_compilation_{timestamp}.json"
                with open(compilation_path, 'w') as f:
                    json.dump(compilation_summary, f, indent=2)
                self.logger.info(f"Saved compilation summary to {compilation_path}")

        except Exception as e:
            self.logger.error(f"Constraint compilation failed: {str(e)}")
            raise

        # Stage 5: Enhanced Metadata Application
        self.logger.info("Stage 5: Enhanced Metadata Application")
        try:
            # Apply enhanced metadata using proper SDV metadata API
            for col_meta in enhanced_metadata.columns:
                if col_meta.name in raw_metadata['tables']['training_data']['columns']:

                    # Apply faker provider using proper sdtype
                    if col_meta.faker_provider:
                        sdv_metadata.update_column(
                            column_name=col_meta.name,
                            sdtype=col_meta.faker_provider,
                            table_name='training_data'
                        )
                        self.logger.debug(f"Applied sdtype '{col_meta.faker_provider}' to column '{col_meta.name}'")

                    # Apply ID regex pattern (handled via regex constraint, not metadata)
                    if col_meta.id_regex:
                        self.logger.debug(f"ID regex '{col_meta.id_regex}' for column '{col_meta.name}' will be handled by constraints")

                    # Apply datetime format
                    if col_meta.datetime_format and col_meta.sdv_type == 'datetime':
                        sdv_metadata.update_column(
                            column_name=col_meta.name,
                            sdtype='datetime',
                            datetime_format=col_meta.datetime_format,
                            table_name='training_data'
                        )
                        self.logger.debug(f"Applied datetime format '{col_meta.datetime_format}' to column '{col_meta.name}'")

            self.logger.info("Enhanced metadata applied successfully using SDV metadata API")

        except Exception as e:
            self.logger.error(f"Enhanced metadata application failed: {str(e)}")
            # Continue with base metadata if enhanced application fails
            self.logger.info("Continuing with base SDV metadata")

        # Stage 6: SDV Synthesis
        self.logger.info("Stage 6: SDV Synthesis")
        try:
            # Initialize synthesizer
            synthesizer = GaussianCopulaSynthesizer(metadata=sdv_metadata)

            # Add SDV constraints
            if sdv_constraints:
                for constraint_config in sdv_constraints:
                    constraint_class = constraint_config["constraint_class"]
                    constraint_params = constraint_config["constraint_parameters"]

                    # Dynamically import and create constraint
                    if constraint_class == "Inequality":
                        from sdv.cag import Inequality
                        constraint = Inequality(**constraint_params)
                    elif constraint_class == "FixedCombinations":
                        from sdv.cag import FixedCombinations
                        constraint = FixedCombinations(**constraint_params)
                    elif constraint_class == "FixedIncrements":
                        from sdv.cag import FixedIncrements
                        constraint = FixedIncrements(**constraint_params)
                    elif constraint_class == "OneHotEncoding":
                        from sdv.cag import OneHotEncoding
                        constraint = OneHotEncoding(**constraint_params)
                    elif constraint_class == "ScalarRange":
                        from sdv.cag import Range as ScalarRange
                        constraint = ScalarRange(**constraint_params)
                    else:
                        self.logger.warning(f"Unknown SDV constraint class: {constraint_class}")
                        continue

                    synthesizer.add_constraints([constraint])
                    self.logger.info(f"Added SDV constraint: {constraint_class}")

            # Add programmable constraints
            if programmable_constraints:
                synthesizer.add_constraints(programmable_constraints)
                self.logger.info(f"Added {len(programmable_constraints)} programmable constraints")

            # Fit synthesizer
            self.logger.info("Fitting synthesizer...")
            synthesizer.fit(training_data)

            # Generate synthetic data
            self.logger.info(f"Generating {num_samples} synthetic samples...")
            synthetic_data = synthesizer.sample(num_samples)

            self.logger.info(f"SDV synthesis completed: {synthetic_data.shape}")

        except Exception as e:
            self.logger.error(f"SDV synthesis failed: {str(e)}")
            raise

        # Stage 7: Post-Processing
        self.logger.info("Stage 7: Post-Processing")
        try:
            if post_processing_actions:
                processed_data, processing_report = self.post_processor.process(
                    synthetic_data, post_processing_actions
                )

                self.logger.info(f"Post-processing completed: {processing_report['total_repairs']} repairs")

                if save_artifacts:
                    processing_report_path = self.artifacts_dir / f"step_07_post_processing_{timestamp}.json"
                    with open(processing_report_path, 'w') as f:
                        json.dump(processing_report, f, indent=2, default=str)
                    self.logger.info(f"Saved processing report to {processing_report_path}")
            else:
                processed_data = synthetic_data
                processing_report = {"total_repairs": 0, "note": "No post-processing actions"}
                self.logger.info("No post-processing actions required")

        except Exception as e:
            self.logger.error(f"Post-processing failed: {str(e)}")
            # Continue with unprocessed data
            processed_data = synthetic_data
            processing_report = {"error": str(e), "total_repairs": 0}

        # Stage 8: Final Output
        self.logger.info("Stage 8: Final Output")

        # Calculate basic compliance metrics
        compliance_metrics = self._calculate_compliance_metrics(
            training_data, processed_data, constraint_spec
        )

        # Prepare final result
        result = {
            "synthetic_data": processed_data,
            "metadata": {
                "training_shape": training_data.shape,
                "synthetic_shape": processed_data.shape,
                "pipeline_timestamp": timestamp,
                "business_rules": business_rules,
                "seed": self.seed
            },
            "compilation_summary": compilation_summary,
            "processing_report": processing_report,
            "compliance_metrics": compliance_metrics,
            "artifacts_saved": save_artifacts,
            "artifacts_directory": str(self.artifacts_dir) if save_artifacts else None
        }

        if save_artifacts:
            # Save final synthetic data
            synthetic_data_path = self.artifacts_dir / f"step_08_synthetic_data_{timestamp}.csv"
            processed_data.to_csv(synthetic_data_path, index=False)

            # Save complete pipeline result
            pipeline_result_path = self.artifacts_dir / f"pipeline_result_{timestamp}.json"
            result_for_save = result.copy()
            result_for_save["synthetic_data"] = f"saved_to_{synthetic_data_path.name}"

            with open(pipeline_result_path, 'w') as f:
                json.dump(result_for_save, f, indent=2, default=str)

            self.logger.info(f"Saved synthetic data to {synthetic_data_path}")
            self.logger.info(f"Saved pipeline result to {pipeline_result_path}")

        self.logger.info("Synthetic data generation pipeline completed successfully")
        return result

    def _calculate_compliance_metrics(
        self,
        training_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        constraint_spec: ConstraintSpec
    ) -> Dict[str, Any]:
        """Calculate basic compliance metrics for the synthetic data.

        Args:
            training_data: Original training data
            synthetic_data: Generated synthetic data
            constraint_spec: Applied constraint specification

        Returns:
            Dictionary with compliance metrics
        """
        metrics = {
            "total_constraints": len(constraint_spec.constraints),
            "shape_match": synthetic_data.shape[1] == training_data.shape[1],
            "column_match": set(synthetic_data.columns) == set(training_data.columns),
            "null_patterns": {},
            "data_types": {},
            "basic_stats": {}
        }

        # Check null patterns
        for col in synthetic_data.columns:
            if col in training_data.columns:
                training_nulls = training_data[col].isnull().sum()
                synthetic_nulls = synthetic_data[col].isnull().sum()
                metrics["null_patterns"][col] = {
                    "training_nulls": int(training_nulls),
                    "synthetic_nulls": int(synthetic_nulls),
                    "null_ratio_diff": abs(training_nulls/len(training_data) - synthetic_nulls/len(synthetic_data))
                }

        # Check data types
        for col in synthetic_data.columns:
            if col in training_data.columns:
                training_dtype = str(training_data[col].dtype)
                synthetic_dtype = str(synthetic_data[col].dtype)
                metrics["data_types"][col] = {
                    "training_dtype": training_dtype,
                    "synthetic_dtype": synthetic_dtype,
                    "dtype_match": training_dtype == synthetic_dtype
                }

        # Basic statistical comparison for numeric columns
        numeric_cols = synthetic_data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col in training_data.columns:
                try:
                    training_mean = training_data[col].mean()
                    synthetic_mean = synthetic_data[col].mean()
                    training_std = training_data[col].std()
                    synthetic_std = synthetic_data[col].std()

                    metrics["basic_stats"][col] = {
                        "mean_diff": abs(training_mean - synthetic_mean),
                        "std_diff": abs(training_std - synthetic_std),
                        "mean_ratio": synthetic_mean / training_mean if training_mean != 0 else float('inf')
                    }
                except:
                    continue

        return metrics

    def validate_setup(self) -> Dict[str, bool]:
        """Validate that all pipeline components are properly configured.

        Returns:
            Dictionary with validation results for each component
        """
        validation = {}

        # Test data profiler
        try:
            test_df = pd.DataFrame({"test": [1, 2, 3]})
            self.profiler.profile_dataset(test_df)
            validation["profiler"] = True
        except Exception as e:
            validation["profiler"] = False
            self.logger.error(f"Profiler validation failed: {str(e)}")

        # Test LLM interface (basic initialization)
        try:
            # Just check if we can create the interface without AWS call
            validation["llm_interface"] = hasattr(self.llm_interface, 'bedrock_client')
        except Exception as e:
            validation["llm_interface"] = False
            self.logger.error(f"LLM interface validation failed: {str(e)}")

        # Test constraint compiler
        try:
            # Test with empty constraint spec
            from ..models.constraints import ConstraintSpec
            empty_spec = ConstraintSpec(constraints=[])
            self.compiler.compile_constraints(empty_spec)
            validation["compiler"] = True
        except Exception as e:
            validation["compiler"] = False
            self.logger.error(f"Compiler validation failed: {str(e)}")

        # Test post processor
        try:
            test_df = pd.DataFrame({"test": [1, 2, 3]})
            self.post_processor.process(test_df, [])
            validation["post_processor"] = True
        except Exception as e:
            validation["post_processor"] = False
            self.logger.error(f"Post processor validation failed: {str(e)}")

        all_valid = all(validation.values())
        self.logger.info(f"Pipeline validation: {'PASSED' if all_valid else 'FAILED'}")
        self.logger.info(f"Component status: {validation}")

        return validation