"""Comprehensive reporting system for synthetic data pipeline."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional
import pandas as pd
from ..models.profile import DataProfile
from ..models.constraints import ConstraintSpec
from ..models.metadata import EnhancedMetadata


class SyntheticDataReporter:
    """Comprehensive reporter for bank-grade synthetic data generation pipeline."""

    def __init__(self, version: str = "1.0.0"):
        """Initialize reporter.

        Args:
            version: Pipeline version
        """
        self.version = version
        self.logger = logging.getLogger(__name__)

    def generate_run_report(
        self,
        seed: int,
        input_summary: Dict[str, Any],
        profile: DataProfile,
        enhanced_metadata: EnhancedMetadata,
        constraint_spec: ConstraintSpec,
        processing_report: Dict[str, Any],
        evaluation_report: Dict[str, Any],
        privacy_report: Dict[str, Any],
        drift_report: Dict[str, Any],
        quality_gates_report: Dict[str, Any],
        synthetic_df: pd.DataFrame,
        artifacts_paths: Dict[str, str],
        execution_time: float,
        lane: str = "complex"
    ) -> Dict[str, Any]:
        """Generate comprehensive run report matching golden source schema.

        Args:
            seed: Random seed used for reproducibility
            input_summary: Input dataset summary
            profile: Data profile results
            enhanced_metadata: Enhanced metadata with faker providers
            constraint_spec: Constraint specification
            processing_report: Post-processing results
            evaluation_report: Constraint evaluation results
            privacy_report: Privacy validation results
            drift_report: Drift evaluation results
            quality_gates_report: Quality gates results
            synthetic_df: Generated synthetic data
            artifacts_paths: Paths to generated artifacts
            execution_time: Total execution time in seconds
            lane: Processing lane (simple/complex)

        Returns:
            Complete run report dictionary
        """
        self.logger.info("Generating comprehensive run report...")

        # Generate timestamp
        timestamp = datetime.now(timezone.utc).isoformat()

        # Extract key metrics
        input_rows = input_summary.get("rows", 0)
        input_columns = input_summary.get("columns", 0)
        synthetic_rows = len(synthetic_df)
        synthetic_columns = len(synthetic_df.columns)

        # Build comprehensive report
        run_report = {
            "version": self.version,
            "timestamp": timestamp,
            "seed": seed,
            "lane": lane,
            "execution_time_seconds": execution_time,

            # Input summary
            "input_summary": {
                "file_path": input_summary.get("file_path", ""),
                "rows": input_rows,
                "columns": input_columns,
                "file_size_mb": input_summary.get("file_size_mb", 0.0)
            },

            # Output summary
            "output_summary": {
                "rows": synthetic_rows,
                "columns": synthetic_columns,
                "generation_ratio": synthetic_rows / input_rows if input_rows > 0 else 0.0,
                "column_alignment": synthetic_columns == input_columns
            },

            # Data profiling results
            "profiling_results": self._extract_profiling_summary(profile),

            # Enhanced metadata
            "enhanced_metadata_summary": self._extract_metadata_summary(enhanced_metadata),

            # Constraint analysis
            "constraint_analysis": self._extract_constraint_summary(constraint_spec, processing_report, evaluation_report),

            # Privacy validation
            "privacy_validation": self._extract_privacy_summary(privacy_report),

            # Drift evaluation
            "drift_evaluation": self._extract_drift_summary(drift_report),

            # Quality gates
            "quality_gates": self._extract_quality_gates_summary(quality_gates_report),

            # Overall assessment
            "overall_assessment": self._generate_overall_assessment(
                quality_gates_report, privacy_report, drift_report, evaluation_report
            ),

            # Artifacts
            "artifacts": artifacts_paths,

            # Technical details
            "technical_details": {
                "constraint_enforcement_stages": 10,
                "post_processing_repairs": processing_report.get("total_repairs", 0),
                "sdv_model_type": "GaussianCopulaSynthesizer",
                "faker_providers_used": len([col for col in enhanced_metadata.columns if col.faker_provider]),
                "memory_usage_estimate_mb": self._estimate_memory_usage(synthetic_df)
            }
        }

        self.logger.info("Run report generated successfully")
        return run_report

    def _extract_profiling_summary(self, profile: DataProfile) -> Dict[str, Any]:
        """Extract data profiling summary.

        Args:
            profile: Data profile results

        Returns:
            Profiling summary dictionary
        """
        return {
            "total_columns": len(profile.columns),
            "column_types": {
                "numeric": len([c for c in profile.columns if c.dtype == "numeric"]),
                "categorical": len([c for c in profile.columns if c.dtype == "categorical"]),
                "datetime": len([c for c in profile.columns if c.dtype == "datetime"]),
                "boolean": len([c for c in profile.columns if c.dtype == "boolean"])
            },
            "pii_columns_detected": len([c for c in profile.columns if c.semantic]),
            "semantic_tags": {
                tag: len([c for c in profile.columns if c.semantic == tag])
                for tag in set(c.semantic for c in profile.columns if c.semantic)
            },
            "data_quality": {
                "high_null_columns": len([c for c in profile.columns if c.null_pct > 0.5]),
                "low_cardinality_columns": len([c for c in profile.columns if c.unique < 10]),
                "high_cardinality_columns": len([c for c in profile.columns if c.unique > 1000])
            }
        }

    def _extract_metadata_summary(self, enhanced_metadata: EnhancedMetadata) -> Dict[str, Any]:
        """Extract enhanced metadata summary.

        Args:
            enhanced_metadata: Enhanced metadata

        Returns:
            Metadata summary dictionary
        """
        faker_providers = {}
        datetime_formats = {}

        for col in enhanced_metadata.columns:
            if col.faker_provider:
                provider = col.faker_provider
                faker_providers[provider] = faker_providers.get(provider, 0) + 1

            if col.datetime_format:
                fmt = col.datetime_format
                datetime_formats[fmt] = datetime_formats.get(fmt, 0) + 1

        return {
            "total_columns": len(enhanced_metadata.columns),
            "columns_with_faker": len([c for c in enhanced_metadata.columns if c.faker_provider]),
            "columns_with_datetime_format": len([c for c in enhanced_metadata.columns if c.datetime_format]),
            "faker_provider_distribution": faker_providers,
            "datetime_format_distribution": datetime_formats
        }

    def _extract_constraint_summary(
        self,
        constraint_spec: ConstraintSpec,
        processing_report: Dict[str, Any],
        evaluation_report: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Extract constraint analysis summary.

        Args:
            constraint_spec: Original constraint specification
            processing_report: Post-processing results
            evaluation_report: Constraint evaluation results

        Returns:
            Constraint summary dictionary
        """
        # Count constraints by severity
        severity_counts = {}
        constraint_types = {}

        for constraint in constraint_spec.constraints:
            severity = constraint.severity or "HARD"
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

            constraint_type = constraint.name
            constraint_types[constraint_type] = constraint_types.get(constraint_type, 0) + 1

        # Extract evaluation metrics
        summary = evaluation_report.get("summary", {})

        return {
            "total_constraints": len(constraint_spec.constraints),
            "constraint_severity_distribution": severity_counts,
            "constraint_type_distribution": constraint_types,
            "enforcement_results": {
                "hard_constraints_passed": summary.get("hard_constraints_passed", 0),
                "hard_constraints_failed": summary.get("hard_constraints_failed", 0),
                "soft_constraints_passed": summary.get("soft_constraints_passed", 0),
                "soft_constraints_failed": summary.get("soft_constraints_failed", 0),
                "overall_passed": summary.get("overall_passed", False)
            },
            "post_processing": {
                "total_repairs": processing_report.get("total_repairs", 0),
                "repair_success_rate": processing_report.get("repair_success_rate", 0.0),
                "stage_breakdown": processing_report.get("stage_reports", {})
            }
        }

    def _extract_privacy_summary(self, privacy_report: Dict[str, Any]) -> Dict[str, Any]:
        """Extract privacy validation summary.

        Args:
            privacy_report: Privacy validation results

        Returns:
            Privacy summary dictionary
        """
        summary = privacy_report.get("summary", {})

        return {
            "overall_privacy_passed": privacy_report.get("privacy_passed", False),
            "exact_duplicates_found": summary.get("exact_duplicates", 0),
            "minimum_nn_distance": summary.get("min_nn_distance", float('inf')),
            "nn_distance_threshold": summary.get("nn_threshold", 0.1),
            "pii_violations": summary.get("privacy_violations", 0),
            "total_rows_analyzed": summary.get("total_synthetic_rows", 0),
            "privacy_risk_level": self._assess_privacy_risk(privacy_report)
        }

    def _extract_drift_summary(self, drift_report: Dict[str, Any]) -> Dict[str, Any]:
        """Extract drift evaluation summary.

        Args:
            drift_report: Drift evaluation results

        Returns:
            Drift summary dictionary
        """
        summary = drift_report.get("summary", {})

        return {
            "overall_drift_detected": drift_report.get("drift_detected", False),
            "columns_analyzed": drift_report.get("columns_analyzed", 0),
            "columns_with_drift": summary.get("columns_with_drift", 0),
            "drift_percentage": summary.get("drift_percentage", 0.0),
            "numeric_columns_analyzed": summary.get("numeric_columns_analyzed", 0),
            "categorical_columns_analyzed": summary.get("categorical_columns_analyzed", 0),
            "drift_risk_level": self._assess_drift_risk(drift_report)
        }

    def _extract_quality_gates_summary(self, quality_gates_report: Dict[str, Any]) -> Dict[str, Any]:
        """Extract quality gates summary.

        Args:
            quality_gates_report: Quality gates results

        Returns:
            Quality gates summary dictionary
        """
        return {
            "overall_status": quality_gates_report.get("overall_status", "UNKNOWN"),
            "overall_passed": quality_gates_report.get("overall_passed", False),
            "gates_run": quality_gates_report.get("gates_run", 0),
            "status_distribution": quality_gates_report.get("status_counts", {}),
            "individual_gate_results": quality_gates_report.get("summary", {}),
            "critical_failures": len([
                gate for gate in quality_gates_report.get("individual_gates", {}).values()
                if gate.get("status") == "FAIL" and gate.get("level") == "CRITICAL"
            ])
        }

    def _generate_overall_assessment(
        self,
        quality_gates_report: Dict[str, Any],
        privacy_report: Dict[str, Any],
        drift_report: Dict[str, Any],
        evaluation_report: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate overall assessment of synthetic data quality.

        Args:
            quality_gates_report: Quality gates results
            privacy_report: Privacy validation results
            drift_report: Drift evaluation results
            evaluation_report: Constraint evaluation results

        Returns:
            Overall assessment dictionary
        """
        # Determine overall success
        gates_passed = quality_gates_report.get("overall_passed", False)
        privacy_passed = privacy_report.get("privacy_passed", False)
        constraints_passed = evaluation_report.get("summary", {}).get("overall_passed", False)
        drift_acceptable = not drift_report.get("drift_detected", True)

        overall_success = gates_passed and privacy_passed and constraints_passed

        # Determine recommendation
        if overall_success:
            recommendation = "APPROVED"
            recommendation_reason = "All quality gates passed, data meets bank-grade requirements"
        elif privacy_passed and constraints_passed:
            recommendation = "APPROVED_WITH_MONITORING"
            recommendation_reason = "Core requirements met, minor issues detected"
        else:
            recommendation = "REJECTED"
            recommendation_reason = "Critical quality or privacy issues detected"

        # Calculate quality score (0-100)
        quality_score = self._calculate_quality_score(
            gates_passed, privacy_passed, constraints_passed, drift_acceptable
        )

        return {
            "overall_success": overall_success,
            "quality_score": quality_score,
            "recommendation": recommendation,
            "recommendation_reason": recommendation_reason,
            "key_metrics": {
                "quality_gates_passed": gates_passed,
                "privacy_compliant": privacy_passed,
                "constraints_satisfied": constraints_passed,
                "drift_acceptable": drift_acceptable
            },
            "risk_assessment": self._assess_overall_risk(
                quality_gates_report, privacy_report, drift_report, evaluation_report
            )
        }

    def _assess_privacy_risk(self, privacy_report: Dict[str, Any]) -> str:
        """Assess privacy risk level.

        Args:
            privacy_report: Privacy validation results

        Returns:
            Risk level string
        """
        duplicates = privacy_report.get("summary", {}).get("exact_duplicates", 0)
        min_distance = privacy_report.get("summary", {}).get("min_nn_distance", float('inf'))
        violations = privacy_report.get("summary", {}).get("privacy_violations", 0)

        if duplicates > 0 or violations > 0:
            return "HIGH"
        elif min_distance < 0.05:
            return "MEDIUM"
        else:
            return "LOW"

    def _assess_drift_risk(self, drift_report: Dict[str, Any]) -> str:
        """Assess drift risk level.

        Args:
            drift_report: Drift evaluation results

        Returns:
            Risk level string
        """
        drift_percentage = drift_report.get("summary", {}).get("drift_percentage", 0.0)

        if drift_percentage > 20:
            return "HIGH"
        elif drift_percentage > 5:
            return "MEDIUM"
        else:
            return "LOW"

    def _assess_overall_risk(
        self,
        quality_gates_report: Dict[str, Any],
        privacy_report: Dict[str, Any],
        drift_report: Dict[str, Any],
        evaluation_report: Dict[str, Any]
    ) -> str:
        """Assess overall risk level.

        Args:
            quality_gates_report: Quality gates results
            privacy_report: Privacy validation results
            drift_report: Drift evaluation results
            evaluation_report: Constraint evaluation results

        Returns:
            Overall risk level string
        """
        privacy_risk = self._assess_privacy_risk(privacy_report)
        drift_risk = self._assess_drift_risk(drift_report)

        critical_failures = quality_gates_report.get("critical_failures", 0)
        constraints_passed = evaluation_report.get("summary", {}).get("overall_passed", False)

        # Highest risk level wins
        risk_levels = ["LOW", "MEDIUM", "HIGH"]

        risks = [privacy_risk, drift_risk]

        if critical_failures > 0 or not constraints_passed:
            risks.append("HIGH")

        highest_risk = max(risks, key=lambda x: risk_levels.index(x))
        return highest_risk

    def _calculate_quality_score(
        self,
        gates_passed: bool,
        privacy_passed: bool,
        constraints_passed: bool,
        drift_acceptable: bool
    ) -> int:
        """Calculate overall quality score (0-100).

        Args:
            gates_passed: Quality gates result
            privacy_passed: Privacy compliance result
            constraints_passed: Constraint satisfaction result
            drift_acceptable: Drift evaluation result

        Returns:
            Quality score (0-100)
        """
        score = 0

        # Core requirements (70% of score)
        if constraints_passed:
            score += 30
        if privacy_passed:
            score += 25
        if gates_passed:
            score += 15

        # Additional quality (30% of score)
        if drift_acceptable:
            score += 15

        # Bonus for perfect score
        if gates_passed and privacy_passed and constraints_passed and drift_acceptable:
            score += 15

        return min(score, 100)

    def _estimate_memory_usage(self, df: pd.DataFrame) -> float:
        """Estimate memory usage of dataframe in MB.

        Args:
            df: Dataframe to analyze

        Returns:
            Estimated memory usage in MB
        """
        try:
            memory_usage = df.memory_usage(deep=True).sum()
            return memory_usage / (1024 * 1024)  # Convert to MB
        except:
            return 0.0

    def write_run_report(self, run_report: Dict[str, Any], output_path: Path) -> Path:
        """Write run report to JSON file.

        Args:
            run_report: Run report dictionary
            output_path: Output file path

        Returns:
            Path to written file
        """
        with open(output_path, 'w') as f:
            json.dump(run_report, f, indent=2, default=str)

        self.logger.info(f"Run report written to: {output_path}")
        return output_path

    def generate_markdown_report(self, run_report: Dict[str, Any]) -> str:
        """Generate human-readable markdown report.

        Args:
            run_report: Run report dictionary

        Returns:
            Markdown formatted report string
        """
        overall = run_report.get("overall_assessment", {})
        quality_gates = run_report.get("quality_gates", {})
        privacy = run_report.get("privacy_validation", {})
        drift = run_report.get("drift_evaluation", {})
        constraints = run_report.get("constraint_analysis", {})

        # Status emoji mapping
        status_emoji = {
            "PASS": "✅",
            "WARNING": "⚠️",
            "FAIL": "❌",
            "APPROVED": "✅",
            "APPROVED_WITH_MONITORING": "⚠️",
            "REJECTED": "❌"
        }

        recommendation = overall.get("recommendation", "UNKNOWN")
        quality_score = overall.get("quality_score", 0)

        markdown = f"""# Synthetic Data Generation Report

## Overall Assessment

**Recommendation:** {status_emoji.get(recommendation, "❓")} **{recommendation}**
**Quality Score:** {quality_score}/100
**Risk Level:** {overall.get("risk_assessment", "UNKNOWN")}

{overall.get("recommendation_reason", "")}

## Executive Summary

| Metric | Status | Details |
|--------|---------|---------|
| Quality Gates | {status_emoji.get(quality_gates.get("overall_status"), "❓")} {quality_gates.get("overall_status", "UNKNOWN")} | {quality_gates.get("gates_run", 0)} gates evaluated |
| Privacy Compliance | {status_emoji.get("PASS" if privacy.get("overall_privacy_passed") else "FAIL", "❓")} | {privacy.get("exact_duplicates_found", 0)} duplicates, {privacy.get("pii_violations", 0)} PII violations |
| Constraint Satisfaction | {status_emoji.get("PASS" if constraints.get("enforcement_results", {}).get("overall_passed") else "FAIL", "❓")} | {constraints.get("total_constraints", 0)} constraints evaluated |
| Drift Analysis | {status_emoji.get("PASS" if not drift.get("overall_drift_detected") else "WARNING", "❓")} | {drift.get("drift_percentage", 0):.1f}% columns with drift |

## Dataset Information

**Input:** {run_report.get("input_summary", {}).get("rows", 0):,} rows × {run_report.get("input_summary", {}).get("columns", 0)} columns
**Output:** {run_report.get("output_summary", {}).get("rows", 0):,} rows × {run_report.get("output_summary", {}).get("columns", 0)} columns
**Generation Ratio:** {run_report.get("output_summary", {}).get("generation_ratio", 0):.1%}
**Processing Time:** {run_report.get("execution_time_seconds", 0):.1f} seconds

## Quality Gates Details

"""

        # Add individual gate results
        individual_gates = quality_gates.get("individual_gate_results", {})
        for gate_name, status in individual_gates.items():
            emoji = status_emoji.get(status, "❓")
            gate_title = gate_name.replace("_", " ").title()
            markdown += f"- **{gate_title}:** {emoji} {status}\n"

        markdown += f"""
## Technical Details

**Constraint Enforcement:**
- Total Repairs Applied: {run_report.get("technical_details", {}).get("post_processing_repairs", 0):,}
- Hard Constraints Passed: {constraints.get("enforcement_results", {}).get("hard_constraints_passed", 0)}/{constraints.get("enforcement_results", {}).get("hard_constraints_passed", 0) + constraints.get("enforcement_results", {}).get("hard_constraints_failed", 0)}
- Soft Constraints Passed: {constraints.get("enforcement_results", {}).get("soft_constraints_passed", 0)}/{constraints.get("enforcement_results", {}).get("soft_constraints_passed", 0) + constraints.get("enforcement_results", {}).get("soft_constraints_failed", 0)}

**Privacy Validation:**
- Exact Duplicates: {privacy.get("exact_duplicates_found", 0)}
- Min NN Distance: {privacy.get("minimum_nn_distance", float('inf')):.4f} (threshold: {privacy.get("nn_distance_threshold", 0.1)})
- PII Violations: {privacy.get("pii_violations", 0)}

**Drift Analysis:**
- Columns Analyzed: {drift.get("columns_analyzed", 0)} ({drift.get("numeric_columns_analyzed", 0)} numeric, {drift.get("categorical_columns_analyzed", 0)} categorical)
- Columns with Drift: {drift.get("columns_with_drift", 0)} ({drift.get("drift_percentage", 0):.1f}%)

---
*Report generated by SDV Pipeline v{run_report.get("version", "unknown")} at {run_report.get("timestamp", "unknown")}*
"""

        return markdown

    def write_markdown_report(self, run_report: Dict[str, Any], output_path: Path) -> Path:
        """Write markdown report to file.

        Args:
            run_report: Run report dictionary
            output_path: Output file path

        Returns:
            Path to written file
        """
        markdown_content = self.generate_markdown_report(run_report)

        with open(output_path, 'w') as f:
            f.write(markdown_content)

        self.logger.info(f"Markdown report written to: {output_path}")
        return output_path