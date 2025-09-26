"""Quality gates for comprehensive synthetic data validation."""

import logging
from typing import Dict, List, Any, Optional, Tuple
from enum import Enum
import pandas as pd


class QualityGateStatus(Enum):
    """Status values for quality gate checks."""
    PASS = "PASS"
    FAIL = "FAIL"
    WARNING = "WARNING"
    SKIP = "SKIP"


class QualityGateLevel(Enum):
    """Quality gate severity levels."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class QualityGates:
    """Comprehensive quality gates for bank-grade synthetic data validation."""

    def __init__(
        self,
        csr_threshold: float = 0.995,
        privacy_strict: bool = True,
        drift_threshold: float = 0.05
    ):
        """Initialize quality gates.

        Args:
            csr_threshold: Constraint satisfaction rate threshold for HARD constraints
            privacy_strict: If True, fail on any privacy violations
            drift_threshold: Maximum acceptable drift percentage
        """
        self.csr_threshold = csr_threshold
        self.privacy_strict = privacy_strict
        self.drift_threshold = drift_threshold
        self.logger = logging.getLogger(__name__)

    def evaluate_constraint_satisfaction(
        self,
        evaluation_report: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Evaluate constraint satisfaction quality gate.

        Args:
            evaluation_report: Constraint evaluation report

        Returns:
            Quality gate result for constraint satisfaction
        """
        summary = evaluation_report.get("summary", {})
        overall_passed = summary.get("overall_passed", False)
        hard_passed = summary.get("hard_constraints_passed", 0)
        hard_failed = summary.get("hard_constraints_failed", 0)
        soft_passed = summary.get("soft_constraints_passed", 0)
        soft_failed = summary.get("soft_constraints_failed", 0)

        # Calculate satisfaction rates
        total_hard = hard_passed + hard_failed
        total_soft = soft_passed + soft_failed

        hard_csr = hard_passed / total_hard if total_hard > 0 else 1.0
        soft_csr = soft_passed / total_soft if total_soft > 0 else 1.0

        # Determine gate status
        if overall_passed and hard_csr >= self.csr_threshold:
            status = QualityGateStatus.PASS
            level = QualityGateLevel.LOW
            message = f"All HARD constraints passed CSR threshold ({hard_csr:.1%} ≥ {self.csr_threshold:.1%})"
        elif hard_csr >= self.csr_threshold:
            status = QualityGateStatus.WARNING
            level = QualityGateLevel.MEDIUM
            message = f"HARD constraints passed ({hard_csr:.1%}) but some soft constraints failed"
        else:
            status = QualityGateStatus.FAIL
            level = QualityGateLevel.CRITICAL
            message = f"HARD constraint CSR below threshold ({hard_csr:.1%} < {self.csr_threshold:.1%})"

        return {
            "gate_name": "constraint_satisfaction",
            "status": status.value,
            "level": level.value,
            "message": message,
            "metrics": {
                "hard_csr": hard_csr,
                "soft_csr": soft_csr,
                "csr_threshold": self.csr_threshold,
                "hard_passed": hard_passed,
                "hard_failed": hard_failed,
                "soft_passed": soft_passed,
                "soft_failed": soft_failed
            },
            "details": {
                "overall_passed": overall_passed,
                "constraint_results": evaluation_report.get("constraint_results", {})
            }
        }

    def evaluate_privacy_compliance(
        self,
        privacy_report: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Evaluate privacy compliance quality gate.

        Args:
            privacy_report: Privacy validation report

        Returns:
            Quality gate result for privacy compliance
        """
        privacy_passed = privacy_report.get("privacy_passed", False)
        duplicate_results = privacy_report.get("duplicate_detection", {})
        distance_results = privacy_report.get("nn_distance_validation", {})
        pii_results = privacy_report.get("pii_scan", {})

        duplicates_found = duplicate_results.get("duplicates_found", 0)
        min_nn_distance = distance_results.get("min_distance", float('inf'))
        nn_threshold = distance_results.get("threshold", 0.1)
        pii_violations = len(pii_results.get("violations", []))

        # Collect privacy issues
        issues = []
        if duplicates_found > 0:
            issues.append(f"{duplicates_found} exact duplicates found")
        if min_nn_distance < nn_threshold:
            issues.append(f"Min NN distance {min_nn_distance:.4f} below threshold {nn_threshold}")
        if pii_violations > 0:
            issues.append(f"{pii_violations} PII pattern violations")

        # Determine gate status
        if privacy_passed and not issues:
            status = QualityGateStatus.PASS
            level = QualityGateLevel.LOW
            message = "All privacy requirements satisfied (0 duplicates, min NN distance met, PII compliant)"
        elif not issues:
            status = QualityGateStatus.PASS
            level = QualityGateLevel.LOW
            message = "Privacy requirements satisfied"
        else:
            if self.privacy_strict:
                status = QualityGateStatus.FAIL
                level = QualityGateLevel.CRITICAL
            else:
                status = QualityGateStatus.WARNING
                level = QualityGateLevel.HIGH
            message = f"Privacy violations detected: {'; '.join(issues)}"

        return {
            "gate_name": "privacy_compliance",
            "status": status.value,
            "level": level.value,
            "message": message,
            "metrics": {
                "exact_duplicates": duplicates_found,
                "min_nn_distance": min_nn_distance,
                "nn_threshold": nn_threshold,
                "pii_violations": pii_violations,
                "privacy_passed": privacy_passed
            },
            "details": {
                "duplicate_detection": duplicate_results,
                "nn_distance_validation": distance_results,
                "pii_scan": pii_results
            }
        }

    def evaluate_drift_compliance(
        self,
        drift_report: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Evaluate drift compliance quality gate.

        Args:
            drift_report: Drift evaluation report

        Returns:
            Quality gate result for drift compliance
        """
        drift_detected = drift_report.get("drift_detected", False)
        summary = drift_report.get("summary", {})

        columns_analyzed = summary.get("numeric_columns_analyzed", 0) + summary.get("categorical_columns_analyzed", 0)
        columns_with_drift = summary.get("columns_with_drift", 0)
        drift_percentage = summary.get("drift_percentage", 0.0)

        # Determine acceptable drift threshold as percentage
        drift_threshold_pct = self.drift_threshold * 100

        # Determine gate status
        if not drift_detected:
            status = QualityGateStatus.PASS
            level = QualityGateLevel.LOW
            message = f"No drift detected across {columns_analyzed} columns"
        elif drift_percentage <= drift_threshold_pct:
            status = QualityGateStatus.WARNING
            level = QualityGateLevel.MEDIUM
            message = f"Acceptable drift level: {drift_percentage:.1f}% ≤ {drift_threshold_pct:.1f}% threshold"
        else:
            status = QualityGateStatus.FAIL
            level = QualityGateLevel.HIGH
            message = f"Excessive drift: {drift_percentage:.1f}% > {drift_threshold_pct:.1f}% threshold"

        return {
            "gate_name": "drift_compliance",
            "status": status.value,
            "level": level.value,
            "message": message,
            "metrics": {
                "drift_detected": drift_detected,
                "columns_analyzed": columns_analyzed,
                "columns_with_drift": columns_with_drift,
                "drift_percentage": drift_percentage,
                "drift_threshold": drift_threshold_pct
            },
            "details": {
                "column_results": drift_report.get("column_results", {}),
                "worst_drift_columns": drift_report.get("summary", {}).get("worst_drift_columns", [])
            }
        }

    def evaluate_data_quality(
        self,
        real_df: pd.DataFrame,
        synthetic_df: pd.DataFrame,
        processing_report: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Evaluate basic data quality metrics.

        Args:
            real_df: Original real data
            synthetic_df: Generated synthetic data
            processing_report: Post-processing report

        Returns:
            Quality gate result for data quality
        """
        issues = []
        metrics = {}

        # Row count validation
        real_rows = len(real_df)
        synthetic_rows = len(synthetic_df)
        metrics["real_rows"] = real_rows
        metrics["synthetic_rows"] = synthetic_rows
        metrics["row_ratio"] = synthetic_rows / real_rows if real_rows > 0 else 0

        # Column alignment
        real_columns = set(real_df.columns)
        synthetic_columns = set(synthetic_df.columns)
        missing_columns = real_columns - synthetic_columns
        extra_columns = synthetic_columns - real_columns

        metrics["columns_aligned"] = len(missing_columns) == 0 and len(extra_columns) == 0
        metrics["missing_columns"] = list(missing_columns)
        metrics["extra_columns"] = list(extra_columns)

        if missing_columns:
            issues.append(f"{len(missing_columns)} missing columns: {list(missing_columns)[:3]}")
        if extra_columns:
            issues.append(f"{len(extra_columns)} extra columns: {list(extra_columns)[:3]}")

        # Null rate comparison
        if not missing_columns and not extra_columns:
            common_columns = list(real_columns & synthetic_columns)
            null_rate_issues = 0

            for col in common_columns:
                real_null_rate = real_df[col].isnull().mean()
                synthetic_null_rate = synthetic_df[col].isnull().mean()

                # Flag if null rates differ by more than 10%
                if abs(real_null_rate - synthetic_null_rate) > 0.1:
                    null_rate_issues += 1

            if null_rate_issues > 0:
                issues.append(f"{null_rate_issues} columns with significant null rate changes")

            metrics["null_rate_issues"] = null_rate_issues

        # Processing repairs
        total_repairs = processing_report.get("total_repairs", 0)
        metrics["total_repairs"] = total_repairs

        if total_repairs > synthetic_rows * 0.1:  # >10% repairs might indicate issues
            issues.append(f"High repair rate: {total_repairs} repairs ({total_repairs/synthetic_rows:.1%})")

        # Determine gate status
        if not issues:
            status = QualityGateStatus.PASS
            level = QualityGateLevel.LOW
            message = f"Data quality validated: {synthetic_rows} rows, {len(synthetic_columns)} columns"
        elif len(issues) == 1 and "repair rate" in issues[0]:
            status = QualityGateStatus.WARNING
            level = QualityGateLevel.MEDIUM
            message = f"Data quality acceptable with issues: {'; '.join(issues)}"
        else:
            status = QualityGateStatus.FAIL
            level = QualityGateLevel.HIGH
            message = f"Data quality issues detected: {'; '.join(issues)}"

        return {
            "gate_name": "data_quality",
            "status": status.value,
            "level": level.value,
            "message": message,
            "metrics": metrics,
            "details": {
                "issues": issues,
                "processing_report": processing_report
            }
        }

    def evaluate_all_gates(
        self,
        real_df: pd.DataFrame,
        synthetic_df: pd.DataFrame,
        evaluation_report: Dict[str, Any],
        privacy_report: Dict[str, Any],
        drift_report: Dict[str, Any],
        processing_report: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Run all quality gates and determine overall pass/fail.

        Args:
            real_df: Original real data
            synthetic_df: Generated synthetic data
            evaluation_report: Constraint evaluation results
            privacy_report: Privacy validation results
            drift_report: Drift evaluation results
            processing_report: Post-processing results

        Returns:
            Complete quality gates report
        """
        self.logger.info("Running comprehensive quality gates evaluation...")

        # Run individual quality gates
        constraint_gate = self.evaluate_constraint_satisfaction(evaluation_report)
        privacy_gate = self.evaluate_privacy_compliance(privacy_report)
        drift_gate = self.evaluate_drift_compliance(drift_report)
        data_quality_gate = self.evaluate_data_quality(real_df, synthetic_df, processing_report)

        gates = [constraint_gate, privacy_gate, drift_gate, data_quality_gate]

        # Determine overall result
        critical_failures = [g for g in gates if g["status"] == "FAIL" and g["level"] == "CRITICAL"]
        high_failures = [g for g in gates if g["status"] == "FAIL" and g["level"] == "HIGH"]
        any_failures = [g for g in gates if g["status"] == "FAIL"]
        warnings = [g for g in gates if g["status"] == "WARNING"]

        # Overall pass/fail logic
        if critical_failures:
            overall_status = QualityGateStatus.FAIL
            overall_message = f"CRITICAL failures in {len(critical_failures)} gates"
        elif high_failures:
            overall_status = QualityGateStatus.FAIL
            overall_message = f"HIGH severity failures in {len(high_failures)} gates"
        elif any_failures:
            overall_status = QualityGateStatus.FAIL
            overall_message = f"Failures in {len(any_failures)} gates"
        elif warnings:
            overall_status = QualityGateStatus.WARNING
            overall_message = f"Passed with {len(warnings)} warnings"
        else:
            overall_status = QualityGateStatus.PASS
            overall_message = "All quality gates passed"

        # Count results by status
        status_counts = {
            "PASS": len([g for g in gates if g["status"] == "PASS"]),
            "WARNING": len([g for g in gates if g["status"] == "WARNING"]),
            "FAIL": len([g for g in gates if g["status"] == "FAIL"]),
            "SKIP": len([g for g in gates if g["status"] == "SKIP"])
        }

        quality_gates_report = {
            "overall_status": overall_status.value,
            "overall_message": overall_message,
            "overall_passed": overall_status == QualityGateStatus.PASS,
            "gates_run": len(gates),
            "status_counts": status_counts,
            "individual_gates": {
                gate["gate_name"]: gate for gate in gates
            },
            "summary": {
                "constraint_satisfaction": constraint_gate["status"],
                "privacy_compliance": privacy_gate["status"],
                "drift_compliance": drift_gate["status"],
                "data_quality": data_quality_gate["status"]
            },
            "configuration": {
                "csr_threshold": self.csr_threshold,
                "privacy_strict": self.privacy_strict,
                "drift_threshold": self.drift_threshold
            }
        }

        # Log results
        if overall_status == QualityGateStatus.PASS:
            self.logger.info(f"✓ Quality Gates: {overall_message}")
        elif overall_status == QualityGateStatus.WARNING:
            self.logger.warning(f"⚠ Quality Gates: {overall_message}")
        else:
            self.logger.error(f"✗ Quality Gates: {overall_message}")

        # Log individual gate results
        for gate in gates:
            gate_status = gate["status"]
            gate_name = gate["gate_name"]
            gate_message = gate["message"]

            if gate_status == "PASS":
                self.logger.info(f"  ✓ {gate_name}: {gate_message}")
            elif gate_status == "WARNING":
                self.logger.warning(f"  ⚠ {gate_name}: {gate_message}")
            else:
                self.logger.error(f"  ✗ {gate_name}: {gate_message}")

        return quality_gates_report