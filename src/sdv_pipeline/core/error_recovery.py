"""Error recovery and retry mechanisms for synthetic data generation pipeline."""

import time
import traceback
from enum import Enum
from typing import Dict, List, Any, Optional, Callable, Union, Type
from dataclasses import dataclass
from functools import wraps
import pandas as pd

from .logging_config import get_logger, BankingLogEvents, log_banking_event


class ErrorSeverity(Enum):
    """Error severity levels for recovery decisions."""
    LOW = "low"          # Minor issues, continue processing
    MEDIUM = "medium"    # Moderate issues, retry with fallback
    HIGH = "high"        # Serious issues, abort operation
    CRITICAL = "critical"  # System-level failures, emergency stop


class RecoveryAction(Enum):
    """Available recovery actions."""
    RETRY = "retry"                    # Retry operation with same parameters
    RETRY_WITH_FALLBACK = "fallback"   # Retry with degraded parameters
    SKIP = "skip"                      # Skip this operation, continue
    ABORT = "abort"                    # Abort entire pipeline
    EMERGENCY_STOP = "emergency_stop"  # Immediate halt with cleanup


@dataclass
class ErrorContext:
    """Context information for error recovery decisions."""
    operation_name: str
    attempt_number: int
    max_retries: int
    error_type: str
    error_message: str
    stack_trace: str
    data_state: Optional[Dict[str, Any]] = None
    constraint_name: Optional[str] = None
    stage: Optional[int] = None
    severity: ErrorSeverity = ErrorSeverity.MEDIUM


@dataclass
class RecoveryStrategy:
    """Recovery strategy configuration."""
    max_retries: int = 3
    base_delay: float = 1.0
    backoff_multiplier: float = 2.0
    max_delay: float = 60.0
    fallback_enabled: bool = True
    emergency_stop_conditions: List[str] = None

    def __post_init__(self):
        if self.emergency_stop_conditions is None:
            self.emergency_stop_conditions = [
                "MemoryError",
                "SystemExit",
                "KeyboardInterrupt",
                "OutOfMemoryError"
            ]


class ErrorRecoveryManager:
    """Centralized error recovery and retry management."""

    def __init__(self, strategy: RecoveryStrategy = None):
        """Initialize error recovery manager.

        Args:
            strategy: Recovery strategy configuration
        """
        self.strategy = strategy or RecoveryStrategy()
        self.logger = get_logger(__name__)

        # Error classification rules
        self.error_severity_map = {
            "MemoryError": ErrorSeverity.CRITICAL,
            "SystemExit": ErrorSeverity.CRITICAL,
            "KeyboardInterrupt": ErrorSeverity.CRITICAL,
            "ValueError": ErrorSeverity.MEDIUM,
            "TypeError": ErrorSeverity.MEDIUM,
            "KeyError": ErrorSeverity.MEDIUM,
            "IndexError": ErrorSeverity.MEDIUM,
            "AttributeError": ErrorSeverity.MEDIUM,
            "ImportError": ErrorSeverity.HIGH,
            "ModuleNotFoundError": ErrorSeverity.HIGH,
            "FileNotFoundError": ErrorSeverity.HIGH,
            "PermissionError": ErrorSeverity.HIGH,
            "ConnectionError": ErrorSeverity.MEDIUM,
            "TimeoutError": ErrorSeverity.MEDIUM,
        }

        # Recovery decision matrix
        self.recovery_matrix = {
            ErrorSeverity.LOW: RecoveryAction.RETRY,
            ErrorSeverity.MEDIUM: RecoveryAction.RETRY_WITH_FALLBACK,
            ErrorSeverity.HIGH: RecoveryAction.SKIP,
            ErrorSeverity.CRITICAL: RecoveryAction.EMERGENCY_STOP,
        }

    def classify_error(self, error: Exception, context: Dict[str, Any] = None) -> ErrorSeverity:
        """Classify error severity based on type and context.

        Args:
            error: Exception that occurred
            context: Additional context for classification

        Returns:
            ErrorSeverity level
        """
        error_type = type(error).__name__

        # Check emergency stop conditions first
        if error_type in self.strategy.emergency_stop_conditions:
            return ErrorSeverity.CRITICAL

        # Use predefined severity mapping
        severity = self.error_severity_map.get(error_type, ErrorSeverity.MEDIUM)

        # Context-specific adjustments
        if context:
            # Banking-specific critical errors
            if context.get('operation_name') == 'privacy_check' and 'violation' in str(error).lower():
                return ErrorSeverity.CRITICAL

            # Data corruption errors
            if 'corrupt' in str(error).lower() or 'integrity' in str(error).lower():
                return ErrorSeverity.HIGH

            # Resource exhaustion
            if 'memory' in str(error).lower() or 'disk' in str(error).lower():
                return ErrorSeverity.HIGH

        return severity

    def decide_recovery_action(self, error_context: ErrorContext) -> RecoveryAction:
        """Decide recovery action based on error context.

        Args:
            error_context: Error context information

        Returns:
            RecoveryAction to take
        """
        # Check if max retries exceeded
        if error_context.attempt_number >= self.strategy.max_retries:
            if error_context.severity in [ErrorSeverity.LOW, ErrorSeverity.MEDIUM]:
                return RecoveryAction.SKIP
            else:
                return RecoveryAction.ABORT

        # Use recovery matrix
        base_action = self.recovery_matrix.get(error_context.severity, RecoveryAction.RETRY)

        # Special cases for banking operations
        if error_context.constraint_name and 'PRIVACY' in error_context.constraint_name.upper():
            return RecoveryAction.ABORT  # Never skip privacy constraints

        if error_context.operation_name == 'data_synthesis' and error_context.severity == ErrorSeverity.HIGH:
            return RecoveryAction.ABORT  # Don't continue with corrupted synthesis

        return base_action

    def calculate_delay(self, attempt_number: int) -> float:
        """Calculate delay before retry using exponential backoff.

        Args:
            attempt_number: Current attempt number (1-based)

        Returns:
            Delay in seconds
        """
        delay = self.strategy.base_delay * (self.strategy.backoff_multiplier ** (attempt_number - 1))
        return min(delay, self.strategy.max_delay)

    def execute_with_recovery(
        self,
        operation: Callable,
        operation_name: str,
        *args,
        fallback_operation: Optional[Callable] = None,
        context: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Any:
        """Execute operation with automatic error recovery.

        Args:
            operation: Primary operation to execute
            operation_name: Name of the operation for logging
            *args: Arguments for the operation
            fallback_operation: Alternative operation to try if primary fails
            context: Additional context for error classification
            **kwargs: Keyword arguments for the operation

        Returns:
            Result of successful operation

        Raises:
            Exception: If all recovery attempts fail
        """
        correlation_id = self.logger.new_correlation_id()

        log_banking_event(
            self.logger,
            "operation_start",
            f"Starting operation with recovery: {operation_name}",
            operation_name=operation_name,
            correlation_id=correlation_id
        )

        last_error = None

        for attempt in range(1, self.strategy.max_retries + 1):
            try:
                log_banking_event(
                    self.logger,
                    "operation_attempt",
                    f"Attempting operation: {operation_name}",
                    operation_name=operation_name,
                    attempt_number=attempt,
                    max_retries=self.strategy.max_retries
                )

                # Execute primary operation
                result = operation(*args, **kwargs)

                log_banking_event(
                    self.logger,
                    "operation_success",
                    f"Operation completed successfully: {operation_name}",
                    operation_name=operation_name,
                    attempt_number=attempt
                )

                return result

            except Exception as error:
                last_error = error
                severity = self.classify_error(error, context)

                error_context = ErrorContext(
                    operation_name=operation_name,
                    attempt_number=attempt,
                    max_retries=self.strategy.max_retries,
                    error_type=type(error).__name__,
                    error_message=str(error),
                    stack_trace=traceback.format_exc(),
                    severity=severity,
                    constraint_name=context.get('constraint_name') if context else None,
                    stage=context.get('stage') if context else None
                )

                log_banking_event(
                    self.logger,
                    BankingLogEvents.SECURITY_EVENT if severity == ErrorSeverity.CRITICAL else "operation_error",
                    f"Operation failed: {operation_name}",
                    operation_name=operation_name,
                    attempt_number=attempt,
                    error_type=error_context.error_type,
                    error_message=error_context.error_message,
                    severity=severity.value
                )

                recovery_action = self.decide_recovery_action(error_context)

                if recovery_action == RecoveryAction.EMERGENCY_STOP:
                    log_banking_event(
                        self.logger,
                        BankingLogEvents.SECURITY_EVENT,
                        f"Emergency stop triggered: {operation_name}",
                        operation_name=operation_name,
                        error_type=error_context.error_type,
                        recovery_action=recovery_action.value
                    )
                    raise error

                elif recovery_action == RecoveryAction.ABORT:
                    log_banking_event(
                        self.logger,
                        "operation_aborted",
                        f"Operation aborted: {operation_name}",
                        operation_name=operation_name,
                        recovery_action=recovery_action.value
                    )
                    raise error

                elif recovery_action == RecoveryAction.SKIP:
                    log_banking_event(
                        self.logger,
                        "operation_skipped",
                        f"Operation skipped after failures: {operation_name}",
                        operation_name=operation_name,
                        recovery_action=recovery_action.value
                    )
                    return None

                elif recovery_action == RecoveryAction.RETRY_WITH_FALLBACK and fallback_operation:
                    log_banking_event(
                        self.logger,
                        "fallback_attempt",
                        f"Attempting fallback operation: {operation_name}",
                        operation_name=operation_name,
                        attempt_number=attempt
                    )

                    try:
                        result = fallback_operation(*args, **kwargs)

                        log_banking_event(
                            self.logger,
                            "fallback_success",
                            f"Fallback operation succeeded: {operation_name}",
                            operation_name=operation_name,
                            attempt_number=attempt
                        )

                        return result
                    except Exception as fallback_error:
                        log_banking_event(
                            self.logger,
                            "fallback_failed",
                            f"Fallback operation failed: {operation_name}",
                            operation_name=operation_name,
                            fallback_error=str(fallback_error)
                        )

                # Wait before retry
                if attempt < self.strategy.max_retries:
                    delay = self.calculate_delay(attempt)
                    log_banking_event(
                        self.logger,
                        "retry_delay",
                        f"Waiting before retry: {operation_name}",
                        operation_name=operation_name,
                        delay_seconds=delay,
                        next_attempt=attempt + 1
                    )
                    time.sleep(delay)

        # All retries exhausted
        log_banking_event(
            self.logger,
            "operation_failed_final",
            f"Operation failed after all retries: {operation_name}",
            operation_name=operation_name,
            total_attempts=self.strategy.max_retries,
            final_error=str(last_error)
        )

        raise last_error


def with_recovery(
    operation_name: str = None,
    strategy: RecoveryStrategy = None,
    fallback_operation: Callable = None,
    context: Dict[str, Any] = None
):
    """Decorator for automatic error recovery.

    Args:
        operation_name: Name of the operation for logging
        strategy: Recovery strategy to use
        fallback_operation: Fallback operation function
        context: Additional context for error classification

    Returns:
        Decorated function with error recovery
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            recovery_manager = ErrorRecoveryManager(strategy)
            actual_operation_name = operation_name or func.__name__

            return recovery_manager.execute_with_recovery(
                func,
                actual_operation_name,
                *args,
                fallback_operation=fallback_operation,
                context=context,
                **kwargs
            )
        return wrapper
    return decorator


class DataIntegrityChecker:
    """Data integrity validation for error recovery decisions."""

    @staticmethod
    def validate_dataframe(df: pd.DataFrame, operation_name: str) -> bool:
        """Validate DataFrame integrity.

        Args:
            df: DataFrame to validate
            operation_name: Name of operation that produced the DataFrame

        Returns:
            True if valid, False otherwise

        Raises:
            ValueError: If DataFrame is critically corrupted
        """
        logger = get_logger(__name__)

        if df is None:
            raise ValueError(f"DataFrame is None after {operation_name}")

        if df.empty:
            log_banking_event(
                logger,
                "data_integrity_warning",
                f"DataFrame is empty after {operation_name}",
                operation_name=operation_name,
                row_count=0
            )
            return False

        # Check for excessive NaN values
        total_cells = df.size
        nan_cells = df.isna().sum().sum()
        nan_ratio = nan_cells / total_cells if total_cells > 0 else 0

        if nan_ratio > 0.5:  # More than 50% NaN
            log_banking_event(
                logger,
                "data_integrity_warning",
                f"High NaN ratio detected after {operation_name}",
                operation_name=operation_name,
                nan_ratio=nan_ratio,
                total_cells=total_cells,
                nan_cells=nan_cells
            )
            return False

        # Check for duplicate columns
        duplicate_columns = df.columns[df.columns.duplicated()].tolist()
        if duplicate_columns:
            log_banking_event(
                logger,
                "data_integrity_warning",
                f"Duplicate columns detected after {operation_name}",
                operation_name=operation_name,
                duplicate_columns=duplicate_columns
            )

        # Check for memory corruption signs
        try:
            _ = df.dtypes
            _ = df.shape
            _ = df.index
        except Exception as e:
            raise ValueError(f"DataFrame corruption detected after {operation_name}: {str(e)}")

        log_banking_event(
            logger,
            "data_integrity_passed",
            f"DataFrame integrity validated after {operation_name}",
            operation_name=operation_name,
            shape=df.shape,
            nan_ratio=nan_ratio
        )

        return True

    @staticmethod
    def compare_dataframes(df_before: pd.DataFrame, df_after: pd.DataFrame, operation_name: str) -> Dict[str, Any]:
        """Compare DataFrames before and after operation.

        Args:
            df_before: DataFrame before operation
            df_after: DataFrame after operation
            operation_name: Name of operation

        Returns:
            Comparison statistics
        """
        logger = get_logger(__name__)

        comparison = {
            "shape_changed": df_before.shape != df_after.shape,
            "columns_changed": not df_before.columns.equals(df_after.columns),
            "dtypes_changed": not df_before.dtypes.equals(df_after.dtypes),
            "shape_before": df_before.shape,
            "shape_after": df_after.shape,
            "row_diff": df_after.shape[0] - df_before.shape[0],
            "col_diff": df_after.shape[1] - df_before.shape[1]
        }

        # Check for unexpected changes
        unexpected_changes = []
        if comparison["shape_changed"] and operation_name not in ["filter", "sample", "group_cardinality"]:
            unexpected_changes.append("shape_change")

        if comparison["columns_changed"] and operation_name not in ["feature_engineering", "encoding"]:
            unexpected_changes.append("column_change")

        if unexpected_changes:
            log_banking_event(
                logger,
                "data_integrity_warning",
                f"Unexpected data changes during {operation_name}",
                operation_name=operation_name,
                unexpected_changes=unexpected_changes,
                comparison=comparison
            )

        return comparison


# Banking-specific recovery strategies
BANKING_RECOVERY_STRATEGIES = {
    "data_generation": RecoveryStrategy(
        max_retries=3,
        base_delay=2.0,
        backoff_multiplier=2.0,
        fallback_enabled=True,
        emergency_stop_conditions=["MemoryError", "SystemExit", "KeyboardInterrupt"]
    ),

    "constraint_enforcement": RecoveryStrategy(
        max_retries=2,
        base_delay=1.0,
        backoff_multiplier=1.5,
        fallback_enabled=True,
        emergency_stop_conditions=["MemoryError", "SystemExit", "KeyboardInterrupt", "PrivacyViolationError"]
    ),

    "privacy_validation": RecoveryStrategy(
        max_retries=1,  # Don't retry privacy checks extensively
        base_delay=0.5,
        backoff_multiplier=1.0,
        fallback_enabled=False,
        emergency_stop_conditions=["MemoryError", "SystemExit", "KeyboardInterrupt", "PrivacyViolationError"]
    ),

    "model_training": RecoveryStrategy(
        max_retries=5,
        base_delay=5.0,
        backoff_multiplier=2.0,
        max_delay=300.0,  # 5 minutes max
        fallback_enabled=True,
        emergency_stop_conditions=["MemoryError", "SystemExit", "KeyboardInterrupt"]
    )
}