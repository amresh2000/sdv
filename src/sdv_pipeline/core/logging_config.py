"""Structured logging configuration with JSON format and correlation IDs."""

import json
import logging
import logging.config
import uuid
import contextvars
from datetime import datetime, timezone
from typing import Dict, Any, Optional
import sys
import os

# Context variable to store correlation ID across async operations
correlation_id_var: contextvars.ContextVar[str] = contextvars.ContextVar('correlation_id', default=None)


class CorrelationIDFilter(logging.Filter):
    """Add correlation ID to log records."""

    def filter(self, record):
        correlation_id = correlation_id_var.get()
        if correlation_id is None:
            correlation_id = str(uuid.uuid4())[:8]  # Short correlation ID
            correlation_id_var.set(correlation_id)

        record.correlation_id = correlation_id
        return True


class JSONFormatter(logging.Formatter):
    """JSON formatter for structured logging."""

    def __init__(self, include_source: bool = True):
        """Initialize JSON formatter.

        Args:
            include_source: Whether to include source file info in logs
        """
        super().__init__()
        self.include_source = include_source

    def format(self, record):
        """Format log record as JSON."""
        log_obj = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": getattr(record, 'correlation_id', 'unknown'),
            "process_id": os.getpid(),
            "thread_id": record.thread,
        }

        # Add source information for debugging
        if self.include_source:
            log_obj.update({
                "module": record.module,
                "function": record.funcName,
                "line": record.lineno,
                "pathname": record.pathname
            })

        # Add exception information if present
        if record.exc_info:
            log_obj["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
                "traceback": self.formatException(record.exc_info)
            }

        # Add extra fields from record
        extra_fields = {}
        for key, value in record.__dict__.items():
            if key not in ('name', 'msg', 'args', 'levelname', 'levelno', 'pathname',
                          'filename', 'module', 'lineno', 'funcName', 'created',
                          'msecs', 'relativeCreated', 'thread', 'threadName',
                          'processName', 'process', 'stack_info', 'exc_info',
                          'exc_text', 'message', 'correlation_id'):
                extra_fields[key] = value

        if extra_fields:
            log_obj["extra"] = extra_fields

        return json.dumps(log_obj, default=str, ensure_ascii=False)


class StructuredLogger:
    """Structured logging helper with correlation ID management."""

    def __init__(self, logger_name: str):
        """Initialize structured logger.

        Args:
            logger_name: Name of the logger
        """
        self.logger = logging.getLogger(logger_name)

    def set_correlation_id(self, correlation_id: str) -> str:
        """Set correlation ID for current context.

        Args:
            correlation_id: Correlation ID to set

        Returns:
            The correlation ID that was set
        """
        correlation_id_var.set(correlation_id)
        return correlation_id

    def new_correlation_id(self) -> str:
        """Generate and set new correlation ID.

        Returns:
            The new correlation ID
        """
        correlation_id = str(uuid.uuid4())[:8]
        correlation_id_var.set(correlation_id)
        return correlation_id

    def get_correlation_id(self) -> Optional[str]:
        """Get current correlation ID.

        Returns:
            Current correlation ID or None
        """
        return correlation_id_var.get()

    def info(self, message: str, **kwargs):
        """Log info message with structured data."""
        self.logger.info(message, extra=kwargs)

    def warning(self, message: str, **kwargs):
        """Log warning message with structured data."""
        self.logger.warning(message, extra=kwargs)

    def error(self, message: str, **kwargs):
        """Log error message with structured data."""
        self.logger.error(message, extra=kwargs)

    def debug(self, message: str, **kwargs):
        """Log debug message with structured data."""
        self.logger.debug(message, extra=kwargs)

    def critical(self, message: str, **kwargs):
        """Log critical message with structured data."""
        self.logger.critical(message, extra=kwargs)

    def exception(self, message: str, **kwargs):
        """Log exception with structured data."""
        self.logger.exception(message, extra=kwargs)


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    json_format: bool = True,
    include_source: bool = True,
    correlation_id: Optional[str] = None
) -> str:
    """Setup structured logging configuration.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional log file path
        json_format: Whether to use JSON formatting
        include_source: Whether to include source info in logs
        correlation_id: Initial correlation ID to set

    Returns:
        The correlation ID that was set
    """
    # Convert string level to logging constant
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    # Setup handlers
    handlers = []

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)

    if json_format:
        console_formatter = JSONFormatter(include_source=include_source)
    else:
        console_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - [%(correlation_id)s] - %(message)s'
        )

    console_handler.setFormatter(console_formatter)
    console_handler.addFilter(CorrelationIDFilter())
    handlers.append(console_handler)

    # File handler
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(numeric_level)

        if json_format:
            file_formatter = JSONFormatter(include_source=include_source)
        else:
            file_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - [%(correlation_id)s] - %(message)s'
            )

        file_handler.setFormatter(file_formatter)
        file_handler.addFilter(CorrelationIDFilter())
        handlers.append(file_handler)

    # Configure root logger
    logging.basicConfig(
        level=numeric_level,
        handlers=handlers,
        force=True  # Override any existing configuration
    )

    # Set correlation ID
    if correlation_id:
        correlation_id_var.set(correlation_id)
        return correlation_id
    else:
        new_id = str(uuid.uuid4())[:8]
        correlation_id_var.set(new_id)
        return new_id


def get_logger(name: str) -> StructuredLogger:
    """Get a structured logger instance.

    Args:
        name: Logger name

    Returns:
        StructuredLogger instance
    """
    return StructuredLogger(name)


# Banking-specific log event types
class BankingLogEvents:
    """Predefined log event types for banking operations."""

    # Data generation events
    DATA_GENERATION_START = "data_generation_start"
    DATA_GENERATION_COMPLETE = "data_generation_complete"
    DATA_GENERATION_FAILED = "data_generation_failed"

    # Constraint enforcement events
    CONSTRAINT_ENFORCEMENT_START = "constraint_enforcement_start"
    CONSTRAINT_ENFORCEMENT_COMPLETE = "constraint_enforcement_complete"
    CONSTRAINT_VIOLATION_DETECTED = "constraint_violation_detected"
    CONSTRAINT_REPAIR_APPLIED = "constraint_repair_applied"

    # Privacy and compliance events
    PRIVACY_CHECK_START = "privacy_check_start"
    PRIVACY_CHECK_PASSED = "privacy_check_passed"
    PRIVACY_VIOLATION_DETECTED = "privacy_violation_detected"
    COMPLIANCE_AUDIT_EVENT = "compliance_audit_event"

    # Performance events
    PERFORMANCE_METRIC = "performance_metric"
    RESOURCE_USAGE = "resource_usage"

    # Security events
    SECURITY_EVENT = "security_event"
    ACCESS_CONTROL_EVENT = "access_control_event"


def log_banking_event(
    logger: StructuredLogger,
    event_type: str,
    message: str,
    **additional_data
):
    """Log a banking-specific event with structured data.

    Args:
        logger: StructuredLogger instance
        event_type: Type of banking event
        message: Event message
        **additional_data: Additional structured data
    """
    logger.info(
        message,
        event_type=event_type,
        banking_context=True,
        **additional_data
    )


# Configuration template for production banking environment
BANKING_LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "json": {
            "()": JSONFormatter,
            "include_source": True
        },
        "standard": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - [%(correlation_id)s] - %(message)s"
        }
    },
    "filters": {
        "correlation_id": {
            "()": CorrelationIDFilter
        }
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "INFO",
            "formatter": "json",
            "filters": ["correlation_id"],
            "stream": "ext://sys.stdout"
        },
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "DEBUG",
            "formatter": "json",
            "filters": ["correlation_id"],
            "filename": "logs/sdv_pipeline.log",
            "maxBytes": 10485760,  # 10MB
            "backupCount": 5
        },
        "audit": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "INFO",
            "formatter": "json",
            "filters": ["correlation_id"],
            "filename": "logs/audit.log",
            "maxBytes": 10485760,  # 10MB
            "backupCount": 10
        }
    },
    "loggers": {
        "sdv_pipeline": {
            "level": "DEBUG",
            "handlers": ["console", "file"],
            "propagate": False
        },
        "sdv_pipeline.audit": {
            "level": "INFO",
            "handlers": ["audit"],
            "propagate": False
        }
    },
    "root": {
        "level": "WARNING",
        "handlers": ["console"]
    }
}