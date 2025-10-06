"""Resource monitoring with automatic scaling."""

import psutil
import time
import threading
import queue
from typing import Dict, Any, Optional, Callable, List, NamedTuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import statistics
from enum import Enum

from .logging_config import get_logger, BankingLogEvents, log_banking_event


class ResourceType(Enum):
    """Types of system resources to monitor."""
    CPU = "cpu"
    MEMORY = "memory"
    DISK = "disk"
    NETWORK = "network"


class AlertSeverity(Enum):
    """Alert severity levels."""
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class ResourceThreshold:
    """Resource threshold configuration."""
    resource_type: ResourceType
    warning_threshold: float
    critical_threshold: float
    sustained_duration_seconds: float = 30.0


@dataclass
class ResourceMetrics:
    """Current resource metrics."""
    timestamp: float
    cpu_percent: float
    memory_percent: float
    memory_available_gb: float
    disk_usage_percent: Dict[str, float]
    network_io: Dict[str, Any]
    process_cpu_percent: float
    process_memory_mb: float
    process_threads: int


class ResourceAlert(NamedTuple):
    """Resource alert."""
    timestamp: float
    severity: AlertSeverity
    resource_type: ResourceType
    message: str
    current_value: float
    threshold_value: float


class ResourceMonitor:
    """System resource monitor with alerting."""

    def __init__(self,
                 monitoring_interval: float = 5.0,
                 history_size: int = 100):
        """Initialize resource monitor.

        Args:
            monitoring_interval: Interval between checks in seconds
            history_size: Number of historical readings to keep
        """
        self.monitoring_interval = monitoring_interval
        self.history_size = history_size
        self.logger = get_logger(__name__)

        # Monitoring state
        self.running = False
        self.monitor_thread: Optional[threading.Thread] = None
        self.metrics_history: List[ResourceMetrics] = []
        self.alerts_queue: queue.Queue = queue.Queue()

        # Thresholds
        self.thresholds: List[ResourceThreshold] = [
            ResourceThreshold(ResourceType.CPU, 80.0, 95.0, 30.0),
            ResourceThreshold(ResourceType.MEMORY, 85.0, 95.0, 30.0),
            ResourceThreshold(ResourceType.DISK, 85.0, 95.0, 60.0),
        ]

        # Alert callbacks
        self.alert_callbacks: List[Callable[[ResourceAlert], None]] = []

        # Process reference for detailed monitoring
        self.process = psutil.Process()

    def add_threshold(self, threshold: ResourceThreshold):
        """Add resource threshold.

        Args:
            threshold: Resource threshold configuration
        """
        self.thresholds.append(threshold)

    def add_alert_callback(self, callback: Callable[[ResourceAlert], None]):
        """Add alert callback function.

        Args:
            callback: Function to call when alert is triggered
        """
        self.alert_callbacks.append(callback)

    def get_current_metrics(self) -> ResourceMetrics:
        """Get current system resource metrics.

        Returns:
            Current resource metrics
        """
        # System metrics
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk_usage = {}

        # Get disk usage for all mounted drives
        for partition in psutil.disk_partitions():
            try:
                usage = psutil.disk_usage(partition.mountpoint)
                disk_usage[partition.mountpoint] = (usage.used / usage.total) * 100
            except PermissionError:
                # Can't access some system partitions
                continue

        # Network I/O
        network_io = psutil.net_io_counters()._asdict() if psutil.net_io_counters() else {}

        # Process-specific metrics
        process_cpu = self.process.cpu_percent()
        process_memory = self.process.memory_info().rss / (1024 * 1024)  # MB
        process_threads = self.process.num_threads()

        return ResourceMetrics(
            timestamp=time.time(),
            cpu_percent=cpu_percent,
            memory_percent=memory.percent,
            memory_available_gb=memory.available / (1024**3),
            disk_usage_percent=disk_usage,
            network_io=network_io,
            process_cpu_percent=process_cpu,
            process_memory_mb=process_memory,
            process_threads=process_threads
        )

    def check_thresholds(self, metrics: ResourceMetrics):
        """Check if current metrics violate thresholds.

        Args:
            metrics: Current resource metrics
        """
        for threshold in self.thresholds:
            current_value = None

            if threshold.resource_type == ResourceType.CPU:
                current_value = metrics.cpu_percent
            elif threshold.resource_type == ResourceType.MEMORY:
                current_value = metrics.memory_percent
            elif threshold.resource_type == ResourceType.DISK:
                # Use maximum disk usage across all drives
                if metrics.disk_usage_percent:
                    current_value = max(metrics.disk_usage_percent.values())

            if current_value is None:
                continue

            # Check for sustained violations
            if self._is_sustained_violation(threshold, current_value):
                # Determine severity
                if current_value >= threshold.critical_threshold:
                    severity = AlertSeverity.CRITICAL
                    threshold_value = threshold.critical_threshold
                elif current_value >= threshold.warning_threshold:
                    severity = AlertSeverity.WARNING
                    threshold_value = threshold.warning_threshold
                else:
                    continue

                alert = ResourceAlert(
                    timestamp=time.time(),
                    severity=severity,
                    resource_type=threshold.resource_type,
                    message=f"{threshold.resource_type.value.upper()} usage {current_value:.1f}% exceeds {threshold_value:.1f}% threshold",
                    current_value=current_value,
                    threshold_value=threshold_value
                )

                self._trigger_alert(alert)

    def _is_sustained_violation(self, threshold: ResourceThreshold, current_value: float) -> bool:
        """Check if threshold violation is sustained.

        Args:
            threshold: Resource threshold
            current_value: Current metric value

        Returns:
            True if violation is sustained
        """
        if current_value < threshold.warning_threshold:
            return False

        # Check if violation has been sustained
        cutoff_time = time.time() - threshold.sustained_duration_seconds
        recent_metrics = [m for m in self.metrics_history if m.timestamp >= cutoff_time]

        if len(recent_metrics) < 3:  # Need at least 3 readings
            return False

        violation_count = 0
        for metrics in recent_metrics:
            metric_value = None

            if threshold.resource_type == ResourceType.CPU:
                metric_value = metrics.cpu_percent
            elif threshold.resource_type == ResourceType.MEMORY:
                metric_value = metrics.memory_percent
            elif threshold.resource_type == ResourceType.DISK:
                if metrics.disk_usage_percent:
                    metric_value = max(metrics.disk_usage_percent.values())

            if metric_value and metric_value >= threshold.warning_threshold:
                violation_count += 1

        # Violation is sustained if >75% of recent readings exceed threshold
        return violation_count / len(recent_metrics) > 0.75

    def _trigger_alert(self, alert: ResourceAlert):
        """Trigger alert and notify callbacks.

        Args:
            alert: Resource alert
        """
        self.alerts_queue.put(alert)

        # Log alert
        log_banking_event(
            self.logger,
            BankingLogEvents.SECURITY_EVENT if alert.severity == AlertSeverity.CRITICAL else "resource_alert",
            f"Resource alert: {alert.message}",
            severity=alert.severity.value,
            resource_type=alert.resource_type.value,
            current_value=alert.current_value,
            threshold_value=alert.threshold_value
        )

        # Notify callbacks
        for callback in self.alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                self.logger.error(f"Alert callback failed: {str(e)}")

    def _monitor_loop(self):
        """Main monitoring loop."""
        while self.running:
            try:
                # Get current metrics
                metrics = self.get_current_metrics()

                # Add to history
                self.metrics_history.append(metrics)

                # Trim history
                if len(self.metrics_history) > self.history_size:
                    self.metrics_history = self.metrics_history[-self.history_size:]

                # Check thresholds
                self.check_thresholds(metrics)

                # Log periodic metrics
                if len(self.metrics_history) % 12 == 0:  # Every ~1 minute with 5s interval
                    log_banking_event(
                        self.logger,
                        BankingLogEvents.PERFORMANCE_METRIC,
                        "Resource metrics update",
                        cpu_percent=metrics.cpu_percent,
                        memory_percent=metrics.memory_percent,
                        memory_available_gb=round(metrics.memory_available_gb, 2),
                        process_memory_mb=round(metrics.process_memory_mb, 2),
                        process_threads=metrics.process_threads
                    )

                time.sleep(self.monitoring_interval)

            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {str(e)}")
                time.sleep(self.monitoring_interval)

    def start(self):
        """Start resource monitoring."""
        if self.running:
            return

        self.running = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()

        log_banking_event(
            self.logger,
            "resource_monitoring_started",
            "Resource monitoring started",
            monitoring_interval=self.monitoring_interval,
            thresholds_count=len(self.thresholds)
        )

    def stop(self):
        """Stop resource monitoring."""
        self.running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=10)

        log_banking_event(
            self.logger,
            "resource_monitoring_stopped",
            "Resource monitoring stopped"
        )

    def get_metrics_summary(self, minutes: int = 5) -> Dict[str, Any]:
        """Get summary of recent metrics.

        Args:
            minutes: Number of minutes to summarize

        Returns:
            Dictionary with metrics summary
        """
        cutoff_time = time.time() - (minutes * 60)
        recent_metrics = [m for m in self.metrics_history if m.timestamp >= cutoff_time]

        if not recent_metrics:
            return {}

        cpu_values = [m.cpu_percent for m in recent_metrics]
        memory_values = [m.memory_percent for m in recent_metrics]
        process_memory_values = [m.process_memory_mb for m in recent_metrics]

        return {
            "period_minutes": minutes,
            "sample_count": len(recent_metrics),
            "cpu": {
                "avg": statistics.mean(cpu_values),
                "max": max(cpu_values),
                "min": min(cpu_values),
                "current": recent_metrics[-1].cpu_percent
            },
            "memory": {
                "avg": statistics.mean(memory_values),
                "max": max(memory_values),
                "min": min(memory_values),
                "current": recent_metrics[-1].memory_percent,
                "available_gb": recent_metrics[-1].memory_available_gb
            },
            "process": {
                "memory_mb": {
                    "avg": statistics.mean(process_memory_values),
                    "max": max(process_memory_values),
                    "current": recent_metrics[-1].process_memory_mb
                },
                "threads": recent_metrics[-1].process_threads
            }
        }

    def get_alerts(self, max_alerts: int = 10) -> List[ResourceAlert]:
        """Get recent alerts.

        Args:
            max_alerts: Maximum number of alerts to return

        Returns:
            List of recent alerts
        """
        alerts = []
        try:
            while len(alerts) < max_alerts:
                alert = self.alerts_queue.get_nowait()
                alerts.append(alert)
        except queue.Empty:
            pass

        return alerts

    def is_system_under_pressure(self) -> Dict[str, bool]:
        """Check if system is under resource pressure.

        Returns:
            Dictionary indicating pressure status for each resource type
        """
        if not self.metrics_history:
            return {}

        latest_metrics = self.metrics_history[-1]

        return {
            "cpu": latest_metrics.cpu_percent > 80,
            "memory": latest_metrics.memory_percent > 85,
            "disk": max(latest_metrics.disk_usage_percent.values()) > 85 if latest_metrics.disk_usage_percent else False,
            "overall": (latest_metrics.cpu_percent > 80 or
                       latest_metrics.memory_percent > 85 or
                       (latest_metrics.disk_usage_percent and max(latest_metrics.disk_usage_percent.values()) > 85))
        }


class AutoScaler:
    """Automatic scaling based on resource utilization."""

    def __init__(self,
                 resource_monitor: ResourceMonitor,
                 min_workers: int = 1,
                 max_workers: int = 16,
                 scale_up_threshold: float = 80.0,
                 scale_down_threshold: float = 30.0,
                 scale_decision_window: int = 3):
        """Initialize auto scaler.

        Args:
            resource_monitor: Resource monitor instance
            min_workers: Minimum number of workers
            max_workers: Maximum number of workers
            scale_up_threshold: CPU threshold for scaling up
            scale_down_threshold: CPU threshold for scaling down
            scale_decision_window: Number of readings to consider for scaling decisions
        """
        self.resource_monitor = resource_monitor
        self.min_workers = min_workers
        self.max_workers = max_workers
        self.scale_up_threshold = scale_up_threshold
        self.scale_down_threshold = scale_down_threshold
        self.scale_decision_window = scale_decision_window
        self.logger = get_logger(__name__)

        self.current_workers = min_workers
        self.scaling_callbacks: List[Callable[[int], None]] = []

    def add_scaling_callback(self, callback: Callable[[int], None]):
        """Add callback for scaling events.

        Args:
            callback: Function to call when scaling occurs
        """
        self.scaling_callbacks.append(callback)

    def should_scale_up(self) -> bool:
        """Check if system should scale up.

        Returns:
            True if should scale up
        """
        if self.current_workers >= self.max_workers:
            return False

        recent_metrics = self.resource_monitor.metrics_history[-self.scale_decision_window:]
        if len(recent_metrics) < self.scale_decision_window:
            return False

        # Check if CPU has been consistently high
        high_cpu_count = sum(1 for m in recent_metrics if m.cpu_percent > self.scale_up_threshold)
        return high_cpu_count >= self.scale_decision_window * 0.8

    def should_scale_down(self) -> bool:
        """Check if system should scale down.

        Returns:
            True if should scale down
        """
        if self.current_workers <= self.min_workers:
            return False

        recent_metrics = self.resource_monitor.metrics_history[-self.scale_decision_window:]
        if len(recent_metrics) < self.scale_decision_window:
            return False

        # Check if CPU has been consistently low
        low_cpu_count = sum(1 for m in recent_metrics if m.cpu_percent < self.scale_down_threshold)
        return low_cpu_count >= self.scale_decision_window

    def check_scaling(self) -> Optional[int]:
        """Check if scaling is needed and return new worker count.

        Returns:
            New worker count if scaling is needed, None otherwise
        """
        if self.should_scale_up():
            new_workers = min(self.current_workers * 2, self.max_workers)
            if new_workers > self.current_workers:
                self._scale_to(new_workers, "scale_up")
                return new_workers

        elif self.should_scale_down():
            new_workers = max(self.current_workers // 2, self.min_workers)
            if new_workers < self.current_workers:
                self._scale_to(new_workers, "scale_down")
                return new_workers

        return None

    def _scale_to(self, new_workers: int, action: str):
        """Scale to new worker count.

        Args:
            new_workers: New number of workers
            action: Scaling action (scale_up or scale_down)
        """
        old_workers = self.current_workers
        self.current_workers = new_workers

        log_banking_event(
            self.logger,
            "auto_scaling",
            f"Auto scaling: {action}",
            old_workers=old_workers,
            new_workers=new_workers,
            action=action
        )

        # Notify callbacks
        for callback in self.scaling_callbacks:
            try:
                callback(new_workers)
            except Exception as e:
                self.logger.error(f"Scaling callback failed: {str(e)}")

    def get_recommended_workers(self) -> int:
        """Get recommended number of workers based on current load.

        Returns:
            Recommended worker count
        """
        if not self.resource_monitor.metrics_history:
            return self.min_workers

        latest_metrics = self.resource_monitor.metrics_history[-1]
        cpu_percent = latest_metrics.cpu_percent

        # Simple linear scaling based on CPU usage
        if cpu_percent < 30:
            recommended = self.min_workers
        elif cpu_percent > 80:
            recommended = self.max_workers
        else:
            # Linear interpolation between min and max
            scale_factor = (cpu_percent - 30) / 50  # 0-1 range
            recommended = int(self.min_workers + scale_factor * (self.max_workers - self.min_workers))

        return max(self.min_workers, min(self.max_workers, recommended))


# Global resource monitor instance
_resource_monitor: Optional[ResourceMonitor] = None


def get_resource_monitor() -> ResourceMonitor:
    """Get global resource monitor instance.

    Returns:
        Resource monitor instance
    """
    global _resource_monitor
    if _resource_monitor is None:
        _resource_monitor = ResourceMonitor()
        _resource_monitor.start()
    return _resource_monitor


def configure_resource_monitoring(monitoring_interval: float = 5.0,
                                history_size: int = 100,
                                auto_start: bool = True):
    """Configure global resource monitoring.

    Args:
        monitoring_interval: Interval between checks in seconds
        history_size: Number of historical readings to keep
        auto_start: Whether to start monitoring automatically
    """
    global _resource_monitor
    if _resource_monitor and _resource_monitor.running:
        _resource_monitor.stop()

    _resource_monitor = ResourceMonitor(monitoring_interval, history_size)

    if auto_start:
        _resource_monitor.start()