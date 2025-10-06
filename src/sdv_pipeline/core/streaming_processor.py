"""Real-time streaming data processor for continuous constraint enforcement."""

import asyncio
import json
import time
import threading
from typing import Dict, List, Any, Optional, Callable, AsyncIterator, Iterator
from dataclasses import dataclass, asdict
from queue import Queue, Empty, Full
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from pathlib import Path
import pickle

from .logging_config import get_logger, BankingLogEvents, log_banking_event
from .error_recovery import with_recovery, BANKING_RECOVERY_STRATEGIES
from .chunk_processor import ChunkProcessor, MemoryManager
from .cache_manager import CacheManager
from .resource_monitor import ResourceMonitor


@dataclass
class StreamRecord:
    """Individual streaming data record with metadata."""

    record_id: str
    timestamp: float
    data: Dict[str, Any]
    source: str
    batch_id: Optional[str] = None
    partition_key: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for processing."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'StreamRecord':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class StreamBatch:
    """Batch of streaming records for processing."""

    batch_id: str
    records: List[StreamRecord]
    created_at: float
    source: str
    partition_key: Optional[str] = None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert batch to DataFrame for constraint processing."""
        if not self.records:
            return pd.DataFrame()

        # Extract data from each record
        data_rows = []
        metadata_cols = []

        for record in self.records:
            row_data = record.data.copy()
            # Add metadata columns
            row_data['__record_id'] = record.record_id
            row_data['__timestamp'] = record.timestamp
            row_data['__source'] = record.source
            row_data['__batch_id'] = record.batch_id

            data_rows.append(row_data)

        return pd.DataFrame(data_rows)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, batch_id: str, source: str) -> 'StreamBatch':
        """Create batch from DataFrame."""
        records = []

        for _, row in df.iterrows():
            # Extract metadata
            record_id = row.get('__record_id', f"{batch_id}_{len(records)}")
            timestamp = row.get('__timestamp', time.time())
            source_val = row.get('__source', source)
            batch_id_val = row.get('__batch_id', batch_id)

            # Remove metadata columns from data
            data = row.drop(['__record_id', '__timestamp', '__source', '__batch_id'], errors='ignore').to_dict()

            records.append(StreamRecord(
                record_id=record_id,
                timestamp=timestamp,
                data=data,
                source=source_val,
                batch_id=batch_id_val
            ))

        return cls(
            batch_id=batch_id,
            records=records,
            created_at=time.time(),
            source=source
        )


class StreamBuffer:
    """Thread-safe buffer for streaming records."""

    def __init__(self, max_size: int = 10000, batch_size: int = 1000):
        """Initialize stream buffer.

        Args:
            max_size: Maximum buffer size before blocking
            batch_size: Size of batches to create
        """
        self.max_size = max_size
        self.batch_size = batch_size
        self.buffer: Queue = Queue(maxsize=max_size)
        self.logger = get_logger(__name__)

        # Metrics
        self.records_received = 0
        self.batches_created = 0
        self.buffer_overflows = 0

        # Thread safety
        self._lock = threading.Lock()

    def add_record(self, record: StreamRecord, timeout: float = 1.0) -> bool:
        """Add record to buffer.

        Args:
            record: Stream record to add
            timeout: Timeout in seconds

        Returns:
            True if added successfully, False if buffer full
        """
        try:
            self.buffer.put(record, timeout=timeout)
            with self._lock:
                self.records_received += 1
            return True
        except Full:
            with self._lock:
                self.buffer_overflows += 1
            log_banking_event(
                self.logger,
                "stream_buffer_overflow",
                "Stream buffer overflow - dropping record",
                record_id=record.record_id,
                buffer_size=self.buffer.qsize()
            )
            return False

    def get_batch(self, timeout: float = 1.0) -> Optional[StreamBatch]:
        """Get batch of records from buffer.

        Args:
            timeout: Timeout in seconds

        Returns:
            Batch of records or None if timeout
        """
        records = []
        batch_id = f"batch_{int(time.time() * 1000)}"

        try:
            # Get first record (blocking)
            first_record = self.buffer.get(timeout=timeout)
            records.append(first_record)

            # Get additional records (non-blocking)
            while len(records) < self.batch_size:
                try:
                    record = self.buffer.get_nowait()
                    records.append(record)
                except Empty:
                    break

            if records:
                batch = StreamBatch(
                    batch_id=batch_id,
                    records=records,
                    created_at=time.time(),
                    source=records[0].source
                )

                with self._lock:
                    self.batches_created += 1

                return batch

        except Empty:
            pass

        return None

    def get_metrics(self) -> Dict[str, Any]:
        """Get buffer metrics."""
        with self._lock:
            return {
                "records_received": self.records_received,
                "batches_created": self.batches_created,
                "buffer_overflows": self.buffer_overflows,
                "current_buffer_size": self.buffer.qsize(),
                "max_buffer_size": self.max_size,
                "batch_size": self.batch_size
            }


class StreamPartitioner:
    """Partitions streaming data for parallel processing."""

    def __init__(self, num_partitions: int = 4):
        """Initialize partitioner.

        Args:
            num_partitions: Number of partitions to create
        """
        self.num_partitions = num_partitions
        self.partitions: List[StreamBuffer] = []

        for i in range(num_partitions):
            self.partitions.append(StreamBuffer())

    def partition_record(self, record: StreamRecord) -> int:
        """Determine partition for record.

        Args:
            record: Stream record to partition

        Returns:
            Partition index
        """
        if record.partition_key:
            # Use provided partition key
            partition = hash(record.partition_key) % self.num_partitions
        else:
            # Use record ID for distribution
            partition = hash(record.record_id) % self.num_partitions

        return partition

    def add_record(self, record: StreamRecord) -> bool:
        """Add record to appropriate partition.

        Args:
            record: Stream record to add

        Returns:
            True if added successfully
        """
        partition_idx = self.partition_record(record)
        return self.partitions[partition_idx].add_record(record)

    def get_batch_from_partition(self, partition_idx: int) -> Optional[StreamBatch]:
        """Get batch from specific partition.

        Args:
            partition_idx: Partition index

        Returns:
            Batch from partition or None
        """
        if 0 <= partition_idx < len(self.partitions):
            return self.partitions[partition_idx].get_batch()
        return None

    def get_metrics(self) -> Dict[str, Any]:
        """Get partitioner metrics."""
        partition_metrics = []
        total_records = 0
        total_batches = 0

        for i, partition in enumerate(self.partitions):
            metrics = partition.get_metrics()
            partition_metrics.append({
                "partition_id": i,
                **metrics
            })
            total_records += metrics["records_received"]
            total_batches += metrics["batches_created"]

        return {
            "num_partitions": self.num_partitions,
            "total_records_received": total_records,
            "total_batches_created": total_batches,
            "partition_metrics": partition_metrics
        }


class RealTimeConstraintProcessor:
    """Real-time constraint processor for streaming data."""

    def __init__(self,
                 constraint_processor: Callable[[pd.DataFrame, List[Dict[str, Any]]], pd.DataFrame],
                 constraint_specs: List[Dict[str, Any]],
                 num_workers: int = 4,
                 batch_size: int = 1000,
                 enable_caching: bool = True):
        """Initialize real-time processor.

        Args:
            constraint_processor: Function to apply constraints
            constraint_specs: List of constraint specifications
            num_workers: Number of worker threads
            batch_size: Size of processing batches
            enable_caching: Whether to enable constraint caching
        """
        self.constraint_processor = constraint_processor
        self.constraint_specs = constraint_specs
        self.num_workers = num_workers
        self.batch_size = batch_size

        # Components
        self.logger = get_logger(__name__)
        self.partitioner = StreamPartitioner(num_partitions=num_workers)
        self.memory_manager = MemoryManager()
        self.resource_monitor = ResourceMonitor()

        # Caching
        self.cache_manager = CacheManager() if enable_caching else None

        # Processing state
        self.running = False
        self.workers: List[threading.Thread] = []
        self.executor = ThreadPoolExecutor(max_workers=num_workers)

        # Output handling
        self.output_callbacks: List[Callable[[StreamBatch], None]] = []
        self.processed_batches = 0
        self.processing_errors = 0

        # Performance tracking
        self.start_time: Optional[float] = None
        self.records_processed = 0
        self.avg_processing_time = 0.0

    def add_output_callback(self, callback: Callable[[StreamBatch], None]):
        """Add callback for processed batches.

        Args:
            callback: Function to call with processed batches
        """
        self.output_callbacks.append(callback)

    def _worker_loop(self, partition_idx: int):
        """Worker loop for processing partition.

        Args:
            partition_idx: Partition index to process
        """
        worker_name = f"StreamWorker-{partition_idx}"

        log_banking_event(
            self.logger,
            "stream_worker_started",
            "Stream worker started",
            worker_name=worker_name,
            partition_id=partition_idx
        )

        while self.running:
            try:
                # Get batch from partition
                batch = self.partitioner.get_batch_from_partition(partition_idx)
                if batch is None:
                    continue

                # Process batch
                processed_batch = self._process_batch(batch)

                if processed_batch:
                    # Call output callbacks
                    for callback in self.output_callbacks:
                        try:
                            callback(processed_batch)
                        except Exception as e:
                            self.logger.error(f"Output callback error: {str(e)}")

                    self.processed_batches += 1

            except Exception as e:
                self.processing_errors += 1
                log_banking_event(
                    self.logger,
                    "stream_processing_error",
                    "Stream processing error",
                    worker_name=worker_name,
                    error_message=str(e)
                )

        log_banking_event(
            self.logger,
            "stream_worker_stopped",
            "Stream worker stopped",
            worker_name=worker_name
        )

    @with_recovery(
        operation_name="stream_batch_processing",
        strategy=BANKING_RECOVERY_STRATEGIES["constraint_enforcement"]
    )
    def _process_batch(self, batch: StreamBatch) -> Optional[StreamBatch]:
        """Process a single batch.

        Args:
            batch: Batch to process

        Returns:
            Processed batch or None if failed
        """
        start_time = time.time()

        try:
            # Convert to DataFrame
            df = batch.to_dataframe()

            if df.empty:
                return None

            # Check cache if enabled
            cache_key = None
            if self.cache_manager:
                cache_key = f"batch_{batch.batch_id}"
                cached_result = self.cache_manager.get_constraint({"batch_id": batch.batch_id})
                if cached_result is not None:
                    return cached_result

            # Apply constraints
            processed_df = self.constraint_processor(df, self.constraint_specs)

            # Convert back to batch
            processed_batch = StreamBatch.from_dataframe(
                processed_df,
                batch.batch_id,
                batch.source
            )

            # Cache result if enabled
            if self.cache_manager and cache_key:
                self.cache_manager.store_constraint({"batch_id": batch.batch_id}, processed_batch)

            # Update metrics
            processing_time = time.time() - start_time
            self.records_processed += len(batch.records)

            # Update average processing time
            if self.avg_processing_time == 0:
                self.avg_processing_time = processing_time
            else:
                self.avg_processing_time = (self.avg_processing_time + processing_time) / 2

            log_banking_event(
                self.logger,
                "stream_batch_processed",
                "Stream batch processed successfully",
                batch_id=batch.batch_id,
                records_count=len(batch.records),
                processing_time_seconds=round(processing_time, 3)
            )

            return processed_batch

        except Exception as e:
            log_banking_event(
                self.logger,
                "stream_batch_error",
                "Stream batch processing failed",
                batch_id=batch.batch_id,
                error_message=str(e)
            )
            return None

    def start(self):
        """Start the real-time processor."""
        if self.running:
            return

        self.running = True
        self.start_time = time.time()
        self.workers = []

        # Start resource monitoring
        self.resource_monitor.start()

        # Start worker threads for each partition
        for i in range(self.num_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                args=(i,),
                name=f"StreamWorker-{i}"
            )
            worker.start()
            self.workers.append(worker)

        log_banking_event(
            self.logger,
            BankingLogEvents.STREAMING_START,
            "Real-time constraint processor started",
            num_workers=self.num_workers,
            batch_size=self.batch_size
        )

    def stop(self, timeout: float = 30.0):
        """Stop the real-time processor.

        Args:
            timeout: Timeout for worker shutdown
        """
        if not self.running:
            return

        self.running = False

        # Wait for workers to finish
        for worker in self.workers:
            worker.join(timeout=timeout)

        # Stop resource monitoring
        self.resource_monitor.stop()

        # Shutdown executor
        self.executor.shutdown(wait=True)

        log_banking_event(
            self.logger,
            BankingLogEvents.STREAMING_STOP,
            "Real-time constraint processor stopped",
            total_batches_processed=self.processed_batches,
            total_records_processed=self.records_processed,
            processing_errors=self.processing_errors
        )

    def add_record(self, record: StreamRecord) -> bool:
        """Add record to processing stream.

        Args:
            record: Stream record to add

        Returns:
            True if added successfully
        """
        if not self.running:
            return False

        return self.partitioner.add_record(record)

    def add_records(self, records: List[StreamRecord]) -> int:
        """Add multiple records to processing stream.

        Args:
            records: List of stream records

        Returns:
            Number of records successfully added
        """
        if not self.running:
            return 0

        success_count = 0
        for record in records:
            if self.add_record(record):
                success_count += 1

        return success_count

    def get_metrics(self) -> Dict[str, Any]:
        """Get processor metrics."""
        uptime = time.time() - self.start_time if self.start_time else 0

        return {
            "running": self.running,
            "uptime_seconds": round(uptime, 2),
            "processed_batches": self.processed_batches,
            "records_processed": self.records_processed,
            "processing_errors": self.processing_errors,
            "avg_processing_time_seconds": round(self.avg_processing_time, 3),
            "throughput_records_per_second": round(self.records_processed / uptime, 2) if uptime > 0 else 0,
            "partitioner_metrics": self.partitioner.get_metrics(),
            "resource_metrics": self.resource_monitor.get_current_metrics().to_dict() if self.resource_monitor.is_running() else None
        }


class StreamDataSource:
    """Base class for streaming data sources."""

    def __init__(self, source_name: str):
        """Initialize data source.

        Args:
            source_name: Name of the data source
        """
        self.source_name = source_name
        self.logger = get_logger(__name__)

    def generate_records(self) -> Iterator[StreamRecord]:
        """Generate stream records.

        Yields:
            Stream records
        """
        raise NotImplementedError("Subclasses must implement generate_records")

    async def generate_records_async(self) -> AsyncIterator[StreamRecord]:
        """Generate stream records asynchronously.

        Yields:
            Stream records
        """
        raise NotImplementedError("Subclasses must implement generate_records_async")


class FileStreamSource(StreamDataSource):
    """File-based streaming data source."""

    def __init__(self, file_path: str, chunk_size: int = 1000):
        """Initialize file stream source.

        Args:
            file_path: Path to data file
            chunk_size: Number of records per chunk
        """
        super().__init__(f"file:{Path(file_path).name}")
        self.file_path = Path(file_path)
        self.chunk_size = chunk_size

    def generate_records(self) -> Iterator[StreamRecord]:
        """Generate records from file."""
        if not self.file_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.file_path}")

        # Read file in chunks
        if self.file_path.suffix.lower() == '.csv':
            chunk_reader = pd.read_csv(self.file_path, chunksize=self.chunk_size)
        elif self.file_path.suffix.lower() == '.parquet':
            # For parquet, read entire file then chunk
            df = pd.read_parquet(self.file_path)
            chunk_reader = [df[i:i+self.chunk_size] for i in range(0, len(df), self.chunk_size)]
        else:
            raise ValueError(f"Unsupported file format: {self.file_path.suffix}")

        record_counter = 0

        for chunk in chunk_reader:
            for _, row in chunk.iterrows():
                record = StreamRecord(
                    record_id=f"{self.source_name}_{record_counter}",
                    timestamp=time.time(),
                    data=row.to_dict(),
                    source=self.source_name
                )

                yield record
                record_counter += 1

                # Small delay to simulate streaming
                time.sleep(0.001)


class SyntheticStreamSource(StreamDataSource):
    """Synthetic data streaming source for testing."""

    def __init__(self,
                 records_per_second: int = 100,
                 duration_seconds: Optional[int] = None):
        """Initialize synthetic stream source.

        Args:
            records_per_second: Rate of record generation
            duration_seconds: Duration to generate (None for infinite)
        """
        super().__init__("synthetic")
        self.records_per_second = records_per_second
        self.duration_seconds = duration_seconds
        self.record_counter = 0

    def generate_records(self) -> Iterator[StreamRecord]:
        """Generate synthetic records."""
        start_time = time.time()
        interval = 1.0 / self.records_per_second

        while True:
            # Check duration limit
            if self.duration_seconds and (time.time() - start_time) > self.duration_seconds:
                break

            record = StreamRecord(
                record_id=f"synthetic_{self.record_counter}",
                timestamp=time.time(),
                data={
                    "account_id": f"ACC{self.record_counter % 1000:06d}",
                    "amount": np.random.uniform(10.0, 10000.0),
                    "transaction_type": np.random.choice(["deposit", "withdrawal", "transfer"]),
                    "currency": np.random.choice(["USD", "EUR", "GBP"]),
                    "merchant": f"merchant_{np.random.randint(1, 100)}",
                    "category": np.random.choice(["retail", "food", "transport", "utilities"])
                },
                source=self.source_name,
                partition_key=f"partition_{self.record_counter % 4}"
            )

            yield record
            self.record_counter += 1

            # Rate limiting
            time.sleep(interval)


# Utility functions for streaming setup
def create_file_stream_processor(file_path: str,
                                constraint_processor: Callable,
                                constraint_specs: List[Dict[str, Any]],
                                output_callback: Callable[[StreamBatch], None],
                                **kwargs) -> RealTimeConstraintProcessor:
    """Create processor for file-based streaming.

    Args:
        file_path: Path to input file
        constraint_processor: Function to apply constraints
        constraint_specs: List of constraint specifications
        output_callback: Function to handle processed batches
        **kwargs: Additional processor options

    Returns:
        Configured real-time processor
    """
    processor = RealTimeConstraintProcessor(
        constraint_processor=constraint_processor,
        constraint_specs=constraint_specs,
        **kwargs
    )

    processor.add_output_callback(output_callback)
    return processor


def setup_streaming_pipeline(data_source: StreamDataSource,
                            constraint_processor: Callable,
                            constraint_specs: List[Dict[str, Any]],
                            output_callbacks: List[Callable[[StreamBatch], None]],
                            **processor_kwargs) -> RealTimeConstraintProcessor:
    """Setup complete streaming pipeline.

    Args:
        data_source: Source of streaming data
        constraint_processor: Function to apply constraints
        constraint_specs: List of constraint specifications
        output_callbacks: List of functions to handle processed batches
        **processor_kwargs: Additional processor options

    Returns:
        Configured streaming pipeline
    """
    processor = RealTimeConstraintProcessor(
        constraint_processor=constraint_processor,
        constraint_specs=constraint_specs,
        **processor_kwargs
    )

    # Add output callbacks
    for callback in output_callbacks:
        processor.add_output_callback(callback)

    return processor