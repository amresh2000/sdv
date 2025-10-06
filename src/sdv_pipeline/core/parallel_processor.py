"""Parallel constraint enforcement with multi-threading and process pools."""

import concurrent.futures
import multiprocessing as mp
from typing import List, Dict, Any, Callable, Optional, Tuple
import pandas as pd
import numpy as np
from functools import partial
import time
import threading
from queue import Queue, Empty
import pickle
import tempfile
from pathlib import Path

from .logging_config import get_logger, BankingLogEvents, log_banking_event
from .error_recovery import with_recovery, BANKING_RECOVERY_STRATEGIES
from .chunk_processor import ChunkProcessor, MemoryManager


class ThreadSafeCounter:
    """Thread-safe counter for tracking progress."""

    def __init__(self, initial_value: int = 0):
        """Initialize counter.

        Args:
            initial_value: Starting value for counter
        """
        self._value = initial_value
        self._lock = threading.Lock()

    def increment(self, amount: int = 1) -> int:
        """Increment counter and return new value.

        Args:
            amount: Amount to increment

        Returns:
            New counter value
        """
        with self._lock:
            self._value += amount
            return self._value

    def get_value(self) -> int:
        """Get current counter value.

        Returns:
            Current value
        """
        with self._lock:
            return self._value


class ConstraintTask:
    """Serializable task for constraint enforcement."""

    def __init__(self,
                 task_id: str,
                 chunk_data: pd.DataFrame,
                 constraint_specs: List[Dict[str, Any]],
                 task_type: str = "constraint_enforcement"):
        """Initialize constraint task.

        Args:
            task_id: Unique task identifier
            chunk_data: Data chunk to process
            constraint_specs: List of constraint specifications
            task_type: Type of task for logging
        """
        self.task_id = task_id
        self.chunk_data = chunk_data
        self.constraint_specs = constraint_specs
        self.task_type = task_type

    def __getstate__(self):
        """Custom serialization for multiprocessing."""
        # Convert DataFrame to bytes for serialization
        return {
            'task_id': self.task_id,
            'chunk_data_bytes': pickle.dumps(self.chunk_data),
            'constraint_specs': self.constraint_specs,
            'task_type': self.task_type
        }

    def __setstate__(self, state):
        """Custom deserialization for multiprocessing."""
        self.task_id = state['task_id']
        self.chunk_data = pickle.loads(state['chunk_data_bytes'])
        self.constraint_specs = state['constraint_specs']
        self.task_type = state['task_type']


def process_constraint_task(task: ConstraintTask,
                          constraint_processor: Callable[[pd.DataFrame, List[Dict[str, Any]]], pd.DataFrame]) -> Tuple[str, pd.DataFrame, Dict[str, Any]]:
    """Process a single constraint task.

    Args:
        task: Constraint task to process
        constraint_processor: Function to apply constraints

    Returns:
        Tuple of (task_id, processed_dataframe, stats)
    """
    try:
        start_time = time.time()

        # Apply constraints to chunk
        processed_df = constraint_processor(task.chunk_data, task.constraint_specs)

        processing_time = time.time() - start_time

        stats = {
            "task_id": task.task_id,
            "input_rows": len(task.chunk_data),
            "output_rows": len(processed_df),
            "processing_time_seconds": processing_time,
            "success": True
        }

        return task.task_id, processed_df, stats

    except Exception as e:
        stats = {
            "task_id": task.task_id,
            "error": str(e),
            "success": False
        }
        return task.task_id, pd.DataFrame(), stats


class ParallelConstraintProcessor:
    """Parallel constraint enforcement using threading and multiprocessing."""

    def __init__(self,
                 max_workers: Optional[int] = None,
                 use_multiprocessing: bool = True,
                 chunk_size: int = 10000):
        """Initialize parallel processor.

        Args:
            max_workers: Maximum number of worker threads/processes
            use_multiprocessing: Whether to use multiprocessing (True) or threading (False)
            chunk_size: Size of data chunks for processing
        """
        self.max_workers = max_workers or min(32, (mp.cpu_count() or 1) + 4)
        self.use_multiprocessing = use_multiprocessing
        self.chunk_size = chunk_size
        self.logger = get_logger(__name__)
        self.memory_manager = MemoryManager()

        # Progress tracking
        self.progress_counter = ThreadSafeCounter()
        self.task_results: Dict[str, Dict[str, Any]] = {}
        self.task_lock = threading.Lock()

    @with_recovery(
        operation_name="parallel_constraint_enforcement",
        strategy=BANKING_RECOVERY_STRATEGIES["constraint_enforcement"]
    )
    def process_parallel(self,
                        df: pd.DataFrame,
                        constraint_processor: Callable[[pd.DataFrame, List[Dict[str, Any]]], pd.DataFrame],
                        constraint_specs: List[Dict[str, Any]],
                        progress_callback: Optional[Callable[[int, int], None]] = None) -> pd.DataFrame:
        """Process DataFrame with parallel constraint enforcement.

        Args:
            df: Input DataFrame
            constraint_processor: Function to apply constraints
            constraint_specs: List of constraint specifications
            progress_callback: Optional callback for progress updates

        Returns:
            Processed DataFrame
        """
        correlation_id = self.logger.new_correlation_id()

        log_banking_event(
            self.logger,
            BankingLogEvents.CONSTRAINT_ENFORCEMENT_START,
            "Starting parallel constraint enforcement",
            total_rows=len(df),
            chunk_size=self.chunk_size,
            max_workers=self.max_workers,
            use_multiprocessing=self.use_multiprocessing,
            correlation_id=correlation_id
        )

        # Create chunks
        with ChunkProcessor(chunk_size=self.chunk_size) as chunk_processor:
            chunks = list(chunk_processor.create_chunks(df))

        total_chunks = len(chunks)
        self.progress_counter = ThreadSafeCounter()

        # Create tasks
        tasks = []
        for chunk_idx, chunk_df in chunks:
            task = ConstraintTask(
                task_id=f"chunk_{chunk_idx}_{correlation_id}",
                chunk_data=chunk_df,
                constraint_specs=constraint_specs
            )
            tasks.append(task)

        # Process tasks in parallel
        results = {}
        processing_stats = []

        executor_class = concurrent.futures.ProcessPoolExecutor if self.use_multiprocessing else concurrent.futures.ThreadPoolExecutor

        with executor_class(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_task = {
                executor.submit(process_constraint_task, task, constraint_processor): task.task_id
                for task in tasks
            }

            # Collect results
            for future in concurrent.futures.as_completed(future_to_task):
                task_id = future_to_task[future]

                try:
                    task_id_result, processed_df, stats = future.result()

                    if stats["success"]:
                        results[task_id_result] = processed_df
                        processing_stats.append(stats)

                        # Update progress
                        completed = self.progress_counter.increment()

                        if progress_callback:
                            progress_callback(completed, total_chunks)

                        log_banking_event(
                            self.logger,
                            "parallel_task_complete",
                            f"Task completed: {task_id}",
                            task_id=task_id,
                            completed_tasks=completed,
                            total_tasks=total_chunks,
                            processing_time=stats["processing_time_seconds"]
                        )
                    else:
                        self.logger.error(f"Task {task_id} failed: {stats.get('error', 'Unknown error')}")

                except Exception as e:
                    self.logger.error(f"Task {task_id} execution failed: {str(e)}")

        # Combine results in original order
        combined_chunks = []
        for chunk_idx, _ in chunks:
            task_id = f"chunk_{chunk_idx}_{correlation_id}"
            if task_id in results:
                combined_chunks.append(results[task_id])

        if not combined_chunks:
            raise RuntimeError("No chunks were successfully processed")

        # Combine all processed chunks
        result_df = pd.concat(combined_chunks, ignore_index=True)

        # Calculate summary statistics
        total_processing_time = sum(stat["processing_time_seconds"] for stat in processing_stats)
        avg_processing_time = total_processing_time / len(processing_stats) if processing_stats else 0

        log_banking_event(
            self.logger,
            BankingLogEvents.CONSTRAINT_ENFORCEMENT_COMPLETE,
            "Parallel constraint enforcement completed",
            total_chunks_processed=len(processing_stats),
            failed_chunks=total_chunks - len(processing_stats),
            total_processing_time=round(total_processing_time, 2),
            avg_processing_time=round(avg_processing_time, 2),
            result_rows=len(result_df),
            correlation_id=correlation_id
        )

        return result_df

    def process_with_dynamic_scaling(self,
                                   df: pd.DataFrame,
                                   constraint_processor: Callable[[pd.DataFrame, List[Dict[str, Any]]], pd.DataFrame],
                                   constraint_specs: List[Dict[str, Any]],
                                   target_memory_usage_pct: float = 70.0) -> pd.DataFrame:
        """Process with dynamic worker scaling based on system resources.

        Args:
            df: Input DataFrame
            constraint_processor: Function to apply constraints
            constraint_specs: List of constraint specifications
            target_memory_usage_pct: Target memory usage percentage

        Returns:
            Processed DataFrame
        """
        # Monitor system resources and adjust workers
        memory_stats = self.memory_manager.get_memory_usage()
        current_memory_pct = memory_stats["used_pct"]

        # Scale workers based on available memory
        if current_memory_pct > target_memory_usage_pct:
            # Reduce workers if memory pressure
            scaled_workers = max(1, self.max_workers // 2)
        elif current_memory_pct < target_memory_usage_pct * 0.5:
            # Increase workers if plenty of memory
            scaled_workers = min(self.max_workers * 2, mp.cpu_count() * 2)
        else:
            scaled_workers = self.max_workers

        original_workers = self.max_workers
        self.max_workers = scaled_workers

        log_banking_event(
            self.logger,
            "dynamic_scaling",
            "Adjusted worker count based on system resources",
            original_workers=original_workers,
            scaled_workers=scaled_workers,
            memory_usage_pct=current_memory_pct,
            target_usage_pct=target_memory_usage_pct
        )

        try:
            return self.process_parallel(df, constraint_processor, constraint_specs)
        finally:
            # Restore original worker count
            self.max_workers = original_workers


class AsyncConstraintProcessor:
    """Asynchronous constraint processor with queue-based processing."""

    def __init__(self, max_workers: int = 4, queue_size: int = 100):
        """Initialize async processor.

        Args:
            max_workers: Number of worker threads
            queue_size: Maximum queue size
        """
        self.max_workers = max_workers
        self.task_queue: Queue = Queue(maxsize=queue_size)
        self.result_queue: Queue = Queue()
        self.workers: List[threading.Thread] = []
        self.running = False
        self.logger = get_logger(__name__)

    def _worker(self):
        """Worker thread function."""
        while self.running:
            try:
                task = self.task_queue.get(timeout=1.0)
                if task is None:  # Poison pill
                    break

                # Process task
                task_id, chunk_data, constraint_processor, constraint_specs = task

                try:
                    start_time = time.time()
                    processed_df = constraint_processor(chunk_data, constraint_specs)
                    processing_time = time.time() - start_time

                    result = {
                        "task_id": task_id,
                        "result": processed_df,
                        "success": True,
                        "processing_time": processing_time
                    }
                except Exception as e:
                    result = {
                        "task_id": task_id,
                        "error": str(e),
                        "success": False
                    }

                self.result_queue.put(result)
                self.task_queue.task_done()

            except Empty:
                continue
            except Exception as e:
                self.logger.error(f"Worker error: {str(e)}")

    def start(self):
        """Start worker threads."""
        self.running = True
        self.workers = []

        for i in range(self.max_workers):
            worker = threading.Thread(target=self._worker, name=f"ConstraintWorker-{i}")
            worker.start()
            self.workers.append(worker)

        log_banking_event(
            self.logger,
            "async_processor_started",
            "Async constraint processor started",
            worker_count=len(self.workers)
        )

    def stop(self):
        """Stop worker threads."""
        self.running = False

        # Send poison pills
        for _ in self.workers:
            self.task_queue.put(None)

        # Wait for workers to finish
        for worker in self.workers:
            worker.join()

        log_banking_event(
            self.logger,
            "async_processor_stopped",
            "Async constraint processor stopped"
        )

    def submit_task(self,
                   task_id: str,
                   chunk_data: pd.DataFrame,
                   constraint_processor: Callable,
                   constraint_specs: List[Dict[str, Any]]) -> bool:
        """Submit task for processing.

        Args:
            task_id: Unique task identifier
            chunk_data: Data chunk to process
            constraint_processor: Function to apply constraints
            constraint_specs: List of constraint specifications

        Returns:
            True if task was submitted, False if queue is full
        """
        try:
            task = (task_id, chunk_data, constraint_processor, constraint_specs)
            self.task_queue.put(task, block=False)
            return True
        except:
            return False

    def get_result(self, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Get processing result.

        Args:
            timeout: Timeout in seconds

        Returns:
            Result dictionary or None if timeout
        """
        try:
            return self.result_queue.get(timeout=timeout)
        except Empty:
            return None

    def process_async(self,
                     df: pd.DataFrame,
                     constraint_processor: Callable,
                     constraint_specs: List[Dict[str, Any]],
                     chunk_size: int = 10000) -> pd.DataFrame:
        """Process DataFrame asynchronously.

        Args:
            df: Input DataFrame
            constraint_processor: Function to apply constraints
            constraint_specs: List of constraint specifications
            chunk_size: Size of chunks for processing

        Returns:
            Processed DataFrame
        """
        self.start()

        try:
            # Create and submit chunks
            with ChunkProcessor(chunk_size=chunk_size) as chunk_processor:
                chunks = list(chunk_processor.create_chunks(df))

            total_chunks = len(chunks)
            submitted_tasks = 0

            # Submit all tasks
            for chunk_idx, chunk_df in chunks:
                task_id = f"async_chunk_{chunk_idx}"
                if self.submit_task(task_id, chunk_df, constraint_processor, constraint_specs):
                    submitted_tasks += 1
                else:
                    self.logger.warning(f"Failed to submit task {task_id} - queue full")

            # Collect results
            results = {}
            completed_tasks = 0

            while completed_tasks < submitted_tasks:
                result = self.get_result(timeout=30.0)
                if result is None:
                    self.logger.warning("Timeout waiting for result")
                    continue

                if result["success"]:
                    results[result["task_id"]] = result["result"]
                else:
                    self.logger.error(f"Task {result['task_id']} failed: {result.get('error', 'Unknown error')}")

                completed_tasks += 1

            # Combine results in order
            combined_chunks = []
            for chunk_idx, _ in chunks:
                task_id = f"async_chunk_{chunk_idx}"
                if task_id in results:
                    combined_chunks.append(results[task_id])

            return pd.concat(combined_chunks, ignore_index=True)

        finally:
            self.stop()


# Utility functions for parallel processing setup
def get_optimal_worker_count(cpu_intensive: bool = True) -> int:
    """Get optimal worker count based on system resources.

    Args:
        cpu_intensive: Whether the workload is CPU intensive

    Returns:
        Optimal number of workers
    """
    cpu_count = mp.cpu_count() or 1

    if cpu_intensive:
        # CPU-bound: use CPU count
        return cpu_count
    else:
        # I/O-bound: use more workers
        return min(32, cpu_count * 2)


def setup_parallel_processing(df: pd.DataFrame,
                             target_chunk_size: Optional[int] = None) -> Tuple[int, int]:
    """Setup optimal parameters for parallel processing.

    Args:
        df: DataFrame to be processed
        target_chunk_size: Target chunk size (optional)

    Returns:
        Tuple of (optimal_workers, optimal_chunk_size)
    """
    # Calculate optimal chunk size if not provided
    if target_chunk_size is None:
        memory_per_row = df.memory_usage(deep=True).sum() / len(df)
        target_memory_mb = 50  # 50MB per chunk
        target_chunk_size = int((target_memory_mb * 1024 * 1024) / memory_per_row)
        target_chunk_size = max(1000, min(50000, target_chunk_size))

    # Calculate optimal workers
    total_chunks = (len(df) + target_chunk_size - 1) // target_chunk_size
    optimal_workers = min(get_optimal_worker_count(), total_chunks, 16)

    return optimal_workers, target_chunk_size