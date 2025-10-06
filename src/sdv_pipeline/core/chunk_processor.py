"""Memory-efficient chunked processing for large datasets."""

import pandas as pd
import numpy as np
from typing import Iterator, List, Dict, Any, Optional, Callable, Tuple
import psutil
import gc
from pathlib import Path
import tempfile
import os

from .logging_config import get_logger, BankingLogEvents, log_banking_event
from .error_recovery import with_recovery, BANKING_RECOVERY_STRATEGIES


class MemoryManager:
    """Memory usage monitoring and management."""

    def __init__(self, max_memory_usage_pct: float = 80.0):
        """Initialize memory manager.

        Args:
            max_memory_usage_pct: Maximum memory usage percentage before triggering cleanup
        """
        self.max_memory_usage_pct = max_memory_usage_pct
        self.logger = get_logger(__name__)

    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage statistics.

        Returns:
            Dictionary with memory usage metrics
        """
        memory = psutil.virtual_memory()
        process = psutil.Process()
        process_memory = process.memory_info()

        return {
            "total_gb": memory.total / (1024**3),
            "available_gb": memory.available / (1024**3),
            "used_pct": memory.percent,
            "process_rss_gb": process_memory.rss / (1024**3),
            "process_vms_gb": process_memory.vms / (1024**3)
        }

    def is_memory_pressure(self) -> bool:
        """Check if system is under memory pressure.

        Returns:
            True if memory usage is above threshold
        """
        memory_stats = self.get_memory_usage()
        return memory_stats["used_pct"] > self.max_memory_usage_pct

    def force_garbage_collection(self) -> Dict[str, int]:
        """Force garbage collection and return statistics.

        Returns:
            Dictionary with GC statistics
        """
        collected = gc.collect()

        return {
            "objects_collected": collected,
            "generation_0": gc.get_count()[0],
            "generation_1": gc.get_count()[1],
            "generation_2": gc.get_count()[2]
        }

    def optimize_memory(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimize DataFrame memory usage through type downcasting.

        Args:
            df: DataFrame to optimize

        Returns:
            Memory-optimized DataFrame
        """
        original_memory = df.memory_usage(deep=True).sum() / 1024**2  # MB

        optimized_df = df.copy()

        # Optimize numeric columns
        for col in optimized_df.select_dtypes(include=['int64']).columns:
            col_max = optimized_df[col].max()
            col_min = optimized_df[col].min()

            if col_min >= np.iinfo(np.int8).min and col_max <= np.iinfo(np.int8).max:
                optimized_df[col] = optimized_df[col].astype(np.int8)
            elif col_min >= np.iinfo(np.int16).min and col_max <= np.iinfo(np.int16).max:
                optimized_df[col] = optimized_df[col].astype(np.int16)
            elif col_min >= np.iinfo(np.int32).min and col_max <= np.iinfo(np.int32).max:
                optimized_df[col] = optimized_df[col].astype(np.int32)

        for col in optimized_df.select_dtypes(include=['float64']).columns:
            optimized_df[col] = pd.to_numeric(optimized_df[col], downcast='float')

        # Optimize object columns to categories if beneficial
        for col in optimized_df.select_dtypes(include=['object']).columns:
            unique_count = optimized_df[col].nunique()
            total_count = len(optimized_df[col])

            # Convert to category if less than 50% unique values
            if unique_count / total_count < 0.5:
                optimized_df[col] = optimized_df[col].astype('category')

        optimized_memory = optimized_df.memory_usage(deep=True).sum() / 1024**2  # MB
        reduction_pct = (original_memory - optimized_memory) / original_memory * 100

        log_banking_event(
            self.logger,
            "memory_optimization",
            "DataFrame memory optimization completed",
            original_memory_mb=round(original_memory, 2),
            optimized_memory_mb=round(optimized_memory, 2),
            reduction_pct=round(reduction_pct, 2)
        )

        return optimized_df


class ChunkProcessor:
    """Memory-efficient chunked processing for large datasets."""

    def __init__(self,
                 chunk_size: int = 10000,
                 max_memory_usage_pct: float = 80.0,
                 temp_dir: Optional[str] = None):
        """Initialize chunk processor.

        Args:
            chunk_size: Number of rows per chunk
            max_memory_usage_pct: Maximum memory usage before triggering cleanup
            temp_dir: Temporary directory for intermediate files
        """
        self.chunk_size = chunk_size
        self.memory_manager = MemoryManager(max_memory_usage_pct)
        self.temp_dir = Path(temp_dir) if temp_dir else Path(tempfile.gettempdir())
        self.temp_dir.mkdir(exist_ok=True)
        self.logger = get_logger(__name__)

        # Track temporary files for cleanup
        self.temp_files: List[Path] = []

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup temporary files."""
        self.cleanup()

    def cleanup(self):
        """Clean up temporary files."""
        for temp_file in self.temp_files:
            try:
                if temp_file.exists():
                    temp_file.unlink()
            except Exception as e:
                self.logger.warning(f"Failed to cleanup temp file {temp_file}: {str(e)}")
        self.temp_files.clear()

    def create_chunks(self, df: pd.DataFrame) -> Iterator[Tuple[int, pd.DataFrame]]:
        """Create memory-efficient chunks from DataFrame.

        Args:
            df: Input DataFrame

        Yields:
            Tuple of (chunk_index, chunk_dataframe)
        """
        total_rows = len(df)
        total_chunks = (total_rows + self.chunk_size - 1) // self.chunk_size

        log_banking_event(
            self.logger,
            "chunking_start",
            "Starting chunked processing",
            total_rows=total_rows,
            chunk_size=self.chunk_size,
            total_chunks=total_chunks
        )

        for i in range(total_chunks):
            start_idx = i * self.chunk_size
            end_idx = min((i + 1) * self.chunk_size, total_rows)

            # Check memory pressure before processing chunk
            if self.memory_manager.is_memory_pressure():
                gc_stats = self.memory_manager.force_garbage_collection()
                log_banking_event(
                    self.logger,
                    "memory_pressure_gc",
                    "Forced garbage collection due to memory pressure",
                    chunk_index=i,
                    **gc_stats
                )

            chunk = df.iloc[start_idx:end_idx].copy()

            # Optimize chunk memory usage
            chunk = self.memory_manager.optimize_memory(chunk)

            log_banking_event(
                self.logger,
                "chunk_processing",
                f"Processing chunk {i+1}/{total_chunks}",
                chunk_index=i,
                chunk_rows=len(chunk),
                start_idx=start_idx,
                end_idx=end_idx
            )

            yield i, chunk

    @with_recovery(
        operation_name="chunked_constraint_enforcement",
        strategy=BANKING_RECOVERY_STRATEGIES["constraint_enforcement"]
    )
    def process_chunks_with_constraints(self,
                                      df: pd.DataFrame,
                                      constraint_processor: Callable[[pd.DataFrame], pd.DataFrame],
                                      save_intermediate: bool = True) -> pd.DataFrame:
        """Process DataFrame in chunks with constraint enforcement.

        Args:
            df: Input DataFrame
            constraint_processor: Function to apply constraints to each chunk
            save_intermediate: Whether to save intermediate results to disk

        Returns:
            Processed DataFrame
        """
        correlation_id = self.logger.new_correlation_id()

        log_banking_event(
            self.logger,
            BankingLogEvents.CONSTRAINT_ENFORCEMENT_START,
            "Starting chunked constraint enforcement",
            total_rows=len(df),
            chunk_size=self.chunk_size,
            save_intermediate=save_intermediate,
            correlation_id=correlation_id
        )

        processed_chunks = []
        intermediate_files = []

        try:
            for chunk_idx, chunk in self.create_chunks(df):
                # Process chunk with constraints
                processed_chunk = constraint_processor(chunk)

                if save_intermediate:
                    # Save intermediate result to disk
                    temp_file = self.temp_dir / f"chunk_{chunk_idx}_{correlation_id}.parquet"
                    processed_chunk.to_parquet(temp_file, compression='snappy')
                    intermediate_files.append(temp_file)
                    self.temp_files.append(temp_file)

                    log_banking_event(
                        self.logger,
                        "chunk_saved",
                        "Chunk saved to intermediate file",
                        chunk_index=chunk_idx,
                        file_path=str(temp_file),
                        file_size_mb=round(temp_file.stat().st_size / 1024**2, 2)
                    )
                else:
                    processed_chunks.append(processed_chunk)

                # Memory management
                del chunk, processed_chunk
                if chunk_idx % 10 == 0:  # Every 10 chunks
                    self.memory_manager.force_garbage_collection()

            # Combine results
            if save_intermediate:
                # Read and combine from disk
                result_chunks = []
                for temp_file in intermediate_files:
                    chunk_df = pd.read_parquet(temp_file)
                    result_chunks.append(chunk_df)

                result = pd.concat(result_chunks, ignore_index=True)

                # Cleanup intermediate files
                for temp_file in intermediate_files:
                    temp_file.unlink()
                    self.temp_files.remove(temp_file)
            else:
                # Combine from memory
                result = pd.concat(processed_chunks, ignore_index=True)

            # Final memory optimization
            result = self.memory_manager.optimize_memory(result)

            log_banking_event(
                self.logger,
                BankingLogEvents.CONSTRAINT_ENFORCEMENT_COMPLETE,
                "Chunked constraint enforcement completed",
                result_rows=len(result),
                result_columns=len(result.columns),
                correlation_id=correlation_id
            )

            return result

        except Exception as e:
            log_banking_event(
                self.logger,
                "chunked_processing_error",
                "Chunked processing failed",
                error_message=str(e),
                correlation_id=correlation_id
            )
            # Cleanup on error
            for temp_file in intermediate_files:
                if temp_file.exists():
                    temp_file.unlink()
            raise

    def process_large_file(self,
                          file_path: str,
                          constraint_processor: Callable[[pd.DataFrame], pd.DataFrame],
                          output_path: Optional[str] = None) -> str:
        """Process large file with chunked constraint enforcement.

        Args:
            file_path: Path to input file
            constraint_processor: Function to apply constraints
            output_path: Path for output file (optional)

        Returns:
            Path to output file
        """
        input_path = Path(file_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {file_path}")

        if output_path is None:
            output_path = input_path.parent / f"processed_{input_path.name}"

        output_path = Path(output_path)

        log_banking_event(
            self.logger,
            "large_file_processing_start",
            "Starting large file processing",
            input_file=str(input_path),
            output_file=str(output_path),
            file_size_mb=round(input_path.stat().st_size / 1024**2, 2)
        )

        # Determine file format and read in chunks
        if input_path.suffix.lower() == '.csv':
            chunk_reader = pd.read_csv(file_path, chunksize=self.chunk_size)
        elif input_path.suffix.lower() == '.parquet':
            # For parquet, read entire file then chunk (parquet doesn't support chunksize)
            df = pd.read_parquet(file_path)
            result = self.process_chunks_with_constraints(df, constraint_processor, save_intermediate=True)
            result.to_parquet(output_path, compression='snappy')
            return str(output_path)
        else:
            raise ValueError(f"Unsupported file format: {input_path.suffix}")

        # Process CSV in chunks
        processed_chunks = []

        for chunk_idx, chunk in enumerate(chunk_reader):
            processed_chunk = constraint_processor(chunk)

            # Save each processed chunk
            temp_file = self.temp_dir / f"large_chunk_{chunk_idx}.parquet"
            processed_chunk.to_parquet(temp_file, compression='snappy')
            processed_chunks.append(temp_file)
            self.temp_files.append(temp_file)

            if chunk_idx % 10 == 0:
                self.memory_manager.force_garbage_collection()

        # Combine all chunks into final output
        final_chunks = []
        for temp_file in processed_chunks:
            chunk_df = pd.read_parquet(temp_file)
            final_chunks.append(chunk_df)

        result = pd.concat(final_chunks, ignore_index=True)

        # Save final result
        if output_path.suffix.lower() == '.csv':
            result.to_csv(output_path, index=False)
        else:
            result.to_parquet(output_path, compression='snappy')

        # Cleanup
        for temp_file in processed_chunks:
            temp_file.unlink()
            self.temp_files.remove(temp_file)

        log_banking_event(
            self.logger,
            "large_file_processing_complete",
            "Large file processing completed",
            output_file=str(output_path),
            output_size_mb=round(output_path.stat().st_size / 1024**2, 2)
        )

        return str(output_path)

    def estimate_optimal_chunk_size(self, df: pd.DataFrame, target_memory_mb: float = 100) -> int:
        """Estimate optimal chunk size based on DataFrame characteristics.

        Args:
            df: Sample DataFrame
            target_memory_mb: Target memory usage per chunk in MB

        Returns:
            Recommended chunk size
        """
        sample_size = min(1000, len(df))
        sample_df = df.head(sample_size)

        memory_per_row = sample_df.memory_usage(deep=True).sum() / sample_size
        target_memory_bytes = target_memory_mb * 1024 * 1024

        optimal_chunk_size = int(target_memory_bytes / memory_per_row)

        # Ensure reasonable bounds
        optimal_chunk_size = max(1000, min(100000, optimal_chunk_size))

        log_banking_event(
            self.logger,
            "chunk_size_estimation",
            "Estimated optimal chunk size",
            sample_rows=sample_size,
            memory_per_row_bytes=round(memory_per_row, 2),
            target_memory_mb=target_memory_mb,
            recommended_chunk_size=optimal_chunk_size
        )

        return optimal_chunk_size


class StreamingProcessor:
    """Streaming data processor for real-time workflows."""

    def __init__(self, buffer_size: int = 1000):
        """Initialize streaming processor.

        Args:
            buffer_size: Size of internal buffer
        """
        self.buffer_size = buffer_size
        self.logger = get_logger(__name__)
        self.buffer: List[Dict[str, Any]] = []

    def add_record(self, record: Dict[str, Any]) -> Optional[pd.DataFrame]:
        """Add record to stream and return processed batch if buffer is full.

        Args:
            record: Single data record

        Returns:
            Processed DataFrame if buffer is full, None otherwise
        """
        self.buffer.append(record)

        if len(self.buffer) >= self.buffer_size:
            return self.flush_buffer()

        return None

    def flush_buffer(self) -> Optional[pd.DataFrame]:
        """Flush current buffer and return as DataFrame.

        Returns:
            DataFrame with buffered records, None if buffer is empty
        """
        if not self.buffer:
            return None

        df = pd.DataFrame(self.buffer)
        self.buffer.clear()

        log_banking_event(
            self.logger,
            "stream_buffer_flushed",
            "Stream buffer flushed",
            records_processed=len(df)
        )

        return df

    def process_stream(self,
                      data_stream: Iterator[Dict[str, Any]],
                      constraint_processor: Callable[[pd.DataFrame], pd.DataFrame]) -> Iterator[pd.DataFrame]:
        """Process streaming data with constraint enforcement.

        Args:
            data_stream: Iterator of data records
            constraint_processor: Function to apply constraints

        Yields:
            Processed DataFrames
        """
        for record in data_stream:
            processed_batch = self.add_record(record)

            if processed_batch is not None:
                yield constraint_processor(processed_batch)

        # Process final buffer
        final_batch = self.flush_buffer()
        if final_batch is not None:
            yield constraint_processor(final_batch)