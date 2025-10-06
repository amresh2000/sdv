"""Caching layer for compiled constraints and metadata."""

import json
import pickle
import hashlib
import time
from typing import Dict, Any, Optional, Union, List, Tuple
from pathlib import Path
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import pandas as pd

from .logging_config import get_logger, BankingLogEvents, log_banking_event


@dataclass
class CacheEntry:
    """Cache entry with metadata."""
    key: str
    value: Any
    created_at: float
    accessed_at: float
    access_count: int
    size_bytes: int
    ttl_seconds: Optional[float] = None

    def is_expired(self) -> bool:
        """Check if cache entry is expired.

        Returns:
            True if expired, False otherwise
        """
        if self.ttl_seconds is None:
            return False
        return time.time() - self.created_at > self.ttl_seconds

    def touch(self):
        """Update access time and count."""
        self.accessed_at = time.time()
        self.access_count += 1


class LRUCache:
    """Thread-safe LRU cache implementation."""

    def __init__(self, max_size: int = 1000, max_memory_mb: float = 100.0):
        """Initialize LRU cache.

        Args:
            max_size: Maximum number of entries
            max_memory_mb: Maximum memory usage in MB
        """
        self.max_size = max_size
        self.max_memory_bytes = max_memory_mb * 1024 * 1024
        self.cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self.lock = threading.RLock()
        self.logger = get_logger(__name__)

        # Statistics
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _calculate_size(self, value: Any) -> int:
        """Calculate approximate size of value in bytes.

        Args:
            value: Value to calculate size for

        Returns:
            Size in bytes
        """
        try:
            if isinstance(value, (str, bytes)):
                return len(value)
            elif isinstance(value, pd.DataFrame):
                return value.memory_usage(deep=True).sum()
            else:
                return len(pickle.dumps(value))
        except Exception:
            return 1024  # Default estimate

    def _evict_lru(self):
        """Evict least recently used entries."""
        while (len(self.cache) >= self.max_size or
               self._get_total_memory() > self.max_memory_bytes):
            if not self.cache:
                break

            key, entry = self.cache.popitem(last=False)
            self.evictions += 1

            self.logger.debug(f"Evicted cache entry: {key}")

    def _get_total_memory(self) -> int:
        """Get total memory usage of cache.

        Returns:
            Total memory in bytes
        """
        return sum(entry.size_bytes for entry in self.cache.values())

    def get(self, key: str) -> Optional[Any]:
        """Get value from cache.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found/expired
        """
        with self.lock:
            entry = self.cache.get(key)

            if entry is None:
                self.misses += 1
                return None

            if entry.is_expired():
                del self.cache[key]
                self.misses += 1
                return None

            # Move to end (most recently used)
            self.cache.move_to_end(key)
            entry.touch()
            self.hits += 1

            return entry.value

    def put(self, key: str, value: Any, ttl_seconds: Optional[float] = None):
        """Put value in cache.

        Args:
            key: Cache key
            value: Value to cache
            ttl_seconds: Time to live in seconds
        """
        with self.lock:
            size_bytes = self._calculate_size(value)

            # Remove existing entry if present
            if key in self.cache:
                del self.cache[key]

            # Create new entry
            entry = CacheEntry(
                key=key,
                value=value,
                created_at=time.time(),
                accessed_at=time.time(),
                access_count=1,
                size_bytes=size_bytes,
                ttl_seconds=ttl_seconds
            )

            self.cache[key] = entry

            # Evict if necessary
            self._evict_lru()

    def delete(self, key: str) -> bool:
        """Delete entry from cache.

        Args:
            key: Cache key

        Returns:
            True if entry was deleted, False if not found
        """
        with self.lock:
            if key in self.cache:
                del self.cache[key]
                return True
            return False

    def clear(self):
        """Clear all cache entries."""
        with self.lock:
            self.cache.clear()
            self.hits = 0
            self.misses = 0
            self.evictions = 0

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        with self.lock:
            total_requests = self.hits + self.misses
            hit_rate = self.hits / total_requests if total_requests > 0 else 0

            return {
                "size": len(self.cache),
                "max_size": self.max_size,
                "memory_usage_mb": self._get_total_memory() / (1024 * 1024),
                "max_memory_mb": self.max_memory_bytes / (1024 * 1024),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": hit_rate,
                "evictions": self.evictions
            }


class PersistentCache:
    """Persistent cache using file system."""

    def __init__(self, cache_dir: Optional[str] = None, max_age_hours: float = 24.0):
        """Initialize persistent cache.

        Args:
            cache_dir: Directory for cache files
            max_age_hours: Maximum age of cache entries in hours
        """
        self.cache_dir = Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / "sdv_cache"
        self.cache_dir.mkdir(exist_ok=True)
        self.max_age_seconds = max_age_hours * 3600
        self.logger = get_logger(__name__)

    def _get_cache_path(self, key: str) -> Path:
        """Get cache file path for key.

        Args:
            key: Cache key

        Returns:
            Path to cache file
        """
        # Use hash to create safe filename
        key_hash = hashlib.sha256(key.encode()).hexdigest()
        return self.cache_dir / f"{key_hash}.cache"

    def _get_metadata_path(self, key: str) -> Path:
        """Get metadata file path for key.

        Args:
            key: Cache key

        Returns:
            Path to metadata file
        """
        key_hash = hashlib.sha256(key.encode()).hexdigest()
        return self.cache_dir / f"{key_hash}.meta"

    def get(self, key: str) -> Optional[Any]:
        """Get value from persistent cache.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found/expired
        """
        cache_path = self._get_cache_path(key)
        meta_path = self._get_metadata_path(key)

        if not cache_path.exists() or not meta_path.exists():
            return None

        try:
            # Check metadata
            with open(meta_path, 'r') as f:
                metadata = json.load(f)

            created_at = metadata['created_at']
            if time.time() - created_at > self.max_age_seconds:
                # Expired, cleanup
                cache_path.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)
                return None

            # Load value
            with open(cache_path, 'rb') as f:
                value = pickle.load(f)

            # Update access time
            metadata['accessed_at'] = time.time()
            metadata['access_count'] += 1

            with open(meta_path, 'w') as f:
                json.dump(metadata, f)

            return value

        except Exception as e:
            self.logger.warning(f"Failed to load cache entry {key}: {str(e)}")
            # Cleanup corrupted files
            cache_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            return None

    def put(self, key: str, value: Any):
        """Put value in persistent cache.

        Args:
            key: Cache key
            value: Value to cache
        """
        cache_path = self._get_cache_path(key)
        meta_path = self._get_metadata_path(key)

        try:
            # Save value
            with open(cache_path, 'wb') as f:
                pickle.dump(value, f)

            # Save metadata
            metadata = {
                "key": key,
                "created_at": time.time(),
                "accessed_at": time.time(),
                "access_count": 1,
                "size_bytes": cache_path.stat().st_size
            }

            with open(meta_path, 'w') as f:
                json.dump(metadata, f)

        except Exception as e:
            self.logger.error(f"Failed to save cache entry {key}: {str(e)}")
            # Cleanup partial files
            cache_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)

    def delete(self, key: str) -> bool:
        """Delete entry from persistent cache.

        Args:
            key: Cache key

        Returns:
            True if entry was deleted, False if not found
        """
        cache_path = self._get_cache_path(key)
        meta_path = self._get_metadata_path(key)

        deleted = False
        if cache_path.exists():
            cache_path.unlink()
            deleted = True

        if meta_path.exists():
            meta_path.unlink()
            deleted = True

        return deleted

    def cleanup_expired(self) -> int:
        """Clean up expired cache entries.

        Returns:
            Number of entries cleaned up
        """
        cleaned_count = 0

        for meta_file in self.cache_dir.glob("*.meta"):
            try:
                with open(meta_file, 'r') as f:
                    metadata = json.load(f)

                if time.time() - metadata['created_at'] > self.max_age_seconds:
                    # Remove both cache and metadata files
                    cache_file = meta_file.with_suffix('.cache')
                    meta_file.unlink(missing_ok=True)
                    cache_file.unlink(missing_ok=True)
                    cleaned_count += 1

            except Exception as e:
                self.logger.warning(f"Failed to process {meta_file}: {str(e)}")
                # Remove corrupted files
                meta_file.unlink(missing_ok=True)
                meta_file.with_suffix('.cache').unlink(missing_ok=True)
                cleaned_count += 1

        return cleaned_count


class CacheManager:
    """Unified cache manager for constraints and metadata."""

    def __init__(self,
                 memory_cache_size: int = 1000,
                 memory_cache_mb: float = 100.0,
                 persistent_cache_dir: Optional[str] = None,
                 persistent_max_age_hours: float = 24.0):
        """Initialize cache manager.

        Args:
            memory_cache_size: Maximum number of in-memory entries
            memory_cache_mb: Maximum memory usage for in-memory cache
            persistent_cache_dir: Directory for persistent cache
            persistent_max_age_hours: Maximum age for persistent entries
        """
        self.memory_cache = LRUCache(memory_cache_size, memory_cache_mb)
        self.persistent_cache = PersistentCache(persistent_cache_dir, persistent_max_age_hours)
        self.logger = get_logger(__name__)

        # Cache key generators
        self.constraint_cache_enabled = True
        self.metadata_cache_enabled = True

    def _generate_key(self, prefix: str, *args, **kwargs) -> str:
        """Generate cache key from arguments.

        Args:
            prefix: Key prefix
            *args: Positional arguments
            **kwargs: Keyword arguments

        Returns:
            Generated cache key
        """
        # Create deterministic key from arguments
        key_data = {
            "args": args,
            "kwargs": sorted(kwargs.items()) if kwargs else {}
        }
        key_str = json.dumps(key_data, sort_keys=True, default=str)
        key_hash = hashlib.sha256(key_str.encode()).hexdigest()[:16]

        return f"{prefix}:{key_hash}"

    def get_constraint(self, constraint_spec: Dict[str, Any]) -> Optional[Any]:
        """Get compiled constraint from cache.

        Args:
            constraint_spec: Constraint specification

        Returns:
            Cached constraint or None
        """
        if not self.constraint_cache_enabled:
            return None

        key = self._generate_key("constraint", **constraint_spec)

        # Try memory cache first
        value = self.memory_cache.get(key)
        if value is not None:
            log_banking_event(
                self.logger,
                "cache_hit_memory",
                "Constraint found in memory cache",
                cache_key=key,
                constraint_name=constraint_spec.get("name", "unknown")
            )
            return value

        # Try persistent cache
        value = self.persistent_cache.get(key)
        if value is not None:
            # Promote to memory cache
            self.memory_cache.put(key, value)

            log_banking_event(
                self.logger,
                "cache_hit_persistent",
                "Constraint found in persistent cache",
                cache_key=key,
                constraint_name=constraint_spec.get("name", "unknown")
            )
            return value

        return None

    def put_constraint(self, constraint_spec: Dict[str, Any], constraint_obj: Any):
        """Put compiled constraint in cache.

        Args:
            constraint_spec: Constraint specification
            constraint_obj: Compiled constraint object
        """
        if not self.constraint_cache_enabled:
            return

        key = self._generate_key("constraint", **constraint_spec)

        # Store in both caches
        self.memory_cache.put(key, constraint_obj)
        self.persistent_cache.put(key, constraint_obj)

        log_banking_event(
            self.logger,
            "cache_put",
            "Constraint stored in cache",
            cache_key=key,
            constraint_name=constraint_spec.get("name", "unknown")
        )

    def get_metadata(self, data_fingerprint: str) -> Optional[Dict[str, Any]]:
        """Get metadata from cache.

        Args:
            data_fingerprint: Fingerprint of data

        Returns:
            Cached metadata or None
        """
        if not self.metadata_cache_enabled:
            return None

        key = self._generate_key("metadata", data_fingerprint)

        # Try memory cache first
        value = self.memory_cache.get(key)
        if value is not None:
            return value

        # Try persistent cache
        value = self.persistent_cache.get(key)
        if value is not None:
            # Promote to memory cache
            self.memory_cache.put(key, value)
            return value

        return None

    def put_metadata(self, data_fingerprint: str, metadata: Dict[str, Any]):
        """Put metadata in cache.

        Args:
            data_fingerprint: Fingerprint of data
            metadata: Metadata to cache
        """
        if not self.metadata_cache_enabled:
            return

        key = self._generate_key("metadata", data_fingerprint)

        # Store in both caches
        self.memory_cache.put(key, metadata)
        self.persistent_cache.put(key, metadata)

    def calculate_data_fingerprint(self, df: pd.DataFrame) -> str:
        """Calculate fingerprint for DataFrame.

        Args:
            df: DataFrame to fingerprint

        Returns:
            Fingerprint string
        """
        # Use shape, columns, and sample of data to create fingerprint
        fingerprint_data = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.to_dict(),
            "sample_hash": hashlib.sha256(
                df.head(100).to_string().encode()
            ).hexdigest()[:16]
        }

        fingerprint_str = json.dumps(fingerprint_data, sort_keys=True)
        return hashlib.sha256(fingerprint_str.encode()).hexdigest()[:32]

    def invalidate_constraints(self, pattern: Optional[str] = None):
        """Invalidate constraint cache entries.

        Args:
            pattern: Pattern to match keys (optional)
        """
        # For simplicity, clear all constraint entries
        # In production, implement pattern matching
        self.memory_cache.clear()

        log_banking_event(
            self.logger,
            "cache_invalidated",
            "Constraint cache invalidated",
            pattern=pattern or "all"
        )

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get comprehensive cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        memory_stats = self.memory_cache.get_stats()

        # Count persistent cache files
        cache_files = list(self.persistent_cache.cache_dir.glob("*.cache"))
        persistent_size_mb = sum(f.stat().st_size for f in cache_files) / (1024 * 1024)

        return {
            "memory_cache": memory_stats,
            "persistent_cache": {
                "files": len(cache_files),
                "size_mb": round(persistent_size_mb, 2),
                "directory": str(self.persistent_cache.cache_dir)
            },
            "settings": {
                "constraint_cache_enabled": self.constraint_cache_enabled,
                "metadata_cache_enabled": self.metadata_cache_enabled
            }
        }

    def cleanup(self):
        """Cleanup expired cache entries."""
        # Cleanup persistent cache
        cleaned = self.persistent_cache.cleanup_expired()

        log_banking_event(
            self.logger,
            "cache_cleanup",
            "Cache cleanup completed",
            expired_entries_removed=cleaned
        )

        return cleaned


# Global cache manager instance
_cache_manager: Optional[CacheManager] = None


def get_cache_manager() -> CacheManager:
    """Get global cache manager instance.

    Returns:
        Cache manager instance
    """
    global _cache_manager
    if _cache_manager is None:
        _cache_manager = CacheManager()
    return _cache_manager


def configure_cache(memory_cache_size: int = 1000,
                   memory_cache_mb: float = 100.0,
                   persistent_cache_dir: Optional[str] = None,
                   persistent_max_age_hours: float = 24.0):
    """Configure global cache manager.

    Args:
        memory_cache_size: Maximum number of in-memory entries
        memory_cache_mb: Maximum memory usage for in-memory cache
        persistent_cache_dir: Directory for persistent cache
        persistent_max_age_hours: Maximum age for persistent entries
    """
    global _cache_manager
    _cache_manager = CacheManager(
        memory_cache_size=memory_cache_size,
        memory_cache_mb=memory_cache_mb,
        persistent_cache_dir=persistent_cache_dir,
        persistent_max_age_hours=persistent_max_age_hours
    )