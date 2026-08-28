"""
Data Cache
Persistent caching with compression, expiration, and invalidation
"""
import os
import pickle
import gzip
import hashlib
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional, Dict
import pandas as pd
import numpy as np


class DataCache:
    """
    Multi-tier data cache with:
    - In-memory LRU (fastest)
    - Disk cache with compression (persistent)
    - Automatic expiration
    - Cache statistics
    """
    
    def __init__(
        self,
        cache_dir: str = "./data/cache",
        max_memory_items: int = 100,
        max_disk_size_gb: float = 5.0,
        default_ttl_hours: int = 24,
        compression_level: int = 6
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_memory_items = max_memory_items
        self.max_disk_size = max_disk_size_gb * 1024**3
        self.default_ttl = timedelta(hours=default_ttl_hours)
        self.compression_level = compression_level
        
        # In-memory cache (LRU)
        self._memory_cache: Dict[str, tuple] = {}  # key -> (data, timestamp)
        self._access_order: list = []  # For LRU
        
        # Metadata
        self._metadata_file = self.cache_dir / "cache_metadata.pkl"
        self._metadata = self._load_metadata()
        
        # Stats
        self.stats = {
            'hits': 0,
            'misses': 0,
            'memory_hits': 0,
            'disk_hits': 0,
            'evictions': 0,
            'errors': 0
        }
    
    def _load_metadata(self) -> Dict:
        """Load cache metadata from disk"""
        if self._metadata_file.exists():
            try:
                with open(self._metadata_file, 'rb') as f:
                    return pickle.load(f)
            except Exception:
                pass
        return {}
    
    def _save_metadata(self):
        """Save cache metadata to disk"""
        try:
            with open(self._metadata_file, 'wb') as f:
                pickle.dump(self._metadata, f)
        except Exception:
            pass
    
    def _get_disk_path(self, key: str) -> Path:
        """Get disk cache file path"""
        return self.cache_dir / f"{key}.pkl.gz"
    
    def _is_expired(self, timestamp: float) -> bool:
        """Check if cache entry is expired"""
        age = datetime.now() - datetime.fromtimestamp(timestamp)
        return age > self.default_ttl
    
    def _evict_lru(self):
        """Evict least recently used item from memory"""
        if self._access_order:
            lru_key = self._access_order.pop(0)
            if lru_key in self._memory_cache:
                del self._memory_cache[lru_key]
                self.stats['evictions'] += 1
    
    def _check_disk_size(self):
        """Check and enforce disk size limit"""
        total_size = sum(
            f.stat().st_size for f in self.cache_dir.glob("*.pkl.gz")
        )
        if total_size > self.max_disk_size:
            # Remove oldest files
            files = sorted(
                self.cache_dir.glob("*.pkl.gz"),
                key=lambda f: f.stat().st_mtime
            )
            for f in files[:len(files)//4]:  # Remove oldest 25%
                f.unlink()
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache (memory -> disk)"""
        # Try memory first
        if key in self._memory_cache:
            data, timestamp = self._memory_cache[key]
            if not self._is_expired(timestamp):
                # Update LRU
                self._access_order.remove(key)
                self._access_order.append(key)
                self.stats['hits'] += 1
                self.stats['memory_hits'] += 1
                return data
            else:
                # Expired, remove
                del self._memory_cache[key]
                if key in self._access_order:
                    self._access_order.remove(key)
        
        # Try disk
        disk_path = self._get_disk_path(key)
        if disk_path.exists():
            try:
                with gzip.open(disk_path, 'rb') as f:
                    data = pickle.load(f)
                
                # Check expiration from metadata
                meta = self._metadata.get(key, {})
                if 'timestamp' in meta and self._is_expired(meta['timestamp']):
                    disk_path.unlink()
                    if key in self._metadata:
                        del self._metadata[key]
                    self.stats['misses'] += 1
                    return None
                
                # Promote to memory
                self.set(key, data, memory_only=True)
                self.stats['hits'] += 1
                self.stats['disk_hits'] += 1
                return data
            except Exception as e:
                self.stats['errors'] += 1
                # Corrupted cache file
                disk_path.unlink(missing_ok=True)
        
        self.stats['misses'] += 1
        return None
    
    def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[timedelta] = None,
        memory_only: bool = False
    ):
        """Set value in cache"""
        timestamp = datetime.now().timestamp()
        
        # Memory cache
        if key in self._memory_cache:
            self._access_order.remove(key)
        elif len(self._memory_cache) >= self.max_memory_items:
            self._evict_lru()
        
        self._memory_cache[key] = (value, timestamp)
        self._access_order.append(key)
        
        # Disk cache
        if not memory_only:
            try:
                disk_path = self._get_disk_path(key)
                with gzip.open(disk_path, 'wb', compresslevel=self.compression_level) as f:
                    pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
                
                self._metadata[key] = {
                    'timestamp': timestamp,
                    'ttl_hours': (ttl or self.default_ttl).total_seconds() / 3600,
                    'size': disk_path.stat().st_size
                }
                self._save_metadata()
                self._check_disk_size()
            except Exception as e:
                self.stats['errors'] += 1
    
    def delete(self, key: str):
        """Delete key from cache"""
        # Memory
        if key in self._memory_cache:
            del self._memory_cache[key]
            if key in self._access_order:
                self._access_order.remove(key)
        
        # Disk
        disk_path = self._get_disk_path(key)
        disk_path.unlink(missing_ok=True)
        
        if key in self._metadata:
            del self._metadata[key]
            self._save_metadata()
    
    def clear(self, older_than: Optional[timedelta] = None):
        """Clear cache, optionally only entries older than given time"""
        if older_than is None:
            # Clear all
            self._memory_cache.clear()
            self._access_order.clear()
            for f in self.cache_dir.glob("*.pkl.gz"):
                f.unlink(missing_ok=True)
            self._metadata.clear()
            self._save_metadata()
        else:
            # Clear old entries
            cutoff = datetime.now() - older_than
            cutoff_ts = cutoff.timestamp()
            
            # Memory
            expired_keys = [
                k for k, (_, ts) in self._memory_cache.items()
                if ts < cutoff_ts
            ]
            for k in expired_keys:
                del self._memory_cache[k]
                if k in self._access_order:
                    self._access_order.remove(k)
            
            # Disk
            for key, meta in list(self._metadata.items()):
                if meta.get('timestamp', 0) < cutoff_ts:
                    self.delete(key)
    
    def get_stats(self) -> Dict:
        """Get cache statistics"""
        total_requests = self.stats['hits'] + self.stats['misses']
        hit_rate = self.stats['hits'] / total_requests if total_requests > 0 else 0
        
        disk_size = sum(
            f.stat().st_size for f in self.cache_dir.glob("*.pkl.gz")
        )
        
        return {
            **self.stats,
            'hit_rate': hit_rate,
            'memory_items': len(self._memory_cache),
            'disk_items': len(self._metadata),
            'disk_size_mb': disk_size / 1024**2,
            'max_disk_size_mb': self.max_disk_size / 1024**2,
        }
    
    def get_info(self, key: str) -> Optional[Dict]:
        """Get info about a cached key"""
        if key in self._memory_cache:
            _, ts = self._memory_cache[key]
            return {
                'key': key,
                'location': 'memory',
                'timestamp': datetime.fromtimestamp(ts).isoformat(),
                'age': str(datetime.now() - datetime.fromtimestamp(ts)),
                'expired': self._is_expired(ts)
            }
        
        if key in self._metadata:
            meta = self._metadata[key]
            ts = meta['timestamp']
            return {
                'key': key,
                'location': 'disk',
                'timestamp': datetime.fromtimestamp(ts).isoformat(),
                'age': str(datetime.now() - datetime.fromtimestamp(ts)),
                'size_mb': meta.get('size', 0) / 1024**2,
                'expired': self._is_expired(ts)
            }
        
        return None
    
    def list_keys(self, pattern: str = "*") -> list:
        """List all cached keys matching pattern"""
        import fnmatch
        keys = set(self._memory_cache.keys()) | set(self._metadata.keys())
        return [k for k in keys if fnmatch.fnmatch(k, pattern)]