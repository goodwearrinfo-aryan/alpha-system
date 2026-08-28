"""
Feature Store
Manages computed features with versioning and efficient storage
"""
import os
import hashlib
import pickle
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import pandas as pd
import numpy as np


class FeatureStore:
    """
    Feature store for alpha factors and ML features
    - Versioned storage
    - Efficient parquet format
    - Metadata tracking
    - Fast retrieval
    """
    
    def __init__(
        self,
        path: str = "./data/features",
        format: str = "parquet",
        versioning: bool = True,
        ttl_days: int = 30
    ):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        
        self.format = format
        self.versioning = versioning
        self.ttl_days = ttl_days
        
        # Metadata store
        self.metadata_path = self.path / "metadata.json"
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict:
        if self.metadata_path.exists():
            with open(self.metadata_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_metadata(self):
        with open(self.metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def _generate_version(self, name: str, params: Dict) -> str:
        """Generate deterministic version hash"""
        key = f"{name}|{json.dumps(params, sort_keys=True)}"
        return hashlib.md5(key.encode()).hexdigest()[:12]
    
    def _get_feature_path(self, name: str, version: str) -> Path:
        """Get file path for feature"""
        if self.versioning:
            return self.path / f"{name}_v{version}.{self.format}"
        return self.path / f"{name}.{self.format}"
    
    def save(
        self,
        name: str,
        data: pd.DataFrame,
        params: Optional[Dict] = None,
        tags: Optional[List[str]] = None,
        overwrite: bool = False
    ) -> str:
        """
        Save feature to store
        
        Args:
            name: Feature name
            data: Feature DataFrame
            params: Parameters used to generate feature
            tags: Optional tags for organization
            overwrite: Whether to overwrite existing
            
        Returns:
            Version string
        """
        params = params or {}
        version = self._generate_version(name, params)
        feature_path = self._get_feature_path(name, version)
        
        # Check if exists
        if feature_path.exists() and not overwrite:
            existing_version = self._get_existing_version(name, params)
            if existing_version:
                return existing_version
        
        # Save data
        if self.format == 'parquet':
            data.to_parquet(feature_path, compression='snappy')
        elif self.format == 'csv':
            data.to_csv(feature_path)
        elif self.format == 'pkl':
            data.to_pickle(feature_path)
        else:
            raise ValueError(f"Unknown format: {self.format}")
        
        # Update metadata
        meta = {
            'name': name,
            'version': version,
            'params': params,
            'tags': tags or [],
            'shape': list(data.shape),
            'columns': data.columns.tolist() if hasattr(data.columns, 'tolist') else [str(c) for c in data.columns],
            'index_type': str(type(data.index).__name__),
            'date_range': [
                str(data.index.min()) if len(data) > 0 else None,
                str(data.index.max()) if len(data) > 0 else None
            ],
            'created_at': datetime.now().isoformat(),
            'size_mb': feature_path.stat().st_size / 1024**2
        }
        
        if name not in self.metadata:
            self.metadata[name] = {}
        self.metadata[name][version] = meta
        self._save_metadata()
        
        return version
    
    def load(
        self,
        name: str,
        version: Optional[str] = None,
        params: Optional[Dict] = None
    ) -> Optional[pd.DataFrame]:
        """
        Load feature from store
        
        Args:
            name: Feature name
            version: Specific version (None for latest)
            params: Parameters to match (alternative to version)
            
        Returns:
            Feature DataFrame or None
        """
        if name not in self.metadata:
            return None
        
        versions = self.metadata[name]
        
        if version is None and params is not None:
            # Find version matching params
            version = self._get_existing_version(name, params)
        
        if version is None:
            # Get latest version
            version = max(versions.keys(), key=lambda v: versions[v]['created_at'])
        
        if version not in versions:
            return None
        
        feature_path = self._get_feature_path(name, version)
        if not feature_path.exists():
            return None
        
        # Load data
        if self.format == 'parquet':
            data = pd.read_parquet(feature_path)
        elif self.format == 'csv':
            data = pd.read_csv(feature_path, index_col=0, parse_dates=True)
        elif self.format == 'pkl':
            data = pd.read_pickle(feature_path)
        else:
            raise ValueError(f"Unknown format: {self.format}")
        
        return data
    
    def _get_existing_version(self, name: str, params: Dict) -> Optional[str]:
        """Find version matching params"""
        if name not in self.metadata:
            return None
        
        target_hash = self._generate_version(name, params)
        for v, meta in self.metadata[name].items():
            if meta.get('params_hash') == target_hash:
                return v
        return None
    
    def list_features(self, tag: Optional[str] = None) -> pd.DataFrame:
        """List all features in store"""
        rows = []
        for name, versions in self.metadata.items():
            for version, meta in versions.items():
                if tag and tag not in meta.get('tags', []):
                    continue
                rows.append({
                    'name': name,
                    'version': version,
                    'tags': ', '.join(meta.get('tags', [])),
                    'shape': f"{meta['shape'][0]}x{meta['shape'][1]}",
                    'created': meta['created_at'][:19],
                    'size_mb': round(meta.get('size_mb', 0), 2)
                })
        
        if not rows:
            return pd.DataFrame(columns=['name', 'version', 'tags', 'shape', 'created', 'size_mb'])
        
        return pd.DataFrame(rows).sort_values(['name', 'created'], ascending=[True, False])
    
    def delete(self, name: str, version: Optional[str] = None):
        """Delete feature version(s)"""
        if name not in self.metadata:
            return
        
        if version is None:
            # Delete all versions
            for v in self.metadata[name]:
                self._delete_version(name, v)
            del self.metadata[name]
        else:
            self._delete_version(name, version)
            if not self.metadata[name]:
                del self.metadata[name]
        
        self._save_metadata()
    
    def _delete_version(self, name: str, version: str):
        """Delete specific version file"""
        feature_path = self._get_feature_path(name, version)
        feature_path.unlink(missing_ok=True)
        if name in self.metadata and version in self.metadata[name]:
            del self.metadata[name][version]
    
    def cleanup(self, max_age_days: Optional[int] = None):
        """Remove old feature versions"""
        max_age = max_age_days or self.ttl_days
        cutoff = datetime.now() - pd.Timedelta(days=max_age)
        
        for name in list(self.metadata.keys()):
            for version in list(self.metadata[name].keys()):
                created = datetime.fromisoformat(self.metadata[name][version]['created_at'])
                if created < cutoff:
                    self.delete(name, version)
    
    def get_metadata(self, name: str, version: Optional[str] = None) -> Optional[Dict]:
        """Get feature metadata"""
        if name not in self.metadata:
            return None
        
        if version is None:
            version = max(self.metadata[name].keys(), 
                         key=lambda v: self.metadata[name][v]['created_at'])
        
        return self.metadata[name].get(version)
    
    def get_lineage(self, name: str, version: str) -> Dict:
        """Get feature lineage (parameters, dependencies)"""
        meta = self.get_metadata(name, version)
        if not meta:
            return {}
        
        return {
            'name': name,
            'version': version,
            'params': meta.get('params', {}),
            'tags': meta.get('tags', []),
            'created_at': meta.get('created_at'),
            'dependencies': meta.get('dependencies', [])
        }
    
    def add_dependency(self, name: str, version: str, dep_name: str, dep_version: str):
        """Add dependency relationship"""
        if name in self.metadata and version in self.metadata[name]:
            meta = self.metadata[name][version]
            if 'dependencies' not in meta:
                meta['dependencies'] = []
            meta['dependencies'].append({
                'name': dep_name,
                'version': dep_version
            })
            self._save_metadata()
    
    def get_stats(self) -> Dict:
        """Get store statistics"""
        total_features = len(self.metadata)
        total_versions = sum(len(v) for v in self.metadata.values())
        total_size = sum(
            meta.get('size_mb', 0)
            for versions in self.metadata.values()
            for meta in versions.values()
        )
        
        return {
            'features': total_features,
            'versions': total_versions,
            'size_mb': round(total_size, 2),
            'path': str(self.path)
        }