"""
Data Pipeline Module
Handles data ingestion, caching, cleaning, and alternative data sources
"""
from .loader import DataLoader, load_prices, load_returns
from .cache import DataCache
from .cleaner import DataCleaner
from .feature_store import FeatureStore

__all__ = [
    'DataLoader',
    'load_prices',
    'load_returns',
    'DataCache',
    'DataCleaner',
    'FeatureStore',
]
