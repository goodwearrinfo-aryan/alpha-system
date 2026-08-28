"""
Data Pipeline Module
Handles data ingestion, caching, cleaning, and alternative data sources
"""
from .loader import DataLoader, load_prices, load_returns
from .cache import DataCache
from .providers import YFinanceProvider, AlphaVantageProvider, PolygonProvider, BinanceProvider
from .alternative import AlternativeDataFetcher
from .cleaner import DataCleaner
from .feature_store import FeatureStore

__all__ = [
    'DataLoader',
    'load_prices',
    'load_returns',
    'DataCache',
    'YFinanceProvider',
    'AlphaVantageProvider',
    'PolygonProvider',
    'BinanceProvider',
    'AlternativeDataFetcher',
    'DataCleaner',
    'FeatureStore',
]