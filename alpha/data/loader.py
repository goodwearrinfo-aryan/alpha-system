"""
Data Loader
Unified interface for loading price data from multiple providers with caching
"""
import os
import hashlib
import pickle
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
import pandas as pd
import numpy as np
from functools import lru_cache

from alpha.config import get_config
from .cache import DataCache
from .providers import (
    YFinanceProvider, AlphaVantageProvider, 
    PolygonProvider, BinanceProvider
)
from .cleaner import DataCleaner
from .alternative import AlternativeDataFetcher


class DataLoader:
    """
    Main data loading interface with multi-provider support,
    intelligent caching, and automatic failover
    """
    
    def __init__(self, config=None):
        self.config = config or get_config()
        self.cache = DataCache(self.config.data.cache_dir)
        self.cleaner = DataCleaner()
        self.alt_fetcher = AlternativeDataFetcher(self.config)
        
        # Initialize providers in priority order
        self.providers = {
            'yfinance': YFinanceProvider(),
            'alphavantage': AlphaVantageProvider(),
            'polygon': PolygonProvider(),
            'binance': BinanceProvider(),
        }
        
        self.provider_order = self.config.data.providers.get('primary', 'yfinance')
        if isinstance(self.provider_order, str):
            self.provider_order = [self.provider_order] + \
                [p for p in self.config.data.providers.get('fallback', []) 
                 if p != self.provider_order]
    
    def load_prices(
        self,
        tickers: Union[str, List[str]],
        start: Optional[str] = None,
        end: Optional[str] = None,
        frequency: Optional[str] = None,
        adjust: Optional[bool] = None,
        use_cache: bool = True,
        provider: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load price data for given tickers
        
        Args:
            tickers: Single ticker or list of tickers
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            frequency: Data frequency (1d, 1h, 15m, 5m, 1m)
            adjust: Whether to use adjusted prices
            use_cache: Whether to use cached data
            provider: Specific provider to use (None for auto)
            
        Returns:
            DataFrame with prices (dates as index, tickers as columns)
        """
        if isinstance(tickers, str):
            tickers = [tickers]
        
        start = start or self.config.data.start_date
        end = end or self.config.data.end_date
        frequency = frequency or self.config.data.frequency
        adjust = adjust if adjust is not None else self.config.data.adjust
        
        # Generate cache key
        cache_key = self._cache_key(tickers, start, end, frequency, adjust)
        
        # Try cache first
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return self._filter_cached(cached, tickers, start, end)
        
        # Load from providers
        data = self._load_from_providers(
            tickers, start, end, frequency, adjust, provider
        )
        
        if data is None or data.empty:
            raise ValueError(f"No data loaded for tickers: {tickers}")
        
        # Clean data
        data = self.cleaner.clean_prices(data, tickers)
        
        # Cache result
        if use_cache:
            self.cache.set(cache_key, data)
        
        return data
    
    def load_returns(
        self,
        tickers: Union[str, List[str]],
        start: Optional[str] = None,
        end: Optional[str] = None,
        frequency: Optional[str] = None,
        adjust: Optional[bool] = None,
        method: str = 'simple',  # simple, log
        use_cache: bool = True
    ) -> pd.DataFrame:
        """Load returns directly"""
        prices = self.load_prices(tickers, start, end, frequency, adjust, use_cache)
        
        if method == 'log':
            returns = np.log(prices / prices.shift(1))
        else:
            returns = prices.pct_change()
        
        return returns.dropna(how='all')
    
    def load_alternative(
        self,
        data_type: str,
        tickers: Optional[List[str]] = None,
        **kwargs
    ) -> Any:
        """Load alternative data (funding rates, OI, sentiment, etc.)"""
        return self.alt_fetcher.fetch(data_type, tickers, **kwargs)
    
    def _load_from_providers(
        self,
        tickers: List[str],
        start: str,
        end: str,
        frequency: str,
        adjust: bool,
        provider: Optional[str] = None
    ) -> Optional[pd.DataFrame]:
        """Try loading from providers in order"""
        providers_to_try = [provider] if provider else self.provider_order
        
        for p_name in providers_to_try:
            if p_name not in self.providers:
                continue
            
            try:
                provider_obj = self.providers[p_name]
                data = provider_obj.fetch(
                    tickers, start, end, frequency, adjust
                )
                if data is not None and not data.empty:
                    print(f"Loaded {len(data.columns)} tickers from {p_name}")
                    return data
            except Exception as e:
                print(f"Provider {p_name} failed: {e}")
                continue
        
        return None
    
    def _cache_key(
        self,
        tickers: List[str],
        start: str,
        end: str,
        frequency: str,
        adjust: bool
    ) -> str:
        """Generate deterministic cache key"""
        key_str = f"{','.join(sorted(tickers))}|{start}|{end}|{frequency}|{adjust}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def _filter_cached(
        self,
        cached: pd.DataFrame,
        tickers: List[str],
        start: str,
        end: str
    ) -> pd.DataFrame:
        """Filter cached data to requested range and tickers"""
        result = cached.copy()
        
        # Filter tickers
        available = [t for t in tickers if t in result.columns]
        missing = [t for t in tickers if t not in result.columns]
        if missing:
            print(f"Cache missing tickers: {missing}")
        result = result[available]
        
        # Filter date range
        if start:
            result = result[result.index >= pd.Timestamp(start)]
        if end:
            result = result[result.index <= pd.Timestamp(end)]
        
        return result
    
    def get_universe(self, universe_name: str = 'all') -> List[str]:
        """Get predefined universe of tickers"""
        if universe_name == 'all':
            return self.config.universe.all
        elif universe_name == 'equities':
            return self.config.universe.equities
        elif universe_name == 'crypto':
            return self.config.universe.crypto
        elif universe_name == 'futures':
            return self.config.universe.futures
        else:
            raise ValueError(f"Unknown universe: {universe_name}")
    
    def refresh_cache(self, tickers: Optional[List[str]] = None):
        """Clear and rebuild cache"""
        if tickers is None:
            self.cache.clear()
        else:
            for ticker in tickers:
                # Would need to track cache keys per ticker
                pass


def load_prices(*args, **kwargs) -> pd.DataFrame:
    """Convenience function"""
    return DataLoader().load_prices(*args, **kwargs)


def load_returns(*args, **kwargs) -> pd.DataFrame:
    """Convenience function"""
    return DataLoader().load_returns(*args, **kwargs)