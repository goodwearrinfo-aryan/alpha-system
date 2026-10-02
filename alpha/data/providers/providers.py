"""
Data Providers
Multiple data source implementations with unified interface
"""
import os
import time
import requests
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from functools import lru_cache


class BaseProvider(ABC):
    """Abstract base class for data providers"""
    
    def __init__(self, rate_limit: float = 1.0):
        self.rate_limit = rate_limit  # requests per second
        self._last_request = 0.0
    
    def _rate_limit_wait(self):
        """Enforce rate limiting"""
        elapsed = time.time() - self._last_request
        min_interval = 1.0 / self.rate_limit
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        self._last_request = time.time()
    
    @abstractmethod
    def fetch(
        self,
        tickers: List[str],
        start: str,
        end: str,
        frequency: str,
        adjust: bool
    ) -> Optional[pd.DataFrame]:
        """Fetch price data"""
        pass
    
    def _normalize_ticker(self, ticker: str) -> str:
        """Normalize ticker format"""
        return ticker
    
    def _normalize_frequency(self, freq: str) -> str:
        """Convert frequency to provider format"""
        freq_map = {
            '1d': '1d',
            '1h': '1h',
            '15m': '15m',
            '5m': '5m',
            '1m': '1m',
        }
        return freq_map.get(freq, '1d')


class YFinanceProvider(BaseProvider):
    """Yahoo Finance provider (free, no API key needed)"""
    
    def __init__(self):
        super().__init__(rate_limit=2.0)
        try:
            import yfinance as yf
            self.yf = yf
        except ImportError:
            raise ImportError("yfinance not installed: pip install yfinance")
    
    def fetch(
        self,
        tickers: List[str],
        start: str,
        end: str,
        frequency: str,
        adjust: bool
    ) -> Optional[pd.DataFrame]:
        """Fetch from Yahoo Finance"""
        self._rate_limit_wait()
        
        try:
            # yfinance handles list of tickers
            data = self.yf.download(
                tickers,
                start=start,
                end=end,
                interval=self._normalize_frequency(frequency),
                auto_adjust=adjust,
                progress=False,
                threads=True,
                group_by='ticker'
            )
            
            if data.empty:
                return None
            
            # Handle single vs multi ticker
            if len(tickers) == 1:
                # Single ticker: columns are OHLCV
                if 'Close' in data.columns:
                    result = data[['Close']].copy()
                    result.columns = [tickers[0]]
                else:
                    # Multi-level columns
                    result = data.xs('Close', level=0, axis=1)
            else:
                # Multiple tickers: try to get Close prices
                if isinstance(data.columns, pd.MultiIndex):
                    if 'Close' in data.columns.get_level_values(0):
                        result = data.xs('Close', level=0, axis=1)
                    else:
                        # Try Adj Close
                        result = data.xs('Adj Close', level=0, axis=1)
                else:
                    # Already flattened
                    result = data
            
            # Ensure proper index
            result.index = pd.to_datetime(result.index)
            result = result.sort_index()
            
            # Forward fill missing values
            result = result.ffill()
            
            return result
            
        except Exception as e:
            print(f"YFinance error: {e}")
            return None


class AlphaVantageProvider(BaseProvider):
    """Alpha Vantage provider (requires API key)"""
    
    def __init__(self, api_key: Optional[str] = None):
        super().__init__(rate_limit=5.0)  # 5 requests/minute free
        self.api_key = api_key or os.getenv('ALPHAVANTAGE_API_KEY')
        self.base_url = "https://www.alphavantage.co/query"
        
        if not self.api_key:
            raise ValueError("Alpha Vantage API key required")
    
    def fetch(
        self,
        tickers: List[str],
        start: str,
        end: str,
        frequency: str,
        adjust: bool
    ) -> Optional[pd.DataFrame]:
        """Fetch from Alpha Vantage"""
        # Alpha Vantage is per-ticker, so we fetch sequentially
        all_data = {}
        
        for ticker in tickers:
            self._rate_limit_wait()
            
            try:
                function = 'TIME_SERIES_DAILY_ADJUSTED' if adjust else 'TIME_SERIES_DAILY'
                params = {
                    'function': function,
                    'symbol': ticker,
                    'apikey': self.api_key,
                    'outputsize': 'full',
                    'datatype': 'json'
                }
                
                response = requests.get(self.base_url, params=params, timeout=30)
                data = response.json()
                
                # Parse response
                time_series_key = [
                    k for k in data.keys() 
                    if 'Time Series' in k
                ][0]
                
                ts_data = data[time_series_key]
                df = pd.DataFrame.from_dict(ts_data, orient='index')
                df.index = pd.to_datetime(df.index)
                df = df.sort_index()
                
                # Rename columns
                df.columns = [c.split('. ')[1] for c in df.columns]
                
                # Select close price
                close_col = 'adjusted close' if adjust else 'close'
                if close_col in df.columns:
                    all_data[ticker] = df[close_col].astype(float)
                
            except Exception as e:
                print(f"AlphaVantage error for {ticker}: {e}")
                continue
        
        if not all_data:
            return None
        
        result = pd.DataFrame(all_data)
        result = result.loc[start:end]
        return result.ffill()


class PolygonProvider(BaseProvider):
    """Polygon.io provider (requires API key)"""
    
    def __init__(self, api_key: Optional[str] = None):
        super().__init__(rate_limit=100.0)  # High rate limit
        self.api_key = api_key or os.getenv('POLYGON_API_KEY')
        self.base_url = "https://api.polygon.io"
        
        if not self.api_key:
            raise ValueError("Polygon API key required")
    
    def fetch(
        self,
        tickers: List[str],
        start: str,
        end: str,
        frequency: str,
        adjust: bool
    ) -> Optional[pd.DataFrame]:
        """Fetch from Polygon.io"""
        all_data = {}
        
        for ticker in tickers:
            self._rate_limit_wait()
            
            try:
                # Convert frequency
                freq_map = {'1d': 'day', '1h': 'hour', '15m': 'minute', '5m': 'minute', '1m': 'minute'}
                timespan = freq_map.get(frequency, 'day')
                multiplier = 1 if frequency in ['1d', '1h'] else int(frequency[:-1])
                
                url = f"{self.base_url}/v2/aggs/ticker/{ticker}/range/{multiplier}/{timespan}/{start}/{end}"
                params = {
                    'adjusted': 'true' if adjust else 'false',
                    'sort': 'asc',
                    'limit': 50000,
                    'apiKey': self.api_key
                }
                
                response = requests.get(url, params=params, timeout=30)
                data = response.json()
                
                if 'results' in data and data['results']:
                    df = pd.DataFrame(data['results'])
                    df['timestamp'] = pd.to_datetime(df['t'], unit='ms')
                    df.set_index('timestamp', inplace=True)
                    df = df.rename(columns={'c': 'close', 'o': 'open', 'h': 'high', 'l': 'low', 'v': 'volume'})
                    all_data[ticker] = df['close']
                
            except Exception as e:
                print(f"Polygon error for {ticker}: {e}")
                continue
        
        if not all_data:
            return None
        
        result = pd.DataFrame(all_data)
        return result.ffill()


class BinanceProvider(BaseProvider):
    """Binance provider (free, no API key for public data)"""
    
    def __init__(self):
        super().__init__(rate_limit=10.0)
        self.base_url = "https://api.binance.com/api/v3"
        self.futures_url = "https://fapi.binance.com/fapi/v1"
    
    def fetch(
        self,
        tickers: List[str],
        start: str,
        end: str,
        frequency: str,
        adjust: bool
    ) -> Optional[pd.DataFrame]:
        """Fetch from Binance (spot and futures)"""
        # Binance only supports crypto
        crypto_tickers = [t for t in tickers if self._is_crypto(t)]
        if not crypto_tickers:
            return None
        
        all_data = {}
        
        for ticker in crypto_tickers:
            self._rate_limit_wait()
            
            try:
                symbol = self._to_binance_symbol(ticker)
                interval = self._to_binance_interval(frequency)
                
                # Get klines
                start_ts = int(pd.Timestamp(start).timestamp() * 1000)
                end_ts = int(pd.Timestamp(end).timestamp() * 1000)
                
                url = f"{self.base_url}/klines"
                params = {
                    'symbol': symbol,
                    'interval': interval,
                    'startTime': start_ts,
                    'endTime': end_ts,
                    'limit': 1000
                }
                
                # Handle pagination for large date ranges
                all_klines = []
                while start_ts < end_ts:
                    response = requests.get(url, params=params, timeout=30)
                    klines = response.json()
                    if not klines:
                        break
                    all_klines.extend(klines)
                    start_ts = klines[-1][0] + 1
                    params['startTime'] = start_ts
                
                if all_klines:
                    df = pd.DataFrame(all_klines, columns=[
                        'timestamp', 'open', 'high', 'low', 'close', 'volume',
                        'close_time', 'quote_volume', 'trades', 'taker_buy_base',
                        'taker_buy_quote', 'ignore'
                    ])
                    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                    df.set_index('timestamp', inplace=True)
                    df = df[['open', 'high', 'low', 'close', 'volume']].astype(float)
                    all_data[ticker] = df['close']
                
            except Exception as e:
                print(f"Binance error for {ticker}: {e}")
                continue
        
        if not all_data:
            return None
        
        result = pd.DataFrame(all_data)
        return result.ffill()
    
    def _is_crypto(self, ticker: str) -> bool:
        """Check if ticker is crypto"""
        return ticker.endswith('-USD') or ticker.endswith('USDT')
    
    def _to_binance_symbol(self, ticker: str) -> str:
        """Convert to Binance symbol format"""
        if ticker.endswith('-USD'):
            return ticker.replace('-USD', 'USDT')
        return ticker
    
    def _to_binance_interval(self, freq: str) -> str:
        """Convert frequency to Binance interval"""
        mapping = {
            '1m': '1m',
            '5m': '5m',
            '15m': '15m',
            '1h': '1h',
            '1d': '1d',
        }
        return mapping.get(freq, '1d')


class CompositeProvider(BaseProvider):
    """Composite provider that tries multiple providers in order"""
    
    def __init__(self, providers: List[BaseProvider]):
        super().__init__()
        self.providers = providers
    
    def fetch(
        self,
        tickers: List[str],
        start: str,
        end: str,
        frequency: str,
        adjust: bool
    ) -> Optional[pd.DataFrame]:
        """Try each provider until one succeeds"""
        for provider in self.providers:
            try:
                data = provider.fetch(tickers, start, end, frequency, adjust)
                if data is not None and not data.empty:
                    return data
            except Exception as e:
                print(f"{provider.__class__.__name__} failed: {e}")
                continue
        return None