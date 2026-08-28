"""
Alternative Data Fetcher
Fetches funding rates, open interest, sentiment, on-chain data, etc.
"""
import os
import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from functools import lru_cache

from alpha.config import get_config


class AlternativeDataFetcher:
    """
    Fetches alternative data from various free sources:
    - Funding rates (Binance, Bybit, OKX)
    - Open interest
    - Fear & Greed Index
    - Exchange flows
    - Whale alerts
    - Google Trends
    """
    
    def __init__(self, config=None):
        self.config = config or get_config()
        self._cache = {}
        self._cache_ttl = 300  # 5 minutes
    
    def fetch(
        self,
        data_type: str,
        tickers: Optional[List[str]] = None,
        **kwargs
    ) -> Any:
        """Fetch alternative data by type"""
        method = getattr(self, f'_fetch_{data_type}', None)
        if method is None:
            raise ValueError(f"Unknown data type: {data_type}")
        return method(tickers, **kwargs)
    
    # ============================================================
    # Funding Rates
    # ============================================================
    def _fetch_funding_rates(
        self,
        tickers: Optional[List[str]] = None,
        exchanges: List[str] = ['binance', 'bybit', 'okx'],
        hours: int = 168  # 1 week
    ) -> pd.DataFrame:
        """
        Fetch funding rates from multiple exchanges
        Returns DataFrame with (timestamp, exchange, symbol, rate)
        """
        cache_key = f"funding_{exchanges}_{hours}h"
        if self._is_cached(cache_key):
            return self._cache[cache_key]['data']
        
        all_data = []
        
        for exchange in exchanges:
            try:
                if exchange == 'binance':
                    data = self._fetch_binance_funding(tickers, hours)
                elif exchange == 'bybit':
                    data = self._fetch_bybit_funding(tickers, hours)
                elif exchange == 'okx':
                    data = self._fetch_okx_funding(tickers, hours)
                else:
                    continue
                
                if not data.empty:
                    data['exchange'] = exchange
                    all_data.append(data)
                    
            except Exception as e:
                print(f"Funding rate fetch error for {exchange}: {e}")
        
        if not all_data:
            return pd.DataFrame()
        
        result = pd.concat(all_data, ignore_index=True)
        self._cache[cache_key] = {'data': result, 'time': time.time()}
        return result
    
    def _fetch_binance_funding(
        self,
        tickers: Optional[List[str]],
        hours: int
    ) -> pd.DataFrame:
        """Fetch Binance funding rates"""
        url = "https://fapi.binance.com/fapi/v1/fundingRate"
        
        if tickers:
            symbols = [self._to_binance_symbol(t) for t in tickers]
        else:
            # Get all perpetual symbols
            info_url = "https://fapi.binance.com/fapi/v1/exchangeInfo"
            info = requests.get(info_url).json()
            symbols = [
                s['symbol'] for s in info['symbols'] 
                if s['contractType'] == 'PERPETUAL' and s['status'] == 'TRADING'
            ]
        
        end_time = int(time.time() * 1000)
        start_time = end_time - hours * 3600 * 1000
        
        all_rates = []
        for symbol in symbols:
            params = {
                'symbol': symbol,
                'startTime': start_time,
                'endTime': end_time,
                'limit': 1000
            }
            try:
                resp = requests.get(url, params=params, timeout=10)
                rates = resp.json()
                for r in rates:
                    all_rates.append({
                        'symbol': r['symbol'].replace('USDT', '-USD'),
                        'timestamp': pd.to_datetime(r['fundingTime'], unit='ms'),
                        'rate': float(r['fundingRate'])
                    })
            except Exception:
                continue
        
        if not all_rates:
            return pd.DataFrame()
        
        return pd.DataFrame(all_rates)
    
    def _fetch_bybit_funding(
        self,
        tickers: Optional[List[str]],
        hours: int
    ) -> pd.DataFrame:
        """Fetch Bybit funding rates"""
        url = "https://api.bybit.com/v5/market/funding/history"
        
        if tickers:
            symbols = [self._to_bybit_symbol(t) for t in tickers]
        else:
            # Get all linear perpetuals
            info_url = "https://api.bybit.com/v5/market/instruments-info"
            info = requests.get(info_url, params={'category': 'linear'}).json()
            symbols = [s['symbol'] for s in info['result']['list']]
        
        end_time = int(time.time() * 1000)
        start_time = end_time - hours * 3600 * 1000
        
        all_rates = []
        for symbol in symbols:
            params = {
                'category': 'linear',
                'symbol': symbol,
                'startTime': start_time,
                'endTime': end_time,
                'limit': 200
            }
            try:
                resp = requests.get(url, params=params, timeout=10)
                data = resp.json()
                for r in data['result']['list']:
                    all_rates.append({
                        'symbol': r['symbol'].replace('USDT', '-USD'),
                        'timestamp': pd.to_datetime(int(r['fundingRateTimestamp']), unit='ms'),
                        'rate': float(r['fundingRate'])
                    })
            except Exception:
                continue
        
        if not all_rates:
            return pd.DataFrame()
        
        return pd.DataFrame(all_rates)
    
    def _fetch_okx_funding(
        self,
        tickers: Optional[List[str]],
        hours: int
    ) -> pd.DataFrame:
        """Fetch OKX funding rates"""
        url = "https://www.okx.com/api/v5/public/funding-rate-history"
        
        if tickers:
            symbols = [self._to_okx_symbol(t) for t in tickers]
        else:
            # Get all swap instruments
            info_url = "https://www.okx.com/api/v5/public/instruments"
            info = requests.get(info_url, params={'instType': 'SWAP'}).json()
            symbols = [s['instId'] for s in info['data']]
        
        end_time = int(time.time() * 1000)
        start_time = end_time - hours * 3600 * 1000
        
        all_rates = []
        for symbol in symbols:
            params = {
                'instId': symbol,
                'after': str(start_time),
                'before': str(end_time),
                'limit': 100
            }
            try:
                resp = requests.get(url, params=params, timeout=10)
                data = resp.json()
                for r in data['data']:
                    all_rates.append({
                        'symbol': r['instId'].replace('USDT', '-USD').replace('-SWAP', ''),
                        'timestamp': pd.to_datetime(int(r['fundingTime']), unit='ms'),
                        'rate': float(r['fundingRate'])
                    })
            except Exception:
                continue
        
        if not all_rates:
            return pd.DataFrame()
        
        return pd.DataFrame(all_rates)
    
    # ============================================================
    # Open Interest
    # ============================================================
    def _fetch_open_interest(
        self,
        tickers: Optional[List[str]] = None,
        exchanges: List[str] = ['binance', 'bybit', 'okx'],
        hours: int = 168
    ) -> pd.DataFrame:
        """Fetch open interest from multiple exchanges"""
        cache_key = f"oi_{exchanges}_{hours}h"
        if self._is_cached(cache_key):
            return self._cache[cache_key]['data']
        
        all_data = []
        
        for exchange in exchanges:
            try:
                if exchange == 'binance':
                    data = self._fetch_binance_oi(tickers, hours)
                elif exchange == 'bybit':
                    data = self._fetch_bybit_oi(tickers, hours)
                elif exchange == 'okx':
                    data = self._fetch_okx_oi(tickers, hours)
                else:
                    continue
                
                if not data.empty:
                    data['exchange'] = exchange
                    all_data.append(data)
            except Exception as e:
                print(f"OI fetch error for {exchange}: {e}")
        
        if not all_data:
            return pd.DataFrame()
        
        result = pd.concat(all_data, ignore_index=True)
        self._cache[cache_key] = {'data': result, 'time': time.time()}
        return result
    
    def _fetch_binance_oi(
        self,
        tickers: Optional[List[str]],
        hours: int
    ) -> pd.DataFrame:
        """Fetch Binance open interest"""
        url = "https://fapi.binance.com/futures/data/openInterestHist"
        
        if tickers:
            symbols = [self._to_binance_symbol(t) for t in tickers]
        else:
            symbols = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'ADAUSDT', 'AVAXUSDT']
        
        end_time = int(time.time() * 1000)
        start_time = end_time - hours * 3600 * 1000
        
        all_oi = []
        for symbol in symbols:
            params = {
                'symbol': symbol,
                'period': '1h',
                'startTime': start_time,
                'endTime': end_time,
                'limit': 500
            }
            try:
                resp = requests.get(url, params=params, timeout=10)
                data = resp.json()
                for r in data:
                    all_oi.append({
                        'symbol': r['symbol'].replace('USDT', '-USD'),
                        'timestamp': pd.to_datetime(r['timestamp'], unit='ms'),
                        'open_interest': float(r['sumOpenInterest']),
                        'open_interest_value': float(r['sumOpenInterestValue'])
                    })
            except Exception:
                continue
        
        if not all_oi:
            return pd.DataFrame()
        
        return pd.DataFrame(all_oi)
    
    def _fetch_bybit_oi(
        self,
        tickers: Optional[List[str]],
        hours: int
    ) -> pd.DataFrame:
        """Fetch Bybit open interest"""
        url = "https://api.bybit.com/v5/market/open-interest"
        
        if tickers:
            symbols = [self._to_bybit_symbol(t) for t in tickers]
        else:
            symbols = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT']
        
        all_oi = []
        for symbol in symbols:
            params = {
                'category': 'linear',
                'symbol': symbol,
                'intervalTime': '1h',
                'limit': 200
            }
            try:
                resp = requests.get(url, params=params, timeout=10)
                data = resp.json()
                for r in data['result']['list']:
                    all_oi.append({
                        'symbol': r['symbol'].replace('USDT', '-USD'),
                        'timestamp': pd.to_datetime(int(r['timestamp']), unit='ms'),
                        'open_interest': float(r['openInterest']),
                        'open_interest_value': float(r['openInterestValue'])
                    })
            except Exception:
                continue
        
        if not all_oi:
            return pd.DataFrame()
        
        return pd.DataFrame(all_oi)
    
    def _fetch_okx_oi(
        self,
        tickers: Optional[List[str]],
        hours: int
    ) -> pd.DataFrame:
        """Fetch OKX open interest"""
        url = "https://www.okx.com/api/v5/public/open-interest"
        
        if tickers:
            symbols = [self._to_okx_symbol(t) for t in tickers]
        else:
            symbols = ['BTC-USDT-SWAP', 'ETH-USDT-SWAP', 'SOL-USDT-SWAP']
        
        all_oi = []
        for symbol in symbols:
            params = {'instId': symbol}
            try:
                resp = requests.get(url, params=params, timeout=10)
                data = resp.json()
                for r in data['data']:
                    all_oi.append({
                        'symbol': r['instId'].replace('USDT', '-USD').replace('-SWAP', ''),
                        'timestamp': pd.to_datetime(int(r['ts']), unit='ms'),
                        'open_interest': float(r['oi']),
                        'open_interest_value': float(r['oiCcy'])
                    })
            except Exception:
                continue
        
        if not all_oi:
            return pd.DataFrame()
        
        return pd.DataFrame(all_oi)
    
    # ============================================================
    # Fear & Greed Index
    # ============================================================
    def _fetch_fear_greed(
        self,
        days: int = 365
    ) -> pd.DataFrame:
        """Fetch Fear & Greed Index"""
        cache_key = f"fear_greed_{days}d"
        if self._is_cached(cache_key):
            return self._cache[cache_key]['data']
        
        url = "https://api.alternative.me/fng/"
        params = {'limit': days, 'format': 'json'}
        
        try:
            resp = requests.get(url, params=params, timeout=10)
            data = resp.json()
            
            records = []
            for d in data['data']:
                records.append({
                    'date': pd.to_datetime(d['timestamp'], unit='s'),
                    'value': int(d['value']),
                    'classification': d['value_classification']
                })
            
            df = pd.DataFrame(records)
            df.set_index('date', inplace=True)
            df.sort_index(inplace=True)
            
            self._cache[cache_key] = {'data': df, 'time': time.time()}
            return df
            
        except Exception as e:
            print(f"Fear & Greed fetch error: {e}")
            return pd.DataFrame()
    
    # ============================================================
    # Google Trends
    # ============================================================
    def _fetch_google_trends(
        self,
        keywords: List[str],
        timeframe: str = 'today 12-m',
        geo: str = ''
    ) -> pd.DataFrame:
        """Fetch Google Trends data (requires pytrends)"""
        try:
            from pytrends.request import TrendReq
        except ImportError:
            print("pytrends not installed: pip install pytrends")
            return pd.DataFrame()
        
        pytrend = TrendReq(hl='en-US', tz=360)
        pytrend.build_payload(keywords, cat=0, timeframe=timeframe, geo=geo, gprop='')
        
        df = pytrend.interest_over_time()
        if 'isPartial' in df.columns:
            df = df.drop('isPartial', axis=1)
        
        return df
    
    # ============================================================
    # Exchange Net Flows
    # ============================================================
    def _fetch_exchange_flows(
        self,
        tickers: Optional[List[str]] = None,
        hours: int = 168
    ) -> pd.DataFrame:
        """Fetch exchange net flows (in/out)"""
        # This would typically use Glassnode, CryptoQuant, or similar
        # For free version, we can use some public APIs
        cache_key = f"exchange_flows_{hours}h"
        if self._is_cached(cache_key):
            return self._cache[cache_key]['data']
        
        # Placeholder - would integrate with actual APIs
        return pd.DataFrame()
    
    # ============================================================
    # Whale Alerts
    # ============================================================
    def _fetch_whale_alerts(
        self,
        min_value_usd: float = 1_000_000,
        hours: int = 24
    ) -> pd.DataFrame:
        """Fetch large transaction alerts"""
        # Whale Alert API (requires key)
        # https://docs.whale-alert.io/
        return pd.DataFrame()
    
    # ============================================================
    # Macro Data
    # ============================================================
    def _fetch_macro_data(
        self,
        series: List[str] = ['DGS10', 'DGS2', 'CPIAUCSL', 'UNRATE', 'FEDFUNDS']
    ) -> pd.DataFrame:
        """Fetch macro data from FRED"""
        try:
            import fredapi
        except ImportError:
            print("fredapi not installed: pip install fredapi")
            return pd.DataFrame()
        
        api_key = os.getenv('FRED_API_KEY')
        if not api_key:
            print("FRED API key not found")
            return pd.DataFrame()
        
        fred = fredapi.Fred(api_key=api_key)
        data = {}
        
        for s in series:
            try:
                series_data = fred.get_series(s)
                data[s] = series_data
            except Exception:
                continue
        
        if not data:
            return pd.DataFrame()
        
        return pd.DataFrame(data).ffill()
    
    # ============================================================
    # Helper Methods
    # ============================================================
    def _to_binance_symbol(self, ticker: str) -> str:
        return ticker.replace('-USD', 'USDT').replace('-', '')
    
    def _to_bybit_symbol(self, ticker: str) -> str:
        return ticker.replace('-USD', 'USDT')
    
    def _to_okx_symbol(self, ticker: str) -> str:
        base = ticker.replace('-USD', '')
        return f"{base}-USDT-SWAP"
    
    def _is_cached(self, key: str) -> bool:
        if key not in self._cache:
            return False
        age = time.time() - self._cache[key]['time']
        return age < self._cache_ttl
    
    def clear_cache(self):
        self._cache.clear()
    
    def get_available_data_types(self) -> List[str]:
        """Get list of available data types"""
        return [
            'funding_rates',
            'open_interest',
            'fear_greed',
            'google_trends',
            'exchange_flows',
            'whale_alerts',
            'macro_data',
        ]