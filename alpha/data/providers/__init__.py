"""
Data Providers
Market data providers for various exchanges and data sources
"""
# Lazy imports to avoid circular dependencies
_YFinanceProvider = None
_AlphaVantageProvider = None
_PolygonProvider = None
_BinanceProvider = None


def get_yfinance_provider():
    global _YFinanceProvider
    if _YFinanceProvider is None:
        from .yfinance_provider import YFinanceProvider
        _YFinanceProvider = YFinanceProvider
    return _YFinanceProvider


def get_alphavantage_provider():
    global _AlphaVantageProvider
    if _AlphaVantageProvider is None:
        from .alphavantage_provider import AlphaVantageProvider
        _AlphaVantageProvider = AlphaVantageProvider
    return _AlphaVantageProvider


def get_polygon_provider():
    global _PolygonProvider
    if _PolygonProvider is None:
        from .polygon_provider import PolygonProvider
    return _PolygonProvider


def get_binance_provider():
    global _BinanceProvider
    if _BinanceProvider is None:
        from .binance_provider import BinanceProvider
    return _BinanceProvider


# For backward compatibility, provide dummy classes that raise NotImplementedError
class _NotImplementedProvider:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("Provider not implemented. Install required dependencies.")

YFinanceProvider = _NotImplementedProvider
AlphaVantageProvider = _NotImplementedProvider
PolygonProvider = _NotImplementedProvider
BinanceProvider = _NotImplementedProvider

__all__ = [
    'YFinanceProvider',
    'AlphaVantageProvider', 
    'PolygonProvider',
    'BinanceProvider',
    'get_yfinance_provider',
    'get_alphavantage_provider',
    'get_polygon_provider',
    'get_binance_provider',
]
