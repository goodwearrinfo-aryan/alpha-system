"""
Data Providers
Market data providers for various exchanges and data sources
"""
import sys
import os

# Import the providers module directly to avoid circular imports
# Get the directory of this file
_current_dir = os.path.dirname(os.path.abspath(__file__))
_providers_path = os.path.join(_current_dir, 'providers.py')

# Import the providers module
if os.path.exists(_providers_path):
    # Add the current directory to sys.path if not already there
    if _current_dir not in sys.path:
        sys.path.insert(0, _current_dir)
    
    # Import the module
    import providers as _providers_module
    
    # Export the providers
    YFinanceProvider = _providers_module.YFinanceProvider
    AlphaVantageProvider = _providers_module.AlphaVantageProvider
    PolygonProvider = _providers_module.PolygonProvider
    BinanceProvider = _providers_module.BinanceProvider
    CompositeProvider = _providers_module.CompositeProvider
else:
    # Fallback to dummy classes if file not found
    class _NotImplementedProvider:
        def __init__(self, *args, **kwargs):
            raise NotImplementedError("Provider not installed.")
    
    YFinanceProvider = _NotImplementedProvider
    AlphaVantageProvider = _NotImplementedProvider
    PolygonProvider = _NotImplementedProvider
    BinanceProvider = _NotImplementedProvider
    CompositeProvider = _NotImplementedProvider

# Lazy imports for WebSocket providers to avoid circular dependencies
def get_binance_ws_provider():
    from .ws_provider import BinanceWSProvider
    return BinanceWSProvider

# Backward compatibility - provide getter functions
def get_yfinance_provider():
    return YFinanceProvider

def get_alphavantage_provider():
    return AlphaVantageProvider

def get_polygon_provider():
    return PolygonProvider

def get_binance_provider():
    return BinanceProvider

__all__ = [
    'YFinanceProvider',
    'AlphaVantageProvider', 
    'PolygonProvider',
    'BinanceProvider',
    'CompositeProvider',
    'get_yfinance_provider',
    'get_alphavantage_provider',
    'get_polygon_provider',
    'get_binance_provider',
    'get_binance_ws_provider'
]