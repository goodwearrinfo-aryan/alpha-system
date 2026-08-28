"""
Backtesting Engine
Vectorized and event-driven backtesting framework
"""
from .engine import *
from .metrics import *

__all__ = [
    # Backtesting engine
    'BacktestEngine',
    'VectorizedBacktester',
    'EventDrivenBacktester',
    
    # Backtesting metrics
    'calculate_returns',
    'calculate_sharpe',
    'calculate_sortino',
    'calculate_max_drawdown',
    'calculate_calmar',
    'calculate_hit_rate',
    'calculate_turnover',
    'calculate_win_loss_ratio',
    'calculate_profit_factor'
]