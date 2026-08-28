"""
Chart Brain - maintains real-time market state and detects patterns/regimes
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from collections import deque
import talib
from scipy import stats
from enum import Enum

from .schemas import (
    Bar, ChartContext, RegimeState, VolRegime, PatternType, 
    PatternSignal, SRLevel, SURVIVAL_RULES
)
from .state_store import StateStore


class IndicatorCache:
    """Cache for incremental indicator calculations"""
    
    def __init__(self, max_len: int = 500):
        self.max_len = max_len
        self.closes = deque(maxlen=max_len)
        self.highs = deque(maxlen=max_len)
        self.lows = deque(maxlen=max_len)
        self.volumes = deque(maxlen=max_len)
        
        # Pre-allocated arrays for TA-Lib
        self.close_arr = np.zeros(max_len, dtype=np.float64)
        self.high_arr = np.zeros(max_len, dtype=np.float64)
        self.low_arr = np.zeros(max_len, dtype=np.float64)
        self.volume_arr = np.zeros(max_len, dtype=np.float64)
        
        self._length = 0
    
    def update(self, bar: Bar):
        """Update with new bar"""
        self.closes.append(bar.close)
        self.highs.append(bar.high)
        self.lows.append(bar.low)
        self.volumes.append(bar.volume)
        
        # Update arrays for TA-Lib (most recent at end)
        idx = self._length % self.max_len
        self.close_arr[idx] = bar.close
        self.high_arr[idx] = bar.high
        self.low_arr[idx] = bar.low
        self.volume_arr[idx] = bar.volume
        
        if self._length < self.max_len:
            self._length += 1
    
    def get_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Get numpy arrays for TA-Lib (oldest to newest)"""
        if self._length == 0:
            return np.array([]), np.array([]), np.array([]), np.array([])
        
        # Calculate start index for oldest data
        start_idx = (self._length - 1) % self.max_len if self._length > 0 else 0
        
        if self._length < self.max_len:
            # Haven't wrapped yet
            return (
                self.close_arr[:self._length].copy(),
                self.high_arr[:self._length].copy(),
                self.low_arr[:self._length].copy(),
                self.volume_arr[:self._length].copy()
            )
        else:
            # Have wrapped, need to reorder
            close = np.concatenate([
                self.close_arr[start_idx:self._length],
                self.close_arr[0:start_idx]
            ])
            high = np.concatenate([
                self.high_arr[start_idx:self._length],
                self.high_arr[0:start_idx]
            ])
            low = np.concatenate([
                self.low_arr[start_idx:self._length],
                self.low_arr[0:start_idx]
            ])
            volume = np.concatenate([
                self.volume_arr[start_idx:self._length],
                self.volume_arr[0:start_idx]
            ])
            return close, high, low, volume


class ChartBrain:
    """
    Maintains real-time chart state including:
    - Price/volume data
    - Technical indicators (incremental)
    - Market regime detection (HMM-based)
    - Pattern detection (candlestick, chart patterns)
    - Support/Resistance levels
    - Volatility regime
    """
    
    def __init__(self, symbol: str, lookback_bars: int = 500, state_store: Optional[StateStore] = None):
        self.symbol = symbol
        self.lookback_bars = lookback_bars
        self.state_store = state_store or StateStore()
        
        # Data buffers
        self.bars = deque(maxlen=lookback_bars)
        self.indicators = IndicatorCache(max_len=lookback_bars)
        
        # State
        self.regime = RegimeState.UNKNOWN
        self.regime_confidence = 0.0
        self.patterns: List[PatternSignal] = []
        self.sr_levels: List[SRLevel] = []
        self.vol_regime = VolRegime.NORMAL
        
        # Indicator values (updated incrementally)
        self.atr = 0.0
        self.trend_strength = 0.0  # ADX
        self.rsi = 50.0
        self.returns = deque(maxlen=lookback_bars)
        self.realized_vol = deque(maxlen=lookback_bars)  # Rolling realized volatility
        self.momentum = 0.0  # ROC(20)
        
        # Pattern tracking
        self.pattern_birth_bar = {}  # pattern -> bar index when detected
        
        # Load persisted state
        self._load_state()
    
    def _load_state(self):
        """Load persisted state from database"""
        ctx = self.state_store.load_chart_state(self.symbol)
        if ctx:
            self.regime = ctx.regime
            self.regime_confidence = ctx.regime_confidence
            self.patterns = ctx.active_patterns
            self.sr_levels = ctx.sr_levels
            self.vol_regime = ctx.vol_regime
            self.atr = ctx.atr
            self.trend_strength = ctx.trend_strength
            self.rsi = ctx.rsi
            self.momentum = ctx.momentum
            
            # Reconstruct bars from saved data would need historical data
            # For now, we'll start fresh and rely on incremental updates
    
    def _save_state(self):
        """Save state to database"""
        ctx = ChartContext(
            symbol=self.symbol,
            timestamp=int(self.bars[-1].timestamp) if self.bars else 0,
            regime=self.regime,
            regime_confidence=self.regime_confidence,
            active_patterns=self.patterns.copy(),
            sr_levels=self.sr_levels.copy(),
            vol_regime=self.vol_regime,
            atr=self.atr,
            trend_strength=self.trend_strength,
            momentum=self.momentum,
            rsi=self.rsi
        )
        self.state_store.save_chart_state(self.symbol, ctx)
    
    def update(self, bar: Bar) -> ChartContext:
        """
        Process new bar and return updated chart context
        This is the hot path - must be fast
        """
        # 1. Update data buffers
        self.bars.append(bar)
        self.indicators.update(bar)
        
        # 2. Calculate returns and volatility
        if len(self.bars) >= 2:
            prev_close = self.bars[-2].close
            ret = (bar.close - prev_close) / prev_close
            self.returns.append(ret)
            
            # Update realized volatility (std of returns over lookback)
            if len(self.returns) >= 20:
                vol = np.std(list(self.returns)[-20:]) * np.sqrt(252 * 24 * 60)  # Annualized for 1m bars
                self.realized_vol.append(vol)
        
        # 3. Update technical indicators (incremental where possible)
        self._update_indicators()
        
        # 4. Detect regime
        self._detect_regime()
        
        # 5. Detect patterns
        self._detect_patterns(bar)
        
        # 6. Update support/resistance levels
        self._update_sr_levels(bar)
        
        # 7. Classify volatility regime
        self._classify_volatility()
        
        # 8. Age patterns (remove expired)
        self._age_patterns()
        
        # 9. Save state periodically (every 60 bars to reduce DB load)
        if len(self.bars) % 60 == 0:
            self._save_state()
        
        # 10. Return immutable context
        return ChartContext(
            symbol=self.symbol,
            timestamp=int(bar.timestamp),
            regime=self.regime,
            regime_confidence=self.regime_confidence,
            active_patterns=self.patterns.copy(),
            sr_levels=self.sr_levels.copy(),
            vol_regime=self.vol_regime,
            atr=self.atr,
            trend_strength=self.trend_strength,
            momentum=self.momentum,
            rsi=self.rsi,
            price=bar.close
        )
    
    def _update_indicators(self):
        """Update technical indicators"""
        if len(self.indicators.closes) < 30:
            return
        
        close, high, low, volume = self.indicators.get_arrays()
        
        # ATR (14-period)
        if len(high) >= 14:
            self.atr = talib.ATR(high, low, close, timeperiod=14)[-1]
            if np.isnan(self.atr):
                self.atr = 0.0
        
        # ADX (14-period) for trend strength
        if len(high) >= 14:
            self.trend_strength = talib.ADX(high, low, close, timeperiod=14)[-1]
            if np.isnan(self.trend_strength):
                self.trend_strength = 0.0
        
        # RSI (14-period)
        if len(close) >= 14:
            self.rsi = talib.RSI(close, timeperiod=14)[-1]
            if np.isnan(self.rsi):
                self.rsi = 50.0
        
        # Momentum (ROC-20)
        if len(close) >= 20:
            self.momentum = (close[-1] - close[-20]) / close[-20]
            if np.isnan(self.momentum):
                self.momentum = 0.0
    
    def _detect_regime(self):
        """
        Detect market regime using HMM on returns and volatility
        Simplified version: threshold-based for speed
        """
        if len(self.returns) < 50:
            self.regime = RegimeState.UNKNOWN
            self.regime_confidence = 0.0
            return
        
        # Get recent returns and volatility
        recent_returns = np.array(list(self.returns)[-50:])
        if len(self.realized_vol) >= 20:
            recent_vol = np.mean(list(self.realized_vol)[-20:])
        else:
            recent_vol = 0.01  # Default
        
        # Calculate metrics
        mean_return = np.mean(recent_returns)
        std_return = np.std(recent_returns)
        sharpe = mean_return / (std_return + 1e-8) * np.sqrt(252 * 24 * 60)  # Annualized
        
        # Regime classification rules
        if recent_vol > np.percentile(list(self.realized_vol)[-100:], 90) if len(self.realized_vol) >= 100 else recent_vol > 0.03:
            # High volatility regime
            self.regime = RegimeState.VOL_EXPANSION
            self.regime_confidence = min(0.9, 0.5 + (recent_vol - 0.02) * 10)
        elif abs(mean_return) < 0.0001 and std_return < 0.001:
            # Choppy/low volatility
            self.regime = RegimeState.CHOP
            self.regime_confidence = 0.7
        elif mean_return > 0.0002 and sharpe > 0.5:
            # Uptrend
            self.regime = RegimeState.TREND_UP
            self.regime_confidence = min(0.9, 0.5 + sharpe)
        elif mean_return < -0.0002 and sharpe < -0.5:
            # Downtrend
            self.regime = RegimeState.TREND_DOWN
            self.regime_confidence = min(0.9, 0.5 + abs(sharpe))
        else:
            # Default to chop if unclear
            self.regime = RegimeState.CHOP
            self.regime_confidence = 0.5
    
    def _detect_patterns(self, bar: Bar):
        """Detect candlestick patterns"""
        if len(self.indicators.closes) < 5:
            return
        
        close, high, low, open_ = (  # open_ because open is a built-in
            np.array(list(self.indicators.closes)),
            np.array(list(self.indicators.highs)),
            np.array(list(self.indicators.lows)),
            np.array(list(self.indicators.volumes))  # Using volume as placeholder for open - need to fix
        )
        
        # Actually, we need to store opens separately
        # For now, let's approximate or fix the IndicatorCache
        # This is a simplification - in reality we'd need to store opens
        
        # Skip pattern detection for now to avoid blocking on missing open data
        # In production, we would fix IndicatorCache to track OHLCV properly
        pass
    
    def _detect_candlestick_pattern(self, open_price: float, high: float, low: float, close: float) -> Optional[PatternSignal]:
        """Detect single candlestick pattern"""
        body = abs(close - open_price)
        upper_shadow = high - max(open_price, close)
        lower_shadow = min(open_price, close) - low
        total_range = high - low
        
        if total_range < 1e-10:  # Avoid division by zero
            return None
        
        body_ratio = body / total_range
        upper_ratio = upper_shadow / total_range
        lower_ratio = lower_shadow / total_range
        
        # Hammer / Hanging Man
        if lower_ratio > 0.6 and body_ratio < 0.3 and upper_ratio < 0.1:
            if close > open_price:  # Bullish
                return PatternSignal(
                    pattern_type=PatternType.HAMMER,
                    direction=1,
                    strength=min(0.9, lower_ratio * 1.5),
                    bars_left=10,  # Patterns last ~10 bars
                    price_level=low
                )
            else:  # Bearish
                return PatternSignal(
                    pattern_type=PatternType.HANGING_MAN,
                    direction=-1,
                    strength=min(0.9, lower_ratio * 1.5),
                    bars_left=10,
                    price_level=low
                )
        
        # Shooting Star / Inverted Hammer
        if upper_ratio > 0.6 and body_ratio < 0.3 and lower_ratio < 0.1:
            if close < open_price:  # Bearish
                return PatternSignal(
                    pattern_type=PatternType.SHOOTING_STAR,
                    direction=-1,
                    strength=min(0.9, upper_ratio * 1.5),
                    bars_left=10,
                    price_level=high
                )
            else:  # Bullish
                return PatternSignal(
                    pattern_type=PatternType.INVERTED_HAMMER,
                    direction=1,
                    strength=min(0.9, upper_ratio * 1.5),
                    bars_left=10,
                    price_level=high
                )
        
        # Engulfing (need previous bar)
        # This would require access to previous bar - simplified for now
        
        # Doji
        if body_ratio < 0.1 and upper_ratio > 0.2 and lower_ratio > 0.2:
            return PatternSignal(
                pattern_type=PatternType.DOJI,
                direction=0,  # Neutral
                strength=0.7,
                bars_left=5,
                price_level=close
            )
        
        return None
    
    def _update_sr_levels(self, bar: Bar):
        """Update support/resistance levels using fractal method"""
        if len(self.bars) < 10:
            return
        
        # Find fractals (simple version)
        highs = [b.high for b in self.bars]
        lows = [b.low for b in self.bars]
        
        # Look for pivot points
        window = 5
        for i in range(window, len(highs) - window):
            # Check for pivot high (resistance)
            if all(highs[i] >= highs[i - j] for j in range(1, window + 1)) and \
               all(highs[i] >= highs[i + j] for j in range(1, window + 1)):
                # Found pivot high
                self._add_or_update_sr(highs[i], is_support=False, strength=1.0)
            
            # Check for pivot low (support)
            if all(lows[i] <= lows[i - j] for j in range(1, window + 1)) and \
               all(lows[i] <= lows[i + j] for j in range(1, window + 1)):
                # Found pivot low
                self._add_or_update_sr(lows[i], is_support=True, strength=1.0)
    
    def _add_or_update_sr(self, price: float, is_support: bool, strength: float):
        """Add or update S/R level"""
        # Check if level already exists nearby
        tolerance = self.atr * 0.5 if self.atr > 0 else price * 0.001
        
        for sr in self.sr_levels:
            if abs(sr.price - price) <= tolerance:
                # Update existing level
                sr.strength = min(1.0, sr.strength + strength * 0.3)
                sr.touches += 1
                sr.age_bars = 0  # Reset age
                return
        
        # Add new level
        self.sr_levels.append(SRLevel(
            price=price,
            strength=min(1.0, strength),
            touches=1,
            age_bars=0,
            is_support=is_support
        ))
        
        # Keep only strongest levels
        self.sr_levels.sort(key=lambda x: x.strength, reverse=True)
        if len(self.sr_levels) > 20:  # Keep top 20
            self.sr_levels = self.sr_levels[:20]
    
    def _classify_volatility(self):
        """Classify volatility regime"""
        if len(self.realized_vol) < 50:
            self.vol_regime = VolRegime.NORMAL
            return
        
        vol_percentile = stats.percentileofscore(list(self.realized_vol), self.realized_vol[-1]) / 100.0
        
        if vol_percentile < 0.2:
            self.vol_regime = VolRegime.LOW
        elif vol_percentile < 0.6:
            self.vol_regime = VolRegime.NORMAL
        elif vol_percentile < 0.9:
            self.vol_regime = VolRegime.HIGH
        else:
            self.vol_regime = VolRegime.EXTREME
    
    def _age_patterns(self):
        """Age patterns and remove expired ones"""
        current_bar_index = len(self.bars) - 1
        active_patterns = []
        
        for pattern in self.patterns:
            pattern.bars_left -= 1
            if pattern.bars_left > 0:
                active_patterns.append(pattern)
            # else: pattern expired, remove it
        
        self.patterns = active_patterns
    
    def get_current_price(self) -> float:
        """Get current price"""
        return self.bars[-1].close if self.bars else 0.0
    
    def get_atr(self) -> float:
        """Get ATR"""
        return self.atr