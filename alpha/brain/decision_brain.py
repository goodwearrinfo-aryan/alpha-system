"""
Decision Brain - makes trading decisions based on market context
"""
import logging
from typing import List, Dict, Optional, Tuple
import numpy as np
from enum import Enum
from dataclasses import dataclass

from .schemas import (
    Bar, ChartContext, RegimeState, VolRegime, PatternType,
    PatternSignal, SRLevel, Order, Decision, Position, Positions,
    SURVIVAL_RULES, REGIME_SCALARS, LEARNING_RATES, MODEL_NAMES, KellyEstimate
)
from .state_store import StateStore
# Import existing components (these would be from your existing codebase)
# For now, we'll create mock interfaces - in reality these would import your actual implementations
from alpha.models.linear import RidgeRegression, LassoRegression, ElasticNet
from alpha.models.tree import LightGBMModel, XGBoostModel, CatBoostModel
from alpha.models.neural import MLPModel, LSTMModel, TransformerModel
from alpha.models.ensemble import VotingEnsemble, StackingEnsemble, BlendingEnsemble, DynamicWeightingEnsemble
from alpha.validation.metrics import calculate_ic, calculate_sharpe
from alpha.risk.covariance import LedoitWolfCovariance, ExponentiallyWeightedCovariance
from alpha.risk.budgeting import EqualRiskBudgeter, RiskParityBudgeter, MaximumDiversificationBudgeter
from alpha.portfolio.optimization import MeanVarianceOptimizer, MaxSharpeOptimizer, RiskParityOptimizer


class DecisionBrain:
    """
    Decision making engine that:
    1. Takes ChartContext and current positions
    2. Generates raw signals from factors/models
    3. Applies regime-adaptive model weighting
    4. Modulates signals by patterns
    5. Applies risk gates (hard stops)
    6. Calculates position sizes (Kelly, vol-target, etc.)
    7. Constructs portfolio (if multi-asset)
    8. Generates orders
    """
    
    def __init__(self, config: Dict, state_store: Optional[StateStore] = None):
        """
        Initialize the decision brain
        
        Args:
            config: Configuration dictionary
            state_store: Optional state store instance
        """
        self.config = config
        self.state_store = state_store or StateStore()
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        
        # Load persisted state
        self.model_weights = self.state_store.load_model_weights()
        self.kelly_estimates = self.state_store.load_kelly_estimates()
        
        # Initialize models (in reality, these would be pre-trained)
        self.models = self._initialize_models()
        
        # Risk parameters
        self.max_position_pct = config.get('max_position_pct', SURVIVAL_RULES['max_position_pct'])
        self.max_leverage = config.get('max_leverage', SURVIVAL_RULES['max_leverage'])
        self.min_edge_bp = config.get('min_edge_bp', SURVIVAL_RULES['min_edge_bp'])
        self.kelly_cap = config.get('kelly_cap', SURVIVAL_RULES['kelly_cap'])
        
        # Signal thresholds
        self.signal_entry_threshold = config.get('signal_entry_threshold', 0.5)
        self.signal_exit_threshold = config.get('signal_exit_threshold', 0.2)
        
        # Pattern modulation factors
        self.pattern_boost = {
            PatternType.HAMMER: 1.5,
            PatternType.ENGULFING_BULL: 1.3,
            PatternType.INVERTED_HAMMER: 1.2,
            PatternType.MORNING_STAR: 1.4,
            PatternType.SHOOTING_STAR: 0.5,  # Reduce longs / increase shorts
            PatternType.ENGULFING_BEAR: 0.5,
            PatternType.HANGING_MAN: 0.5,
        }
    
    def _initialize_models(self) -> Dict[str, any]:
        """Initialize model instances"""
        models = {}
        
        # Linear models (should always be available with scikit-learn)
        try:
            models['ridge'] = RidgeRegression(alpha=1.0)
            models['lasso'] = LassoRegression(alpha=0.1)
            models['elastic_net'] = ElasticNet(alpha=0.1, l1_ratio=0.5)
        except Exception as e:
            self.logger.warning(f"Failed to initialize linear models: {e}")
        
        # Tree models
        try:
            models['lightgbm'] = LightGBMModel(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1
            )
        except ImportError:
            self.logger.warning("LightGBM not installed, skipping")
        except Exception as e:
            self.logger.warning(f"Failed to initialize LightGBM: {e}")
            
        try:
            models['xgboost'] = XGBoostModel(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1
            )
        except ImportError:
            self.logger.warning("XGBoost not installed, skipping")
        except Exception as e:
            self.logger.warning(f"Failed to initialize XGBoost: {e}")
            
        try:
            models['catboost'] = CatBoostModel(
                iterations=100,
                depth=6,
                learning_rate=0.1,
                verbose=False
            )
        except ImportError:
            self.logger.warning("CatBoost not installed, skipping")
        except Exception as e:
            self.logger.warning(f"Failed to initialize CatBoost: {e}")
        
        # Neural networks
        try:
            models['mlp'] = MLPModel(
                hidden_layers=[64, 32],
                dropout_rate=0.2
            )
        except ImportError:
            self.logger.warning("TensorFlow/Torch not installed, skipping MLP")
        except Exception as e:
            self.logger.warning(f"Failed to initialize MLP: {e}")
            
        try:
            models['lstm'] = LSTMModel(
                sequence_length=20,
                hidden_units=50
            )
        except ImportError:
            self.logger.warning("TensorFlow/Torch not installed, skipping LSTM")
        except Exception as e:
            self.logger.warning(f"Failed to initialize LSTM: {e}")
            
        try:
            models['transformer'] = TransformerModel(
                sequence_length=20,
                d_model=64,
                n_heads=4
            )
        except ImportError:
            self.logger.warning("TensorFlow/Torch not installed, skipping Transformer")
        except Exception as e:
            self.logger.warning(f"Failed to initialize Transformer: {e}")
        
        # Ensembles (these would be configured with base models)
        # For simplicity, we'll create them later when we have base model predictions
        # Only create ensemble models if we have at least some base models
        base_models = [k for k, v in models.items() if v is not None]
        if len(base_models) >= 2:
            try:
                # Create a simple voting ensemble with available models
                base_model_instances = [models[k] for k in base_models[:3]]  # Use up to 3 models
                models['voting'] = VotingEnsemble(models=base_model_instances)
            except Exception as e:
                self.logger.warning(f"Failed to create voting ensemble: {e}")
                
            try:
                # Create a simple stacking ensemble
                base_model_instances = [models[k] for k in base_models[:3]]
                models['stacking'] = StackingEnsemble(models=base_model_instances)
            except Exception as e:
                self.logger.warning(f"Failed to create stacking ensemble: {e}")
        
        # Log how many models we successfully initialized
        initialized_count = len([k for k, v in models.items() if v is not None])
        self.logger.info(f"Initialized {initialized_count} models")
        
        return models
    
    def decide(self, ctx: ChartContext, positions: Positions) -> Decision:
        """
        Main decision function: (context, positions) -> decision
        """
        # 1. Generate raw signals from factors and models
        raw_signals = self._generate_raw_signals(ctx)
        
        if not raw_signals:
            return Decision(
                orders=[],
                rationale="No signals generated",
                risk_metrics={}
            )
        
        # 2. Apply regime-adaptive model blending
        model_signal = self._blend_models_by_regime(raw_signals, ctx.regime)
        
        # 3. Modulate by patterns
        modulated_signal = self._modulate_by_patterns(model_signal, ctx.active_patterns)
        
        # 4. Apply risk gates (HARD STOPS - no exceptions)
        if not self._risk_gate_pass(modulated_signal, positions, ctx):
            return Decision(
                orders=[],
                rationale=f"Risk gate failed: regime={ctx.regime.value}, vol={ctx.vol_regime.value}",
                risk_metrics=self._calculate_risk_metrics(positions, ctx)
            )
        
        # 5. Calculate position size
        target_size = self._calculate_position_size(modulated_signal, ctx, positions)
        
        # 6. For single-asset, create orders
        # For multi-asset, would call portfolio constructor
        orders = self._generate_orders(target_size, ctx, positions)
        
        # 7. Create decision with rationale
        rationale = self._build_rationale(ctx, modulated_signal, target_size, orders)
        risk_metrics = self._calculate_risk_metrics(positions, ctx)
        
        return Decision(
            orders=orders,
            rationale=rationale,
            risk_metrics=risk_metrics,
            meta={
                'regime': ctx.regime.value,
                'regime_confidence': ctx.regime_confidence,
                'vol_regime': ctx.vol_regime.value,
                'pattern_count': len(ctx.active_patterns),
                'model_signal': model_signal,
                'final_signal': modulated_signal,
                'target_size': target_size
            }
        )
    
    def _generate_raw_signals(self, ctx: ChartContext) -> Dict[str, float]:
        """
        Generate raw signals from all available models/factors
        Returns dict of model_name -> signal (-1 to 1)
        """
        # In a real implementation, this would:
        # 1. Compute all factors from alpha.factors.* 
        # 2. Feed factors to each model to get predictions
        # 3. Convert predictions to signals (-1 to 1)
        
        # For now, we'll simulate with a simple signal based on price action
        # This is a placeholder - in reality you'd integrate your factor library
        
        signals = {}
        
        # Simple momentum signal as placeholder
        if ctx.momentum != 0:
            momentum_signal = np.tanh(ctx.momentum * 10)  # Scale to -1,1
            for model_name in MODEL_NAMES[:5]:  # First 5 models get momentum signal
                signals[model_name] = momentum_signal * np.random.uniform(0.8, 1.2)  # Add model-specific noise
        
        # Mean reversion signal
        if ctx.rsi < 30:
            mean_reversion_signal = 0.7  # Bullish
        elif ctx.rsi > 70:
            mean_reversion_signal = -0.7  # Bearish
        else:
            mean_reversion_signal = 0.0
        
        for model_name in MODEL_NAMES[5:10]:  # Next 5 models get mean reversion
            signals[model_name] = mean_reversion_signal * np.random.uniform(0.8, 1.2)
        
        # Trend following signal
        if ctx.trend_strength > 25:
            trend_signal = np.tanh(ctx.trend_strength / 50) * (1 if ctx.momentum > 0 else -1)
            for model_name in MODEL_NAMES[10:]:  # Remaining models get trend signal
                signals[model_name] = trend_signal * np.random.uniform(0.8, 1.2)
        
        # Ensure we have signals for all models
        for model_name in MODEL_NAMES:
            if model_name not in signals:
                signals[model_name] = 0.0
        
        return signals
    
    def _blend_models_by_regime(self, raw_signals: Dict[str, float], regime: RegimeState) -> float:
        """
        Blend model signals using regime-adaptive weights
        """
        if not raw_signals:
            return 0.0
        
        # Get weights for this regime
        regime_weights = {}
        total_weight = 0.0
        
        for model_name, weight in self.model_weights.weights.get(regime, {}).items():
            if model_name in raw_signals:
                regime_weights[model_name] = weight
                total_weight += weight
        
        # If no regime-specific weights, use equal weights
        if total_weight == 0:
            for model_name in raw_signals.keys():
                regime_weights[model_name] = 1.0
                total_weight += 1.0
        
        # Normalize weights
        if total_weight > 0:
            for model_name in regime_weights:
                regime_weights[model_name] /= total_weight
        
        # Calculate weighted average
        blended_signal = 0.0
        for model_name, signal in raw_signals.items():
            weight = regime_weights.get(model_name, 0.0)
            blended_signal += signal * weight
        
        return blended_signal
    
    def _modulate_by_patterns(self, signal: float, patterns: List[PatternSignal]) -> float:
        """
        Modulate signal by active patterns
        """
        modulated = signal
        
        for pattern in patterns:
            if pattern.pattern_type in self.pattern_boost:
                # Apply pattern boost/reduction
                boost_factor = self.pattern_boost[pattern.pattern_type]
                
                # For directional patterns, align with pattern direction
                if pattern.direction != 0:  # Not neutral like doji
                    # If signal and pattern agree, boost; if disagree, reduce
                    agreement = np.sign(signal) * pattern.direction
                    if agreement > 0:  # Same direction
                        modulated *= boost_factor
                    else:  # Opposite direction
                        modulated *= (2.0 - boost_factor)  # Reduce towards zero
                else:
                    # Neutral pattern (like doji) reduces signal strength
                    modulated *= 0.7
                
                # Apply strength weighting
                modulated = modulated * (1.0 - pattern.strength) + modulated * pattern.strength * (modulated / abs(modulated) if modulated != 0 else 0)
        
        # Ensure signal stays in reasonable bounds
        return np.clip(modulated, -3.0, 3.0)
    
    def _risk_gate_pass(self, signal: float, positions: Positions, ctx: ChartContext) -> bool:
        """
        HARD RISK GATES - violate any and return FLAT
        """
        # 1. Check survival state (daily/weekly drawdown limits)
        survival = self.state_store.load_survival_state()
        if survival['daily_dd'] >= SURVIVAL_RULES['max_daily_dd']:
            return False
        if survival['weekly_dd'] >= SURVIVAL_RULES['max_weekly_dd']:
            return False
        
        # 2. Check volatility regime - no new positions in EXTREME volatility
        if ctx.vol_regime == VolRegime.EXTREME:
            return False
        
        # 3. Check if we already have a position in this asset (for simplicity, single-asset logic)
        # In multi-asset, would check correlation exposure
        current_pos = positions.get(ctx.symbol)
        if current_pos and abs(current_pos.quantity) > 0:
            # Only allow reducing position, not increasing
            current_signal = np.sign(current_pos.quantity) if current_pos.quantity != 0 else 0
            new_signal = np.sign(signal) if signal != 0 else 0
            if current_signal != 0 and new_signal == current_signal:
                # Trying to increase existing position - check if we should allow scaling in
                # For now, only allow reducing or flattening
                if abs(signal) < abs(current_pos.quantity / positions.total_value() * 10):  # Rough check
                    return True  # Allow reducing
                return False  # Don't allow increasing
        
        # 4. Check minimum edge threshold
        # Signal must exceed noise floor for regime
        noise_floor = self._get_noise_floor(ctx.regime)
        if abs(signal) < noise_floor:
            return False
        
        # 5. Check leverage limit
        # For single-asset, this is implicit in position sizing
        # For multi-asset, would check portfolio leverage
        
        # 6. Check for news blackout (simplified - would integrate calendar)
        # For now, assume no news blackout
        
        return True
    
    def _get_noise_floor(self, regime: RegimeState) -> float:
        """Get minimum signal threshold for regime"""
        noise_floors = {
            RegimeState.TREND_UP: 0.15,
            RegimeState.TREND_DOWN: 0.15,
            RegimeState.CHOP: 0.30,  # Need stronger signal in choppy markets
            RegimeState.VOL_EXPANSION: 0.25,
            RegimeState.UNKNOWN: 0.25
        }
        return noise_floors.get(regime, 0.25)
    
    def _calculate_position_size(self, signal: float, ctx: ChartContext, positions: Positions) -> float:
        """
        Calculate position size using Kelly criterion with adjustments
        Returns position size as fraction of equity (0 to 1)
        """
        if abs(signal) < self._get_noise_floor(ctx.regime):
            return 0.0
        
        # 1. Get Kelly estimate for regime
        kelly = self.kelly_estimates.get(ctx.regime, KellyEstimate()).kelly_fraction
        
        # 2. Apply signal strength (stronger signal = higher fraction of Kelly)
        signal_strength = min(1.0, abs(signal) / 2.0)  # Signal 2.0 = full Kelly
        adjusted_kelly = kelly * signal_strength
        
        # 3. Apply regime scalar
        regime_scalar = REGIME_SCALARS.get(ctx.regime, 0.5)
        sized = adjusted_kelly * regime_scalar
        
        # 4. Apply volatility targeting (inverse vol)
        if ctx.atr > 0:
            # Target vol of 1% per day (adjust as needed)
            target_vol = 0.01
            current_vol = ctx.atr / ctx.price if ctx.price > 0 else 0.01
            if current_vol > 0:
                vol_scalar = target_vol / current_vol
                sized *= vol_scalar
        
        # 5. Apply survival adjustments
        survival = self.state_store.load_survival_state()
        # Reduce size after losses
        if survival['daily_pnl'] < -0.02:  # Down 2% today
            sized *= 0.5
        if survival['weekly_pnl'] < -0.05:  # Down 5% this week
            sized *= 0.7
        
        # 6. Apply maximum position limit
        sized = min(sized, self.max_position_pct)
        
        # 7. Apply Kelly cap (never risk more than X% Kelly)
        sized = min(sized, self.kelly_cap)
        
        # 8. Apply minimum size if signal is strong enough
        if abs(signal) > 0.5 and sized < 0.01:
            sized = 0.01  # Minimum meaningful position
        
        # 9. Apply signal direction
        sized *= np.sign(signal) if signal != 0 else 0
        
        return sized
    
    def _generate_orders(self, target_size: float, ctx: ChartContext, positions: Positions) -> List[Order]:
        """
        Generate orders to reach target position from current position
        """
        current_pos = positions.get(ctx.symbol)
        current_quantity = current_pos.quantity if current_pos else 0.0
        
        # Calculate target quantity
        # For simplicity, assume we're trading with 100% equity (can be adjusted for leverage)
        equity = 100000.0  # This would come from portfolio/account info
        current_price = ctx.price
        
        if current_price <= 0:
            return []
        
        target_value = equity * target_size
        target_quantity = target_value / current_price
        
        # Calculate order quantity (difference)
        order_quantity = target_quantity - current_quantity
        
        # Skip if order is too small (dust)
        if abs(order_quantity) < current_price * 0.001:  # Less than 0.1% of price in value
            return []
        
        # Determine order type
        # Use market order for simplicity - in reality would use limit orders with slippage control
        order_type = "market"
        side = 1 if order_quantity > 0 else -1
        quantity = abs(order_quantity)
        
        # Create order
        order = Order(
            symbol=ctx.symbol,
            side=side,
            quantity=quantity,
            order_type=order_type,
            tag="entry" if abs(current_quantity) < 1e-10 else "adjust"
        )
        
        return [order]
    
    def _build_rationale(self, ctx: ChartContext, signal: float, size: float, orders: List[Order]) -> str:
        """Build human-readable rationale for decision"""
        parts = []
        
        parts.append(f"regime={ctx.regime.value}({ctx.regime_confidence:.2f})")
        parts.append(f"vol={ctx.vol_regime.value}")
        parts.append(f"signal={signal:.3f}")
        parts.append(f"size={size:.1%}")
        
        if ctx.active_patterns:
            pattern_strs = [f"{p.pattern_type.value}({p.direction})" for p in ctx.active_patterns[:2]]
            parts.append(f"patterns={','.join(pattern_strs)}")
        
        if ctx.sr_levels:
            # Find nearest S/R level
            current_price = ctx.price
            if ctx.sr_levels:
                nearest = min(ctx.sr_levels, key=lambda x: abs(x.price - current_price))
                dist_pct = abs(nearest.price - current_price) / current_price * 100
                parts.append(f"nearest_S/R={nearest.price:.2f}({dist_pct:.1f}%{'S' if nearest.is_support else 'R'})")
        
        parts.append(f"atr={ctx.atr:.4f}")
        parts.append(f"trend={ctx.trend_strength:.1f}")
        parts.append(f"rsi={ctx.rsi:.1f}")
        
        return " | ".join(parts)
    
    def _calculate_risk_metrics(self, positions: Positions, ctx: ChartContext) -> Dict[str, float]:
        """Calculate current risk metrics"""
        survival = self.state_store.load_survival_state()
        current_price = ctx.price
        current_pos = positions.get(ctx.symbol)
        
        metrics = {
            'regime': ctx.regime.value,
            'vol_regime': ctx.vol_regime.value,
            'atr': ctx.atr,
            'trend_strength': ctx.trend_strength,
            'rsi': ctx.rsi,
            'signal_threshold': self._get_noise_floor(ctx.regime),
            'kelly_estimate': self.kelly_estimates.get(ctx.regime, KellyEstimate()).kelly_fraction,
        }
        
        if current_pos and current_price > 0:
            position_value = abs(current_pos.quantity * current_price)
            equity = 100000.0  # Would come from portfolio
            metrics['position_pct'] = position_value / equity if equity > 0 else 0
            metrics['unrealized_pnl'] = current_pos.unrealized_pnl
        else:
            metrics['position_pct'] = 0.0
            metrics['unrealized_pnl'] = 0.0
        
        metrics.update(survival)
        
        return metrics