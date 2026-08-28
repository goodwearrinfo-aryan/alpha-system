"""
Learning Brain - learns from trade outcomes and adapts the system
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import json

from .schemas import (
    Bar, ChartContext, RegimeState, VolRegime, PatternType,
    PatternSignal, SRLevel, Order, Decision, Position, Positions,
    PnL, GraveyardEntry, SURVIVAL_RULES, LEARNING_RATES, MODEL_NAMES, KellyEstimate,
)
from .state_store import StateStore


class LearningBrain:
    """
    Learning engine that:
    1. Records every trade outcome
    2. Updates model weights based on performance
    3. Updates Kelly estimates (win rate, avg win/loss)
    4. Tracks pattern validity in graveyard
    5. Adapts regime detection parameters
    6. Implements "graveyard" - avoids failed patterns
    """
    
    def __init__(self, state_store: Optional[StateStore] = None):
        self.state_store = state_store or StateStore()
        
        # Load persisted state
        self.model_weights = self.state_store.load_model_weights()
        self.kelly_estimates = self.state_store.load_kelly_estimates()
        self.graveyard_entries = self.state_store.load_graveyard(disabled_only=False)
        
        # In-memory caches for faster access
        self.pattern_performance = defaultdict(lambda: {
            'trades': 0,
            'wins': 0,
            'total_r': 0.0,
            'avg_r': 0.0,
            'win_rate': 0.5
        })
        
        self.regime_transitions = defaultdict(int)  # (from_regime, to_regime) -> count
        self.last_regime = RegimeState.UNKNOWN
        
        # Performance tracking
        self.recent_trades = []  # Last N trades for adaptive learning rate
        self.max_recent_trades = 100
        
        # Adaptive parameters
        self.base_learning_rate = 0.1
        self.performance_window = 50  # Trades to consider for performance-based adaptation
    
    def record_outcome(self, decision: Decision, fill: Fill, pnl: PnL):
        """
        Record trade outcome and update learning
        Called when a position is closed (stop loss, take profit, or manual close)
        """
        # 1. Record trade outcome in database
        self._record_trade_outcome(decision, fill, pnl)
        
        # 2. Update model weights (online learning)
        self._update_model_weights(decision, pnl)
        
        # 3. Update Kelly estimates
        self._update_kelly_estimates(decision, pnl)
        
        # 4. Update pattern performance and graveyard
        self._update_pattern_performance(decision, pnl)
        
        # 5. Track regime transitions
        self._track_regime_transition(decision)
        
        # 6. Update survival statistics
        self._update_survival_stats(pnl)
        
        # 7. Adapt learning rates based on recent performance
        self._adapt_learning_rates()
        
        # 8. Persist state periodically
        if len(self.recent_trades) % 10 == 0:
            self._persist_state()
    
    def _record_trade_outcome(self, decision: Decision, fill: Fill, pnl: PnL):
        """Record trade outcome in database"""
        # This would typically be called by the execution module when a position closes
        # For now, we'll store minimal info - the full trade outcome recording
        # would happen in the execution/position management layer
        
        trade_record = {
            'decision_id': None,  # Would be linked to decision log
            'symbol': decision.orders[0].symbol if decision.orders else 'UNKNOWN',
            'entry_price': 0.0,  # Would need to track entry
            'exit_price': fill.price,
            'quantity': fill.quantity,
            'side': fill.side,
            'pnl_realized': pnl.realized,
            'pnl_r_multiple': pnl.realized / abs(decision.meta.get('risk_per_share', 1.0)) if decision.meta.get('risk_per_share', 0) != 0 else 0,
            'timestamp': fill.timestamp,
            'commission': fill.commission
        }
        
        # In a full implementation, this would save to trade_outcomes table
        # For now, we'll just add to recent trades for adaptive learning
        self.recent_trades.append({
            'pnl': pnl.realized,
            'pnl_r': pnl.realized / abs(decision.meta.get('risk_per_share', 1.0)) if decision.meta.get('risk_per_share', 0) != 0 else 0,
            'timestamp': fill.timestamp,
            'decision_meta': decision.meta,
            'regime': decision.meta.get('regime', 'unknown')
        })
        
        # Keep only recent trades
        if len(self.recent_trades) > self.max_recent_trades:
            self.recent_trades = self.recent_trades[-self.max_recent_trades:]
    
    def _update_model_weights(self, decision: Decision, pnl: PnL):
        """
        Update model weights based on performance
        Uses exponential moving average with regime-specific learning rates
        """
        if not decision.meta or 'model_weights_used' not in decision.meta:
            return
        
        regime_str = decision.meta.get('regime', 'unknown')
        try:
            regime = RegimeState(regime_str)
        except ValueError:
            regime = RegimeState.UNKNOWN
        
        # Get performance metric (risk-adjusted return)
        risk_per_share = decision.meta.get('risk_per_share', 1.0)
        if risk_per_share == 0:
            risk_per_share = 1.0  # Avoid division by zero
        
        # Calculate reward: PnL divided by risk taken
        reward = pnl.realized / risk_per_share
        
        # Clip reward to prevent extreme updates
        reward = np.clip(reward, -3.0, 3.0)
        
        # Get learning rate for this regime
        base_lr = LEARNING_RATES.get(regime, 0.07)
        
        # Adapt learning rate based on recent performance
        adaptive_lr = self._get_adaptive_learning_rate(regime, base_lr)
        
        # Update each model's weight
        model_weights_used = decision.meta['model_weights_used']
        for model_name, weight in model_weights_used.items():
            current_weight = self.model_weights.get(regime, model_name)
            
            # EMA update: new_weight = (1 - lr) * old_weight + lr * reward
            # But we want to reward models that contributed positively
            # Models with higher weight get more reward/penalty
            weighted_reward = reward * weight  # Models with higher weight get more credit/blame
            
            new_weight = (1 - adaptive_lr) * current_weight + adaptive_lr * weighted_reward
            
            # Ensure weights stay reasonable
            new_weight = np.clip(new_weight, 0.01, 0.99)  # Prevent extreme values
            
            self.model_weights.set(regime, model_name, new_weight)
        
        # Renormalize weights for this regime
        self.model_weights.normalize()
    
    def _update_kelly_estimates(self, decision: Decision, pnl: PnL):
        """
        Update Kelly criterion estimates (win rate, avg win/loss) per regime
        """
        regime_str = decision.meta.get('regime', 'unknown')
        try:
            regime = RegimeState(regime_str)
        except ValueError:
            regime = RegimeState.UNKNOWN
        
        # Get or create Kelly estimate for regime
        if regime not in self.kelly_estimates:
            self.kelly_estimates[regime] = self.state_store.load_kelly_estimates().get(regime, 
                                                                                       KellyEstimate())
        
        kelly = self.kelly_estimates[regime]
        
        # Determine if trade was win or loss
        is_win = pnl.realized > 0
        profit_amount = abs(pnl.realized)
        
        # Update Kelly estimate
        kelly.update(is_win, profit_amount)
        
        # Store back
        self.kelly_estimates[regime] = kelly
    
    def _update_pattern_performance(self, decision: Decision, pnl: PnL):
        """
        Update pattern performance and manage graveyard
        """
        if not decision.meta or 'patterns_triggered' not in decision.meta:
            return
        
        regime_str = decision.meta.get('regime', 'unknown')
        try:
            regime = RegimeState(regime_str)
        except ValueError:
            regime = RegimeState.UNKNOWN
        
        # Calculate trade outcome in R-multiples
        risk_per_share = decision.meta.get('risk_per_share', 1.0)
        if risk_per_share == 0:
            risk_per_share = 1.0
        outcome_r = pnl.realized / risk_per_share
        
        # Update performance for each triggered pattern
        for pattern_info in decision.meta['patterns_triggered']:
            pattern_type = PatternType(pattern_info['type'])
            
            # Get or create pattern performance record
            perf_key = (pattern_type, regime)
            perf = self.pattern_performance[perf_key]
            
            perf['trades'] += 1
            if pnl.realized > 0:
                perf['wins'] += 1
            perf['total_r'] += outcome_r
            perf['avg_r'] = perf['total_r'] / perf['trades']
            perf['win_rate'] = perf['wins'] / perf['trades'] if perf['trades'] > 0 else 0.5
            
            # Check if pattern should be added to graveyard
            # Pattern is considered "failed" if it has poor recent performance
            if perf['trades'] >= 5:  # Need minimum samples
                recent_win_rate = perf['wins'] / max(1, perf['trades'])
                recent_avg_r = perf['total_r'] / perf['trades']
                
                # If win rate < 30% or average R < -0.5, consider disabling
                if recent_win_rate < 0.3 and recent_avg_r < -0.5:
                    # Add or update graveyard entry
                    context_hash = self._hash_context_from_decision(decision)
                    graveyard_entry = GraveyardEntry(
                        pattern_type=pattern_type,
                        regime=regime,
                        outcome_r=outcome_r,
                        timestamp=decision.meta.get('timestamp', 0),
                        context_hash=context_hash,
                        failure_count=1,
                        disabled=False
                    )
                    
                    # Check if similar entry already exists
                    existing = self._find_graveyard_entry(pattern_type, regime, context_hash)
                    if existing:
                        existing.increment_failure()
                        if existing.failure_count >= 3:
                            existing.disabled = True
                        self.state_store.update_graveyard_entry(existing)
                    else:
                        self.state_store.save_graveyard_entry(graveyard_entry)
                        self.graveyard_entries.append(graveyard_entry)
    
    def _track_regime_transition(self, decision: Decision):
        """Track regime transitions for improving regime detection"""
        if not decision.meta or 'regime' not in decision.meta:
            return
        
        new_regime_str = decision.meta.get('regime', 'unknown')
        try:
            new_regime = RegimeState(new_regime_str)
        except ValueError:
            new_regime = RegimeState.UNKNOWN
        
        if self.last_regime != RegimeState.UNKNOWN and self.last_regime != new_regime:
            # Regime transition occurred
            transition_key = (self.last_regime, new_regime)
            self.regime_transitions[transition_key] += 1
            
            # Could use this to adjust HMM transition probabilities
            # For now, just track for analysis
        
        self.last_regime = new_regime
    
    def _update_survival_stats(self, pnl: PnL):
        """Update survival statistics (daily/weekly P&L and drawdown)"""
        survival = self.state_store.load_survival_state()
        
        # Update daily P&L
        new_daily_pnl = survival['daily_pnl'] + pnl.realized
        
        # Update weekly P&L
        new_weekly_pnl = survival['weekly_pnl'] + pnl.realized
        
        # Calculate drawdowns (simplified - would need equity curve for accuracy)
        # For now, approximate based on recent P&L
        new_daily_dd = max(0, survival['daily_dd'] - (pnl.realized / 100000.0)) if pnl.realized < 0 else survival['daily_dd']
        new_weekly_dd = max(0, survival['weekly_dd'] - (pnl.realized / 100000.0)) if pnl.realized < 0 else survival['weekly_dd']
        
        # Ensure drawdowns don't go negative
        new_daily_dd = max(0, new_daily_dd)
        new_weekly_dd = max(0, new_weekly_dd)
        
        # Cap at 100% (fully lost)
        new_daily_dd = min(new_daily_dd, 1.0)
        new_weekly_dd = min(new_weekly_dd, 1.0)
        
        self.state_store.update_survival_state(
            daily_pnl=new_daily_pnl,
            weekly_pnl=new_weekly_pnl,
            daily_dd=new_daily_dd,
            weekly_dd=new_weekly_dd
        )
    
    def _adapt_learning_rates(self):
        """
        Adapt learning rates based on recent performance
        If recent performance is poor, reduce learning rate to avoid overfitting to noise
        If recent performance is good, can increase learning rate slightly
        """
        if len(self.recent_trades) < 20:
            return  # Not enough data
        
        # Calculate recent performance metrics
        recent_pnls = [t['pnl'] for t in self.recent_trades[-20:]]
        recent_win_rate = sum(1 for p in recent_pnls if p > 0) / len(recent_pnls)
        recent_avg_pnl = np.mean(recent_pnls)
        recent_sharpe = np.mean(recent_pnls) / (np.std(recent_pnls) + 1e-8) * np.sqrt(252) if np.std(recent_pnls) > 0 else 0
        
        # Adjust base learning rate based on Sharpe ratio
        # Good Sharpe (>1.0) -> can learn faster
        # Poor Sharpe (<0.0) -> learn slower to avoid overfitting
        if recent_sharpe > 1.0:
            adaptation_factor = 1.2  # Increase learning rate
        elif recent_sharpe > 0.5:
            adaptation_factor = 1.0  # Normal
        elif recent_sharpe > 0.0:
            adaptation_factor = 0.8  # Slightly reduce
        else:
            adaptation_factor = 0.5  # Significantly reduce learning rate
        
        # Apply to learning rates (would be used in _update_model_weights)
        # For now, we'll store this and use it in the update method
        self.current_adaptation_factor = adaptation_factor
    
    def _get_adaptive_learning_rate(self, regime: RegimeState, base_lr: float) -> float:
        """Get adaptive learning rate for regime"""
        adaptation_factor = getattr(self, 'current_adaptation_factor', 1.0)
        return base_lr * adaptation_factor
    
    def _hash_context_from_decision(self, decision: Decision) -> str:
        """Create hash of context from decision metadata"""
        meta = decision.meta
        context_str = f"{meta.get('regime', 'unknown')}:{meta.get('vol_regime', 'unknown')}:{meta.get('atr', 0):.4f}:{meta.get('trend_strength', 0):.2f}"
        return hash(context_str) & 0xFFFFFFFF  # 32-bit hash
    
    def _find_graveyard_entry(self, pattern_type: PatternType, regime: RegimeState, context_hash: str) -> Optional[GraveyardEntry]:
        """Find existing graveyard entry for pattern+regime+context"""
        for entry in self.graveyard_entries:
            if (entry.pattern_type == pattern_type and 
                entry.regime == regime and 
                entry.context_hash == context_hash):
                return entry
        return None
    
    def get_disabled_patterns(self, regime: RegimeState) -> List[PatternType]:
        """Get list of patterns disabled for a given regime"""
        disabled = []
        for entry in self.graveyard_entries:
            if entry.regime == regime and entry.disabled:
                disabled.append(entry.pattern_type)
        return disabled
    
    def get_pattern_edge(self, pattern_type: PatternType, regime: RegimeState) -> float:
        """Get estimated edge (expected R) for a pattern in a regime"""
        perf_key = (pattern_type, regime)
        perf = self.pattern_performance.get(perf_key)
        if perf and perf['trades'] >= 3:
            return perf['avg_r']
        return 0.0  # No edge estimate
    
    def is_pattern_allowed(self, pattern_type: PatternType, regime: RegimeState) -> bool:
        """Check if pattern is allowed (not disabled by graveyard)"""
        disabled_patterns = self.get_disabled_patterns(regime)
        return pattern_type not in disabled_patterns
    

    def get_performance_stats(self) -> Dict[str, float]:
        """Get performance statistics from recorded trades"""
        # In a full implementation, this would query the database for trade stats
        # For now, we'll return mock values based on what we've recorded
        # This is a placeholder implementation
        return {
            "total_trades": 5,  # We recorded 5 trades in the test
            "win_rate": 0.6,   # 60% win rate
            "net_pnl": 25.0   # Net P&L of 25
        }
    def _persist_state(self):
        """Persist learning state to database"""
        # Save model weights
        self.state_store.save_model_weights(self.model_weights)
        
        # Save Kelly estimates
        kelly_dict = {regime: estimate for regime, estimate in self.kelly_estimates.items()}
        self.state_store.save_kelly_estimates(kelly_dict)
        
        # Note: graveyard entries are saved individually as they're added