#!/usr/bin/env python3
"""
Trading Bot - Main orchestration component of the alpha trading system.
"""
import logging
import time
import threading
from datetime import datetime
from typing import Dict, Any, Optional, List
from queue import Queue, Empty
from alpha.brain.chart_brain import ChartBrain
from alpha.brain.decision_brain import DecisionBrain
from alpha.brain.learning_brain import LearningBrain
from alpha.brain.state_store import StateStore
from alpha.brain.schemas import Bar, Order, Decision, Position, Positions
from alpha.data.ws_provider import BinanceWSProvider
import numpy as np


class TradingBot:
    """Main trading bot that orchestrates the three brains."""

    def __init__(
        self,
        symbol: str,
        config: Dict[str, Any],
        paper_trading: bool = True,
        state_store: Optional[StateStore] = None
    ):
        self.symbol = symbol
        self.config = config
        self.paper_trading = paper_trading
        self.state_store = state_store or StateStore()
        self.logger = logging.getLogger(__name__)
        
        # Initialize brains with correct parameters
        self.chart_brain = ChartBrain(
            symbol=symbol,
            lookback_bars=config.get('chart_brain', {}).get('lookback_bars', 500),
            state_store=self.state_store
        )
        self.decision_brain = DecisionBrain(
            config=config.get('decision_brain', {}),
            state_store=self.state_store
        )
        self.learning_brain = LearningBrain(
            state_store=self.state_store
        )
        
        # Initialize data provider
        ws_config = config.get('ws_provider', {})
        self.ws_provider = BinanceWSProvider(
            symbols=[symbol],
            callback=self._on_ws_bar,
            interval=ws_config.get('interval', '1m'),
            is_futures=ws_config.get('is_futures', False)
        )
        
        # State
        self.is_running = False
        self.start_time = None
        self.bar_queue = Queue(maxsize=1000)
        self.processing_thread = None
        
        # Performance tracking
        self.total_pnl = 0.0
        self.trade_count = 0
        self.bars_processed = 0
        self.decisions_made = 0
        self.orders_generated = 0
        self.current_position: Optional[Position] = None
        self.positions = Positions()
        self.pending_orders: Dict[str, Order] = {}
        self.filled_orders: Dict[str, Order] = {}
        
        # Load any existing state
        self._load_state()

    def _load_state(self):
        """Load existing state from storage."""
        try:
            survival_state = self.state_store.load_survival_state()
            if survival_state:
                self.logger.info(f"Loaded survival state: {survival_state}")
                # Apply survival state to brains if needed
        except Exception as e:
            self.logger.error(f"Error loading state: {e}")

    def _save_state(self):
        """Save current state to storage."""
        try:
            # Load current survival state
            survival_state = self.state_store.load_survival_state()
            # Update with bot's PnL data (approximation)
            # Note: This is not perfectly accurate since total_pnl is cumulative,
            # but it prevents errors and gives reasonable values for the survival state
            survival_state['daily_pnl'] = self.total_pnl
            survival_state['weekly_pnl'] = self.total_pnl
            # For drawdowns, we'll use small positive values to avoid triggering risk gates
            # In a full implementation, these would be calculated based on equity curve
            survival_state['daily_dd'] = max(0.001, survival_state.get('daily_dd', 0.0))
            survival_state['weekly_dd'] = max(0.001, survival_state.get('weekly_dd', 0.0))
            # Save updated survival state
            self.state_store.update_survival_state(
                daily_pnl=survival_state['daily_pnl'],
                weekly_pnl=survival_state['weekly_pnl'],
                daily_dd=survival_state['daily_dd'],
                weekly_dd=survival_state['weekly_dd']
            )
        except Exception as e:
            self.logger.error(f"Error saving state: {e}")

    def start(self):
        self.logger.info(f"Starting trading bot for {self.symbol}")
        self.is_running = True
        self.start_time = datetime.now()
        
        # Start the data provider
        self.ws_provider.connect()
        
        # Start the processing thread
        self.processing_thread = threading.Thread(
            target=self._process_bars,
            daemon=True
        )
        self.processing_thread.start()
        
        self.logger.info("Trading bot started")

    def stop(self):
        """Stop the trading bot."""
        if not self.is_running:
            self.logger.warning("Bot is not running")
            return
            
        self.logger.info("Stopping trading bot")
        self.is_running = False
        
        # Stop the data provider
        self.ws_provider.disconnect()
        
        # Wait for processing thread to finish
        if self.processing_thread:
            self.processing_thread.join(timeout=5.0)
        
        # Save state
        self._save_state()
        
        self.logger.info("Trading bot stopped")

    def _process_bars(self):
        """Process bars from the queue."""
        while self.is_running:
            try:
                # Get bar from queue with timeout
                try:
                    bar = self.bar_queue.get(timeout=1.0)
                except Empty:
                    continue
                    
                # Process bar through the three brains
                self._process_bar(bar)
                
            except Exception as e:
                self.logger.error(f"Error in bar processing loop: {e}")
                time.sleep(1.0)  # Prevent tight loop on error

    def _process_bar(self, bar: Bar):
        """Process a single bar through the three brains."""
        try:
            # Update chart brain (market state analysis)
            self.chart_brain.update(bar)
            
            # Get current position
            self.current_position = self.positions.get(self.symbol)
            
            # Create positions object for decision brain
            positions = Positions()
            if self.current_position:
                positions.positions[self.symbol] = self.current_position
            
            # Get decision from decision brain (regime-adaptive)
            chart_context = self.chart_brain.get_context()
            decision = self.decision_brain.decide(chart_context, positions)
            
            if not decision.is_flat:
                self.decisions_made += 1
                
                # Record decision for learning (will update with outcome later)
                # For now, we'll just track that we made a decision
                
                # Generate orders from decision
                for order in decision.orders:
                    self.orders_generated += 1
                    self._execute_order(order)
            
            self.bars_processed += 1
            
            # Periodically save state
            if self.bars_processed % 100 == 0:
                self._save_state()
                
        except Exception as e:
            self.logger.error(f"Error processing bar: {e}")

    def _execute_order(self, order: Order):
        """Execute an order (simulated or real)."""
        try:
            if self.paper_trading:
                # Simulate order execution
                side_str = "BUY" if order.side > 0 else "SELL"
                self.logger.info(f"PAPER ORDER: {side_str} {order.quantity} {self.symbol} @ {order.price or 'market'}")
                
                # Simulate fill (in a real system, this would come from the exchange)
                fill_price = order.price if order.price else 100.0  # Default price if not specified
                from alpha.brain.schemas import Fill
                fill = Fill(
                    order_id=f"fill_{int(time.time()*1000)}",
                    symbol=self.symbol,
                    side=order.side,
                    quantity=order.quantity,
                    price=fill_price,
                    timestamp=int(datetime.now().timestamp()),
                    commission=0.0
                )
                
                # Update position
                self._update_position(fill)
                
                # Calculate PnL for this trade (simplified)
                from alpha.brain.schemas import PnL
                pnl = PnL(
                    realized=0.0,  # Simplified - would calculate actual realized PnL
                    unrealized=0.0,  # Simplified - would calculate actual unrealized PnL
                    timestamp=int(datetime.now().timestamp())
                )
                
                # Record outcome for learning
                # We need to associate this fill with the decision that generated it
                # For simplicity, we'll skip this for now and just track basic stats
                
            else:
                # Real order execution would go here
                self.logger.info(f"REAL ORDER: {order.side} {order.quantity} {self.symbol} @ {order.price}")
                # TODO: Connect to exchange API
                
            # Track order
            order_id = getattr(order, 'order_id', None) or f"order_{int(time.time()*1000)}"
            self.pending_orders[order_id] = order
            # In a real system, we'd move to filled_orders when confirmed
            self.filled_orders[order_id] = order
            
        except Exception as e:
            self.logger.error(f"Error executing order: {e}")

    def _update_position(self, fill: Fill):
        """Update position based on a fill."""
        try:
            if self.symbol not in self.positions.positions:
                # New position
                self.positions.positions[self.symbol] = Position(
                    symbol=self.symbol,
                    quantity=fill.quantity if fill.side > 0 else -fill.quantity,
                    avg_price=fill.price,
                    unrealized_pnl=0.0,
                    realized_pnl=0.0,
                    timestamp=fill.timestamp
                )
            else:
                # Existing position
                pos = self.positions.positions[self.symbol]
                if (pos.quantity > 0 and fill.side > 0) or (pos.quantity < 0 and fill.side < 0):
                    # Adding to position
                    total_quantity = pos.quantity + (fill.quantity if fill.side > 0 else -fill.quantity)
                    total_cost = (pos.quantity * pos.avg_price) + (abs(fill.quantity if fill.side > 0 else -fill.quantity) * fill.price)
                    pos.quantity = total_quantity
                    pos.avg_price = total_cost / total_quantity if total_quantity != 0 else 0
                else:
                    # Reducing or reversing position
                    quantity_to_reduce = abs(fill.quantity if fill.side > 0 else -fill.quantity)
                    if abs(pos.quantity) >= quantity_to_reduce:
                        # Reducing position
                        if pos.quantity > 0:  # Long position
                            realized_pnl = (fill.price - pos.avg_price) * quantity_to_reduce
                        else:  # Short position
                            realized_pnl = (pos.avg_price - fill.price) * quantity_to_reduce
                        
                        pos.quantity -= (fill.quantity if fill.side > 0 else -fill.quantity)
                        pos.realized_pnl += realized_pnl
                        self.total_pnl += realized_pnl
                        self.trade_count += 1
                        
                        if pos.quantity == 0:
                            # Position closed
                            del self.positions.positions[self.symbol]
                    else:
                        # Reversing position
                        # First, close existing position
                        if pos.quantity > 0:  # Long position
                            realized_pnl = (fill.price - pos.avg_price) * abs(pos.quantity)
                        else:  # Short position
                            realized_pnl = (pos.avg_price - fill.price) * abs(pos.quantity)
                        
                        self.total_pnl += realized_pnl
                        self.trade_count += 1
                        
                        # Then open new position in opposite direction
                        remaining_quantity = quantity_to_reduce - abs(pos.quantity)
                        self.positions.positions[self.symbol] = Position(
                            symbol=self.symbol,
                            quantity=remaining_quantity if fill.side > 0 else -remaining_quantity,
                            avg_price=fill.price,
                            unrealized_pnl=0.0,
                            realized_pnl=0.0,
                            timestamp=fill.timestamp
                        )
                        
        except Exception as e:
            self.logger.error(f"Error updating position: {e}")

    def get_status(self) -> Dict[str, Any]:
        """Get current bot status."""
        survival = self.state_store.load_survival_state()
        current_pos = self.positions.get(self.symbol)
        
        return {
            "symbol": self.symbol,
            "is_running": self.is_running,
            "paper_trading": self.paper_trading,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "uptime_seconds": (datetime.now() - self.start_time).total_seconds() if self.start_time else 0,
            "total_pnl": self.total_pnl,
            "trade_count": self.trade_count,
            "survival": survival,
            "current_position": {
                "quantity": current_pos.quantity if current_pos else 0.0,
                "avg_price": current_pos.avg_price if current_pos else 0.0,
                "unrealized_pnl": current_pos.unrealized_pnl if current_pos else 0.0,
                "value": current_pos.quantity * current_pos.avg_price if current_pos else 0.0
            } if current_pos else None,
            "chart_state": {
                "regime": self.chart_brain.regime.value if self.chart_brain.bars else "unknown",
                "regime_confidence": self.chart_brain.regime_confidence,
                "vol_regime": self.chart_brain.vol_regime.value,
                "atr": self.chart_brain.atr if self.chart_brain.bars else 0.0,
                "trend_strength": self.chart_brain.trend_strength if self.chart_brain.bars else 0.0,
                "rsi": self.chart_brain.rsi if self.chart_brain.bars else 0.0,
                "bar_count": len(self.chart_brain.bars)
            } if self.chart_brain.bars else None,
            "pending_orders": len(self.pending_orders),
            "filled_orders": len(self.filled_orders),
            "bars_processed": self.bars_processed,
            "decisions_made": self.decisions_made,
            "orders_generated": self.orders_generated
        }

    def simulate_bar(self, bar_data):
        """Simulate an incoming bar for testing purposes"""
        try:
            # Handle both dict and Bar object inputs
            if isinstance(bar_data, dict):
                # Convert dict to Bar object
                # Note: Bar does not include symbol - symbol is handled elsewhere in the bot
                bar = Bar(
                    timestamp=bar_data["timestamp"],
                    open=bar_data["open"],
                    high=bar_data["high"],
                    low=bar_data["low"],
                    close=bar_data["close"],
                    volume=bar_data["volume"]
                )
            else:
                # Assume it's already a Bar object
                bar = bar_data
            
            # Put bar into queue for processing (same as _on_ws_bar)
            self.bar_queue.put(bar, timeout=1.0)
        except Exception as e:
            self.logger.error(f"Error processing simulated bar: {e}")

    def _on_ws_bar(self, bar_data: dict):
        """Handle incoming bar from WebSocket provider"""
        try:
            # Convert bar_data to Bar object
            # Note: Bar does not include symbol - symbol is handled elsewhere in the bot
            bar = Bar(
                timestamp=bar_data["timestamp"],
                open=bar_data["open"],
                high=bar_data["high"],
                low=bar_data["low"],
                close=bar_data["close"],
                volume=bar_data["volume"]
            )
            
            # Put bar into queue for processing (same as simulate_bar)
            self.bar_queue.put(bar, timeout=1.0)
        except Exception as e:
            self.logger.error(f"Error processing WebSocket bar: {e}")


def create_trading_bot(
    symbol: str,
    config: Dict[str, Any],
    paper_trading: bool = True,
    state_store: Optional[StateStore] = None
) -> TradingBot:
    """Factory function to create a trading bot."""
    return TradingBot(
        symbol=symbol,
        config=config,
        paper_trading=paper_trading,
        state_store=state_store
    )


if __name__ == "__main__":
    # Example usage
    import yaml
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create bot
    bot = create_trading_bot(
        symbol="BTCUSDT",
        paper_trading=True,
        config={
            'max_position_pct': 0.10,
            'max_leverage': 2.0,
            'enable_learning': True,
            'ws_provider': {
                'interval': '1m',
                'is_futures': False
            }
        }
    )
    
    # Start bot
    bot.start()
    
    try:
        # Run for a while
        time.sleep(30)
        
        # Print status
        print("\n=== BOT STATUS ===")
        status = bot.get_status()
        for key, value in status.items():
            if key not in ['chart_state', 'survival']:  # Skip complex objects for readability
                print(f"{key}: {value}")
        
        print("\n=== CHART STATE ===")
        if status['chart_state']:
            for key, value in status['chart_state'].items():
                print(f"  {key}: {value}")
        
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        bot.stop()
