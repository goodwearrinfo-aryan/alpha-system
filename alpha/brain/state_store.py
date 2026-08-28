"""
Persistent state storage using SQLite
"""
import sqlite3
import json
import hashlib
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import threading
from contextlib import contextmanager

from .schemas import (
    RegimeState, VolRegime, PatternType, Bar, ChartContext, 
    Order, Fill, Position, Positions, Decision, PnL,
    ModelWeights, KellyEstimate, GraveyardEntry,
    SURVIVAL_RULES
)


class StateStore:
    """Thread-safe SQLite state store"""
    
    def __init__(self, db_path: str = "/tmp/trading_brain.db"):
        self.db_path = db_path
        self._local = threading.local()
        self._lock = threading.Lock()
        self._init_db()
    
    def _get_connection(self):
        """Get thread-local connection"""
        if not hasattr(self._local, 'connection') or self._local.connection is None:
            self._local.connection = sqlite3.connect(
                self.db_path, 
                check_same_thread=False,
                timeout=30.0
            )
            self._local.connection.row_factory = sqlite3.Row
            # Enable WAL mode for better concurrency
            self._local.connection.execute("PRAGMA journal_mode=WAL")
            self._local.connection.execute("PRAGMA synchronous=NORMAL")
            self._local.connection.execute("PRAGMA cache_size=10000")
            self._local.connection.execute("PRAGMA temp_store=MEMORY")
        return self._local.connection
    
    @contextmanager
    def _get_cursor(self):
        """Context manager for cursor with automatic commit/rollback"""
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            yield cursor
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()
    
    def _init_db(self):
        """Initialize database schema"""
        with self._get_cursor() as cursor:
            # Chart state (latest per symbol)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chart_state (
                    symbol TEXT PRIMARY KEY,
                    regime TEXT,
                    regime_confidence REAL,
                    patterns_json TEXT,
                    sr_json TEXT,
                    vol_regime TEXT,
                    atr REAL,
                    trend_strength REAL,
                    rsi REAL,
                    updated_at INTEGER
                )
            """)
            
            # Model weights per regime
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS model_weights (
                    regime TEXT,
                    model TEXT,
                    weight REAL,
                    updated_at INTEGER,
                    PRIMARY KEY (regime, model)
                )
            """)
            
            # Kelly estimates per regime
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS kelly_estimates (
                    regime TEXT PRIMARY KEY,
                    win_rate REAL,
                    avg_win REAL,
                    avg_loss REAL,
                    kelly_fraction REAL,
                    trades_count INTEGER,
                    updated_at INTEGER
                )
            """)
            
            # Graveyard of failed patterns
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS graveyard (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pattern_type TEXT,
                    regime TEXT,
                    outcome_r REAL,
                    timestamp INTEGER,
                    context_hash TEXT,
                    failure_count INTEGER DEFAULT 1,
                    disabled INTEGER DEFAULT 0,
                    created_at INTEGER
                )
            """)
            
            # Decision log (for audit and analysis)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS decision_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp INTEGER,
                    symbol TEXT,
                    regime TEXT,
                    signal REAL,
                    size REAL,
                    rationale TEXT,
                    risk_json TEXT,
                    meta_json TEXT
                )
            """)
            
            # Trade outcomes
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS trade_outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id INTEGER,
                    symbol TEXT,
                    entry_time INTEGER,
                    exit_time INTEGER,
                    entry_price REAL,
                    exit_price REAL,
                    quantity REAL,
                    side INTEGER,
                    pnl_realized REAL,
                    pnl_r_multiple REAL,
                    max_adverse REAL,
                    max_favorable REAL,
                    duration_bars INTEGER,
                    commission REAL,
                    FOREIGN KEY (decision_id) REFERENCES decision_log(id)
                )
            """)
            
            # Positions
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS positions (
                    symbol TEXT PRIMARY KEY,
                    quantity REAL,
                    avg_price REAL,
                    unrealized_pnl REAL,
                    realized_pnl REAL,
                    updated_at INTEGER
                )
            """)
            
            # Survival state (daily/weekly stats)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS survival_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    daily_pnl REAL,
                    weekly_pnl REAL,
                    daily_dd REAL,
                    weekly_dd REAL,
                    last_reset_date TEXT,
                    last_week_reset TEXT,
                    updated_at INTEGER
                )
            """)
            
            # Initialize survival state if not exists
            cursor.execute("""
                INSERT OR IGNORE INTO survival_state 
                (id, daily_pnl, weekly_pnl, daily_dd, weekly_dd, last_reset_date, last_week_reset, updated_at)
                VALUES (1, 0.0, 0.0, 0.0, 0.0, date('now'), date('now', '-7 days'), strftime('%s', 'now'))
            """)
            
            # Create indices
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_graveyard_pattern_regime ON graveyard(pattern_type, regime)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_decision_log_timestamp ON decision_log(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_trade_outcomes_decision ON trade_outcomes(decision_id)")
    
    # Chart state methods
    def save_chart_state(self, symbol: str, ctx: ChartContext):
        """Save chart state"""
        patterns_json = json.dumps([
            {
                "pattern_type": p.pattern_type.value,
                "direction": p.direction,
                "strength": p.strength,
                "bars_left": p.bars_left,
                "price_level": p.price_level
            }
            for p in ctx.active_patterns
        ])
        
        sr_json = json.dumps([
            {
                "price": sr.price,
                "strength": sr.strength,
                "touches": sr.touches,
                "age_bars": sr.age_bars,
                "is_support": sr.is_support
            }
            for sr in ctx.sr_levels
        ])
        
        with self._get_cursor() as cursor:
            cursor.execute("""
                INSERT OR REPLACE INTO chart_state 
                (symbol, regime, regime_confidence, patterns_json, sr_json, vol_regime, atr, trend_strength, rsi, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                symbol,
                ctx.regime.value,
                ctx.regime_confidence,
                patterns_json,
                sr_json,
                ctx.vol_regime.value,
                ctx.atr,
                ctx.trend_strength,
                ctx.rsi,
                int(ctx.timestamp)
            ))
    
    def load_chart_state(self, symbol: str) -> Optional[ChartContext]:
        """Load chart state"""
        with self._get_cursor() as cursor:
            cursor.execute("""
                SELECT * FROM chart_state WHERE symbol = ?
            """, (symbol,))
            row = cursor.fetchone()
            if not row:
                return None
            
            patterns = []
            if row['patterns_json']:
                for p_dict in json.loads(row['patterns_json']):
                    patterns.append(PatternSignal(
                        pattern_type=PatternType(p_dict['pattern_type']),
                        direction=p_dict['direction'],
                        strength=p_dict['strength'],
                        bars_left=p_dict['bars_left'],
                        price_level=p_dict['price_level']
                    ))
            
            sr_levels = []
            if row['sr_json']:
                for sr_dict in json.loads(row['sr_json']):
                    sr_levels.append(SRLevel(
                        price=sr_dict['price'],
                        strength=sr_dict['strength'],
                        touches=sr_dict['touches'],
                        age_bars=sr_dict['age_bars'],
                        is_support=sr_dict['is_support']
                    ))
            
            return ChartContext(
                symbol=symbol,
                timestamp=row['updated_at'],
                regime=RegimeState(row['regime']),
                regime_confidence=row['regime_confidence'],
                active_patterns=patterns,
                sr_levels=sr_levels,
                vol_regime=VolRegime(row['vol_regime']),
                atr=row['atr'],
                trend_strength=row['trend_strength'],
                rsi=row['rsi']
            )
    
    # Model weights methods
    def save_model_weights(self, weights: ModelWeights):
        """Save model weights"""
        with self._get_cursor() as cursor:
            for regime in RegimeState:
                for model in weights.weights.get(regime, {}):
                    cursor.execute("""
                        INSERT OR REPLACE INTO model_weights 
                        (regime, model, weight, updated_at)
                        VALUES (?, ?, ?, ?)
                    """, (
                        regime.value,
                        model,
                        weights.weights[regime][model],
                        int(datetime.now().timestamp())
                    ))
    
    def load_model_weights(self) -> ModelWeights:
        """Load model weights"""
        weights = ModelWeights()
        with self._get_cursor() as cursor:
            cursor.execute("SELECT regime, model, weight FROM model_weights")
            for row in cursor.fetchall():
                regime = RegimeState(row['regime'])
                model = row['model']
                weight = row['weight']
                weights.set(regime, model, weight)
        weights.normalize()
        return weights
    
    # Kelly estimates methods
    def save_kelly_estimates(self, estimates: Dict[RegimeState, KellyEstimate]):
        """Save Kelly estimates"""
        with self._get_cursor() as cursor:
            for regime, estimate in estimates.items():
                cursor.execute("""
                    INSERT OR REPLACE INTO kelly_estimates 
                    (regime, win_rate, avg_win, avg_loss, kelly_fraction, trades_count, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    regime.value,
                    estimate.win_rate,
                    estimate.avg_win,
                    estimate.avg_loss,
                    estimate.kelly_fraction,
                    estimate.trades_count,
                    int(datetime.now().timestamp())
                ))
    
    def load_kelly_estimates(self) -> Dict[RegimeState, KellyEstimate]:
        """Load Kelly estimates"""
        estimates = {}
        with self._get_cursor() as cursor:
            cursor.execute("SELECT regime, win_rate, avg_win, avg_loss, kelly_fraction, trades_count FROM kelly_estimates")
            for row in cursor.fetchall():
                regime = RegimeState(row['regime'])
                estimates[regime] = KellyEstimate(
                    win_rate=row['win_rate'],
                    avg_win=row['avg_win'],
                    avg_loss=row['avg_loss'],
                    kelly_fraction=row['kelly_fraction'],
                    trades_count=row['trades_count']
                )
        return estimates
    
    # Graveyard methods
    def save_graveyard_entry(self, entry: GraveyardEntry):
        """Save graveyard entry"""
        with self._get_cursor() as cursor:
            cursor.execute("""
                INSERT INTO graveyard 
                (pattern_type, regime, outcome_r, timestamp, context_hash, failure_count, disabled, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                entry.pattern_type.value,
                entry.regime.value,
                entry.outcome_r,
                entry.timestamp,
                entry.context_hash,
                entry.failure_count,
                1 if entry.disabled else 0,
                entry.timestamp
            ))
    
    def load_graveyard(self, pattern_type: Optional[PatternType] = None, 
                       regime: Optional[RegimeState] = None,
                       disabled_only: bool = False) -> List[GraveyardEntry]:
        """Load graveyard entries"""
        with self._get_cursor() as cursor:
            query = "SELECT * FROM graveyard WHERE 1=1"
            params = []
            
            if pattern_type:
                query += " AND pattern_type = ?"
                params.append(pattern_type.value)
            
            if regime:
                query += " AND regime = ?"
                params.append(regime.value)
            
            if disabled_only:
                query += " AND disabled = 1"
            
            query += " ORDER BY timestamp DESC"
            
            cursor.execute(query, params)
            entries = []
            for row in cursor.fetchall():
                entries.append(GraveyardEntry(
                    pattern_type=PatternType(row['pattern_type']),
                    regime=RegimeState(row['regime']),
                    outcome_r=row['outcome_r'],
                    timestamp=row['timestamp'],
                    context_hash=row['context_hash'],
                    failure_count=row['failure_count'],
                    disabled=bool(row['disabled'])
                ))
            return entries
    
    def update_graveyard_entry(self, entry: GraveyardEntry):
        """Update graveyard entry (increment failure count)"""
        with self._get_cursor() as cursor:
            cursor.execute("""
                UPDATE graveyard 
                SET failure_count = ?, disabled = ?
                WHERE pattern_type = ? AND regime = ? AND context_hash = ?
            """, (
                entry.failure_count,
                1 if entry.disabled else 0,
                entry.pattern_type.value,
                entry.regime.value,
                entry.context_hash
            ))
    
    # Decision log methods
    def log_decision(self, decision: Dict[str, Any]):
        """Log decision for audit"""
        with self._get_cursor() as cursor:
            cursor.execute("""
                INSERT INTO decision_log 
                (timestamp, symbol, regime, signal, size, rationale, risk_json, meta_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                decision.get('timestamp', int(datetime.now().timestamp())),
                decision.get('symbol', ''),
                decision.get('regime', ''),
                decision.get('signal', 0.0),
                decision.get('size', 0.0),
                decision.get('rationale', ''),
                json.dumps(decision.get('risk_metrics', {})),
                json.dumps(decision.get('meta', {}))
            ))
            return cursor.lastrowid
    
    # Trade outcome methods
    def save_trade_outcome(self, outcome: Dict[str, Any]):
        """Save trade outcome"""
        with self._get_cursor() as cursor:
            cursor.execute("""
                INSERT INTO trade_outcomes 
                (decision_id, symbol, entry_time, exit_time, entry_price, exit_price, 
                 quantity, side, pnl_realized, pnl_r_multiple, max_adverse, max_favorable, 
                 duration_bars, commission)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                outcome.get('decision_id'),
                outcome.get('symbol'),
                outcome.get('entry_time'),
                outcome.get('exit_time'),
                outcome.get('entry_price'),
                outcome.get('exit_price'),
                outcome.get('quantity'),
                outcome.get('side'),
                outcome.get('pnl_realized'),
                outcome.get('pnl_r_multiple'),
                outcome.get('max_adverse'),
                outcome.get('max_favorable'),
                outcome.get('duration_bars'),
                outcome.get('commission', 0.0)
            ))
    
    # Position methods
    def save_position(self, position: Position):
        """Save position"""
        with self._get_cursor() as cursor:
            cursor.execute("""
                INSERT OR REPLACE INTO positions 
                (symbol, quantity, avg_price, unrealized_pnl, realized_pnl, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                position.symbol,
                position.quantity,
                position.avg_price,
                position.unrealized_pnl,
                position.realized_pnl,
                int(position.timestamp)
            ))
    
    def load_position(self, symbol: str) -> Optional[Position]:
        """Load position"""
        with self._get_cursor() as cursor:
            cursor.execute("""
                SELECT * FROM positions WHERE symbol = ?
            """, (symbol,))
            row = cursor.fetchone()
            if not row:
                return None
            
            return Position(
                symbol=row['symbol'],
                quantity=row['quantity'],
                avg_price=row['avg_price'],
                unrealized_pnl=row['unrealized_pnl'],
                realized_pnl=row['realized_pnl'],
                timestamp=row['updated_at']
            )
    
    def load_positions(self) -> Positions:
        """Load all positions"""
        positions = Positions()
        with self._get_cursor() as cursor:
            cursor.execute("SELECT * FROM positions")
            for row in cursor.fetchall():
                pos = Position(
                    symbol=row['symbol'],
                    quantity=row['quantity'],
                    avg_price=row['avg_price'],
                    unrealized_pnl=row['unrealized_pnl'],
                    realized_pnl=row['realized_pnl'],
                    timestamp=row['updated_at']
                )
                positions.positions[row['symbol']] = pos
        return positions
    
    # Survival state methods
    def update_survival_state(self, daily_pnl: float, weekly_pnl: float, 
                            daily_dd: float, weekly_dd: float):
        """Update survival state"""
        with self._get_cursor() as cursor:
            cursor.execute("""
                UPDATE survival_state 
                SET daily_pnl = ?, weekly_pnl = ?, daily_dd = ?, weekly_dd = ?, 
                    last_reset_date = date('now'), 
                    last_week_reset = date('now', '-7 days'),
                    updated_at = strftime('%s', 'now')
                WHERE id = 1
            """, (daily_pnl, weekly_pnl, daily_dd, weekly_dd))
    
    def load_survival_state(self) -> Dict[str, float]:
        """Load survival state"""
        with self._get_cursor() as cursor:
            cursor.execute("SELECT * FROM survival_state WHERE id = 1")
            row = cursor.fetchone()
            if not row:
                return {
                    "daily_pnl": 0.0, "weekly_pnl": 0.0, 
                    "daily_dd": 0.0, "weekly_dd": 0.0
                }
            return {
                "daily_pnl": row['daily_pnl'],
                "weekly_pnl": row['weekly_pnl'],
                "daily_dd": row['daily_dd'],
                "weekly_dd": row['weekly_dd']
            }
    
    def reset_daily_if_needed(self):
        """Reset daily stats if new day"""
        with self._get_cursor() as cursor:
            cursor.execute("SELECT last_reset_date FROM survival_state WHERE id = 1")
            row = cursor.fetchone()
            if row:
                last_reset = datetime.strptime(row['last_reset_date'], '%Y-%m-%d').date()
                today = datetime.now().date()
                if last_reset < today:
                    cursor.execute("""
                        UPDATE survival_state 
                        SET daily_pnl = 0.0, daily_dd = 0.0, last_reset_date = ?
                        WHERE id = 1
                    """, (today.strftime('%Y-%m-%d'),))
    
    def reset_weekly_if_needed(self):
        """Reset weekly stats if new week"""
        with self._get_cursor() as cursor:
            cursor.execute("SELECT last_week_reset FROM survival_state WHERE id = 1")
            row = cursor.fetchone()
            if row:
                last_week_reset = datetime.strptime(row['last_week_reset'], '%Y-%m-%d').date()
                today = datetime.now().date()
                # Simple check: if more than 7 days apart
                if (today - last_week_reset).days >= 7:
                    cursor.execute("""
                        UPDATE survival_state 
                        SET weekly_pnl = 0.0, weekly_dd = 0.0, last_week_reset = ?
                        WHERE id = 1
                    """, (today.strftime('%Y-%m-%d'),))
    
    # Utility methods
    def _hash_context(self, ctx: ChartContext) -> str:
        """Create hash of chart context for graveyard"""
        context_str = f"{ctx.regime.value}:{ctx.regime_confidence:.3f}:{ctx.vol_regime.value}:{ctx.atr:.4f}:{ctx.trend_strength:.2f}"
        return hashlib.md5(context_str.encode()).hexdigest()[:16]
    
    def close(self):
        """Close all connections"""
        if hasattr(self._local, 'connection') and self._local.connection:
            self._local.connection.close()
            self._local.connection = None