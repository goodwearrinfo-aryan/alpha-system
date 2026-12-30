"""Event-driven fills: no same-bar lookahead by default, and an honest win rate."""
import pandas as pd

from alpha.backtest.event_driven import EventDrivenBacktester


def _run(opens, closes, signal, **kw):
    idx = pd.date_range("2026-01-01", periods=len(closes), freq="D")
    data = {"X": pd.DataFrame({"open": opens, "close": closes}, index=idx)}
    sig = {"X": pd.Series(signal, index=idx, dtype=float)}
    return EventDrivenBacktester().run_backtest(sig, data, initial_capital=1000.0,
                                                commission=0.0, slippage=0.0, **kw)


def test_a_signal_fills_at_the_next_bars_open():
    r = _run(opens=[10, 20, 30, 40], closes=[11, 21, 31, 41], signal=[1, 0, 0, 0])
    first = r["trades"].iloc[0]
    assert first["timestamp"] == pd.Timestamp("2026-01-02")
    assert first["price"] == 20


def test_same_bar_fills_are_still_available_on_request():
    r = _run(opens=[10, 20, 30], closes=[11, 21, 31], signal=[1, 0, 0], execution_lag=0)
    assert r["trades"].iloc[0]["price"] == 11


def test_a_signal_on_the_last_bar_cannot_trade():
    r = _run(opens=[10, 20, 30], closes=[11, 21, 31], signal=[0, 0, 1])
    assert r["total_trades"] == 0


def test_win_rate_counts_only_profitable_closed_trades():
    # Long at 20, out at 15: one losing round trip. The old metric called it 100%.
    r = _run(opens=[10, 20, 15, 15], closes=[10, 20, 15, 15], signal=[1, 0, 0, 0])
    assert r["closed_trade_pnl"] == [-5.0]
    assert r["win_rate"] == 0


def test_a_flip_realizes_the_old_leg():
    # Long at 10 (bar 1 open), flip short at 14 (bar 2 open): +4 realized.
    r = _run(opens=[9, 10, 14, 12], closes=[9, 10, 14, 12], signal=[1, -1, -1, -1])
    assert r["closed_trade_pnl"] == [4.0]
    assert r["win_rate"] == 1.0
