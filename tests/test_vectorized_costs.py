"""Transaction costs must be charged on every change of position, the first included."""
import pandas as pd

from alpha.backtest.vectorized import VectorizedBacktester


def _costs(positions):
    bt = VectorizedBacktester()
    idx = pd.date_range("2026-01-01", periods=len(positions), freq="D")
    pos = {"X": pd.Series(positions, index=idx, dtype=float)}
    pnl = {"X": pd.Series(0.0, index=idx)}
    data = {"X": pd.DataFrame({"close": 100.0}, index=idx)}
    out = bt._apply_transaction_costs(pnl, pos, data, commission=0.001, slippage=0.0, spread=0.0)
    return -out["X"]


def test_opening_position_on_the_first_bar_is_charged():
    costs = _costs([1.0, 1.0, 1.0])
    assert costs.iloc[0] == 0.001
    assert costs.sum() == 0.001


def test_a_round_trip_is_charged_twice():
    assert abs(_costs([0.0, 1.0, 1.0, 0.0]).sum() - 0.002) < 1e-12


def test_a_flip_is_charged_for_both_legs():
    assert abs(_costs([1.0, -1.0]).sum() - 0.003) < 1e-12


def test_flat_costs_nothing():
    assert _costs([0.0, 0.0, 0.0]).sum() == 0.0
