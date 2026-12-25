"""Drawdown, Sortino and deflated Sharpe checks."""
import numpy as np
import pandas as pd
import pytest

from alpha.validation.metrics import (
    calculate_calmar,
    calculate_deflated_sharpe,
    calculate_expected_max_sharpe,
    calculate_max_drawdown,
    calculate_probabilistic_sharpe,
    calculate_sortino,
)


def test_drawdown_counts_a_loss_in_the_first_period():
    # Lose 10% on day one, then flat: equity 1.0 -> 0.9.
    assert calculate_max_drawdown(pd.Series([-0.10, 0.0, 0.0])) == pytest.approx(-0.10)


def test_drawdown_of_steady_losses_is_from_start():
    dd = calculate_max_drawdown(np.array([-0.05, -0.05]))
    assert dd == pytest.approx(0.95 * 0.95 - 1.0)


def test_drawdown_peak_after_gains():
    dd = calculate_max_drawdown(pd.Series([0.10, -0.20, 0.05]))
    assert dd == pytest.approx(-0.20)


def test_drawdown_ignores_nan_and_empty():
    assert calculate_max_drawdown(pd.Series([np.nan, -0.1])) == pytest.approx(-0.1)
    assert calculate_max_drawdown(pd.Series([], dtype=float)) == 0.0


def test_sortino_averages_shortfall_over_all_periods():
    r = pd.Series([0.02, 0.02, 0.02, -0.02])
    dd = np.sqrt(0.02 ** 2 / 4)
    assert calculate_sortino(r, periods_per_year=1) == pytest.approx(r.mean() / dd)


def test_sortino_with_no_losses_is_infinite_for_gains():
    assert calculate_sortino(pd.Series([0.01, 0.02])) == np.inf


def test_calmar_total_wipeout_is_minus_infinity():
    assert calculate_calmar(pd.Series([0.1, -1.0])) == -np.inf


def test_expected_max_sharpe_grows_with_trials():
    v = 1 / 251
    assert calculate_expected_max_sharpe(1, v) == 0.0
    assert 0 < calculate_expected_max_sharpe(10, v) < calculate_expected_max_sharpe(100, v)


def test_deflated_sharpe_rejects_a_lucky_best_of_many():
    # Pick the best of 50 pure-noise strategies, 20 times over. Raw PSR calls
    # almost every winner significant; the deflated version almost never does.
    raw_hits = dsr_hits = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        trials = rng.standard_normal((50, 250)) * 0.01
        best = max(trials, key=lambda r: r.mean() / r.std(ddof=1))
        raw_hits += calculate_probabilistic_sharpe(best, 0.0) > 0.95
        dsr_hits += calculate_deflated_sharpe(best, n_trials=50)["dsr_probability"] > 0.95
    assert raw_hits >= 15
    assert dsr_hits <= 2


def test_deflated_sharpe_keeps_a_real_signal():
    rng = np.random.default_rng(4)
    r = rng.standard_normal(500) * 0.01 + 0.004
    out = calculate_deflated_sharpe(r, n_trials=20)
    assert out["deflated_sharpe"] > 0
    assert out["dsr_probability"] > 0.95


def test_deflated_sharpe_handles_flat_returns():
    out = calculate_deflated_sharpe(np.zeros(40), n_trials=5)
    assert out["sharpe"] is None and out["dsr_probability"] is None
