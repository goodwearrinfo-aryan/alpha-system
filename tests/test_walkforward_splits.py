"""Leakage and coverage checks for the time-series splitters."""
import numpy as np
import pandas as pd
import pytest

from alpha.validation.walkforward import (
    PurgedEmbargoedCV,
    WalkForwardValidator,
    purged_embargoed_cv,
)


def _frame(n, dates=True):
    idx = pd.date_range("2020-01-01", periods=n, freq="D") if dates else pd.RangeIndex(n)
    return pd.DataFrame({"a": np.arange(n)}, index=idx)


def test_walk_forward_yields_requested_folds():
    splits = list(WalkForwardValidator(n_splits=5).split(_frame(600)))
    assert len(splits) == 5
    # The last fold reaches the end of the data.
    assert splits[-1][1][-1] == 599


def test_walk_forward_trains_only_on_the_past_with_gap():
    v = WalkForwardValidator(n_splits=4, window_size=200, test_size=50, gap=5)
    splits = list(v.split(_frame(600)))
    assert len(splits) == 4
    for train, test in splits:
        assert len(train) == 200
        assert len(test) == 50
        assert train.max() + 5 < test.min()


def test_walk_forward_test_windows_do_not_overlap():
    splits = list(WalkForwardValidator(n_splits=5, gap=3).split(_frame(500)))
    tests = np.concatenate([t for _, t in splits])
    assert len(tests) == len(set(tests))


def test_walk_forward_does_not_keep_sizes_between_calls():
    v = WalkForwardValidator(n_splits=3)
    first = list(v.split(_frame(400)))
    second = list(v.split(_frame(1000)))
    assert second[-1][1][-1] == 999
    assert len(second[0][1]) > len(first[0][1])


def test_walk_forward_rejects_too_little_data():
    with pytest.raises(ValueError):
        list(WalkForwardValidator(n_splits=2, window_size=90, test_size=10, gap=5).split(_frame(100)))


@pytest.mark.parametrize("dates", [True, False])
def test_purged_cv_covers_every_row_once_and_purges(dates):
    X = _frame(300, dates=dates)
    cv = purged_embargoed_cv(X, None, n_splits=5, purge_days=7, embargo_days=4)
    seen = []
    for train, test in cv.split(X):
        seen.extend(test)
        lo, hi = test.min(), test.max()
        assert not set(train) & set(test)
        # Nothing within the purge before or the embargo after the test fold.
        assert not any(lo - 7 <= t <= hi + 4 for t in train)
    assert sorted(seen) == list(range(300))
    assert cv.get_n_splits() == 5


def test_purged_cv_uses_calendar_days_on_gappy_dates():
    idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-20", "2020-02-10", "2020-02-11", "2020-03-01"])
    X = pd.DataFrame({"a": range(6)}, index=idx)
    folds = list(PurgedEmbargoedCV(X.index, n_splits=3, purge_days=10, embargo_days=10).split(X))
    train, test = folds[1]  # test = Jan 20 and Feb 10
    assert list(test) == [2, 3]
    # Jan 2 is 18 days before, kept. Feb 11 is 1 day after, embargoed.
    assert 1 in train and 4 not in train and 5 in train


def test_stacking_default_purged_strategy_runs():
    from alpha.models.ensemble import EnsembleConfig, StackingRegressor

    rng = np.random.default_rng(0)
    n = 300
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    X = pd.DataFrame(rng.standard_normal((n, 5)), index=idx)
    y = pd.Series(rng.standard_normal(n), index=idx)
    config = EnsembleConfig(
        base_models=[{"name": "ridge", "params": {"alpha": 1.0}}],
        meta_learner="ridge",
        cv_strategy="purged_kfold",
        purge_days=5,
        embargo_days=5,
    )
    model = StackingRegressor(config)
    model.fit(X, y)
    assert len(model.predict(X)) == n
