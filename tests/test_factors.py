"""Semantics, point-in-time behavior, and hostile-input checks for the DSL."""

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from quant_tutorial import factors
from quant_tutorial.factors import FactorError, compile_factor


@pytest.fixture
def history():
    # Deliberately nonconsecutive dates: shifts operate on actual market rows.
    index = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-09", "2024-01-11"], name="date")
    columns = pd.Index(["000001.SZ", "600000.SH", "600001.SH"], name="symbol")
    close = pd.DataFrame([[2., 4., 4.], [4., 4., np.nan], [8., 2., 1.], [16., 1., 2.]],
                         index=index, columns=columns)
    return {"close": close, "open": close / 2, "volume": close * 10, "amount": close * 100}


def test_arithmetic_and_scalar_broadcast(history):
    factor = compile_factor("-close / (+open + 1) + 2 * volume - amount / 10")
    expected = -history["close"] / (history["open"] + 1) + 2 * history["volume"] - history["amount"] / 10
    assert_frame_equal(factor.evaluate(history), expected)
    assert factor.required_fields == frozenset({"open", "close", "volume", "amount"})
    assert_frame_equal(compile_factor("2 / close").evaluate(history), 2 / history["close"])
    assert_frame_equal(compile_factor("2 - close").evaluate(history), 2 - history["close"])


def test_lag_uses_actual_rows_without_fill(history):
    actual = compile_factor("lag(close, 1)").evaluate(history)
    expected = pd.DataFrame([[np.nan, np.nan, np.nan], [2., 4., 4.], [4., 4., np.nan], [8., 2., 1.]],
                            index=history["close"].index, columns=history["close"].columns)
    assert_frame_equal(actual, expected)


def test_rolling_full_windows_and_population_std(history):
    index, columns = history["close"].index, history["close"].columns
    means = pd.DataFrame([[np.nan] * 3, [3., 4., np.nan], [6., 3., np.nan], [12., 1.5, 1.5]],
                         index=index, columns=columns)
    stds = pd.DataFrame([[np.nan] * 3, [1., 0., np.nan], [2., 1., np.nan], [4., .5, .5]],
                        index=index, columns=columns)
    assert_frame_equal(compile_factor("mean(close, 2)").evaluate(history), means)
    assert_frame_equal(compile_factor("std(close, 2)").evaluate(history), stds)
    assert_frame_equal(compile_factor("mean(close, 1)").evaluate(history), history["close"])
    expected = history["close"] * 0
    assert_frame_equal(compile_factor("std(close, 1)").evaluate(history), expected)


def test_rank_ties_missing_and_only_eligible_columns(history):
    expected = pd.DataFrame([[1 / 3, 5 / 6, 5 / 6], [.75, .75, np.nan], [1., 2 / 3, 1 / 3], [1., 1 / 3, 2 / 3]],
                            index=history["close"].index, columns=history["close"].columns)
    assert_frame_equal(compile_factor("rank(close)").evaluate(history), expected)
    restricted = {key: frame.iloc[:, :1] for key, frame in history.items()}
    assert_frame_equal(compile_factor("rank(close)").evaluate(restricted), restricted["close"] * 0 + 1)


def test_nonfinite_observations_and_results_become_missing(history):
    history["close"].iloc[0, 0] = np.inf
    history["close"].iloc[1, 0] = -np.inf
    history["open"].iloc[0, 1] = 0
    actual = compile_factor("close / open").evaluate(history)
    assert np.isnan(actual.iloc[0, 0])
    assert np.isnan(actual.iloc[1, 0])
    assert np.isnan(actual.iloc[0, 1])
    assert actual.iloc[2, 0] == 2
    assert np.isnan(compile_factor("rank(close)").evaluate(history).iloc[0, 0])
    assert compile_factor("close / 0").evaluate(history).isna().all().all()
    assert compile_factor("close * 1e308").evaluate(history).iloc[0].isna().all()


def test_canonical_keys():
    equivalent = ["close + 1", " (( close )) + (1.0) ", "+close + 1e0", "close + (2 - 1)"]
    assert len({compile_factor(source).key for source in equivalent}) == 1
    assert compile_factor("close + -0").key == compile_factor("close + 0.0").key
    assert compile_factor("close - 1").key != compile_factor("close + 1").key
    assert compile_factor("mean(close, 2)").key != compile_factor("mean(close, 3)").key
    assert compile_factor("close / (open + 1)").key != compile_factor("close / open + 1").key


def test_nested_history_dependency_and_cost():
    factor = compile_factor("rank(mean(lag(close, 3), 5)) + std(open, 2)")
    assert factor.lookback == 7
    assert factor.cost == 18
    assert compile_factor("lag(lag(close, 252), 252)").lookback == 504
    assert compile_factor("mean(mean(close, 252), 252)").lookback == 502


def test_no_future_rows_change_prior_results(history):
    factor = compile_factor("rank(mean(close / lag(close, 1), 2))")
    original = factor.evaluate(history)
    changed = {key: value.copy() for key, value in history.items()}
    changed["close"].iloc[-1] = [1e6, 1e-6, 123.]
    assert_frame_equal(original.iloc[:-1], factor.evaluate(changed).iloc[:-1])
    truncated = {key: value.iloc[:-1] for key, value in history.items()}
    assert_frame_equal(original.iloc[:-1], factor.evaluate(truncated))


def test_inputs_and_output_are_not_aliased(history):
    before = {key: frame.copy(deep=True) for key, frame in history.items()}
    factor = compile_factor("close")
    result = factor.evaluate(history)
    result.iloc[0, 0] = -999
    compile_factor("lag(mean(close, 2), 1) + open").evaluate(history)
    for key in history:
        assert_frame_equal(history[key], before[key])


@pytest.mark.parametrize("source", [
    "", "   ", None, 123, "1", "1 + 2", "-2.0", "mean(1, 2)", "rank(1)",
    "close + 1e309", "close + (1 / 0)", "close + (1e308 * 1e308)",
    "close + True", "close + None", "close + 'x'", "close + 1j", "nan", "inf",
    "raw_open", "future_return_1d", "close ** 2", "close // 2", "close % 2", "close @ open",
    "close[0]", "close.iloc[-1]", "close.shift(-1)", "close.__class__", "close.T",
    "__import__('os').system('echo unsafe')", "eval('close')", "open('/etc/passwd')",
    "[x for x in close]", "(x for x in close)", "lambda: close", "(x := close)",
    "close if True else open", "close > open", "close and open", "{close}", "[close]", "(close,)",
    "lag(close, -1)", "lag(close, 0)", "lag(close, 253)", "lag(close, 1.0)",
    "lag(close, True)", "lag(close, 1 + 1)", "lag(close, +1)", "lag(close, open)",
    "lag(close)", "lag(close, 1, 2)", "lag(close, n=1)", "lag(*[close, 1])",
    "mean(close, 0)", "std(close, -2)", "rank(close, 1)", "rank(x=close)",
    "close; open", "close\x00", "(close",
])
def test_rejects_invalid_and_unsafe_expressions(source):
    with pytest.raises(FactorError):
        compile_factor(source)


def test_resource_limits():
    with pytest.raises(FactorError, match="characters"):
        compile_factor("close" + " " * factors.MAX_EXPRESSION_LENGTH)
    with pytest.raises(FactorError, match="AST"):
        compile_factor("-" * 30 + "close")
    # Balanced tree exceeds AST count without exceeding depth or source length.
    source = "close"
    for _ in range(6):
        source = f"({source}+{source})"
    with pytest.raises(FactorError, match="AST"):
        compile_factor(source)
    with pytest.raises(FactorError, match="historical dependency"):
        compile_factor("lag(lag(lag(close, 252), 252), 1)")
    # Rank subtrees cost 24 each; six occurrences and five additions cost 149.
    ranked = "rank(rank(rank(close)))"
    costly = f"(({ranked}+{ranked})+({ranked}+{ranked}))+({ranked}+{ranked})"
    with pytest.raises(FactorError, match="operation cost"):
        compile_factor(costly)


def test_evaluation_resource_limits_precede_execution(history, monkeypatch):
    monkeypatch.setattr(factors, "MAX_CELLS", 11)
    with pytest.raises(FactorError, match="resource limits"):
        compile_factor("close").evaluate(history)
    monkeypatch.setattr(factors, "MAX_CELLS", 12)
    monkeypatch.setattr(factors, "MAX_CELL_OPERATIONS", 95)
    with pytest.raises(FactorError, match="resource limits"):
        compile_factor("rank(close)").evaluate(history)
    monkeypatch.setattr(factors, "MAX_CELL_OPERATIONS", 96)
    assert_frame_equal(compile_factor("close").evaluate(history), history["close"])


@pytest.mark.parametrize("kind", ["missing", "not_frame", "mismatched_dates", "mismatched_symbols",
                                  "unsorted_dates", "duplicate_dates", "nat_dates", "non_datetime",
                                  "unsorted_symbols", "duplicate_symbols", "non_string_symbols",
                                  "object", "bool", "complex"])
def test_rejects_invalid_history(history, kind):
    if kind == "missing":
        del history["open"]
    elif kind == "not_frame":
        history["open"] = [1, 2]
    elif kind == "mismatched_dates":
        history["open"] = history["open"].iloc[1:]
    elif kind == "mismatched_symbols":
        history["open"] = history["open"].iloc[:, 1:]
    elif kind in {"unsorted_dates", "duplicate_dates", "nat_dates", "non_datetime"}:
        frame = history["close"].copy()
        if kind == "unsorted_dates":
            frame = frame.iloc[::-1]
        elif kind == "duplicate_dates":
            frame.index = pd.DatetimeIndex([frame.index[0]] * len(frame))
        elif kind == "nat_dates":
            frame.index = pd.DatetimeIndex([pd.NaT] * len(frame))
        else:
            frame.index = frame.index.strftime("%Y-%m-%d")
        history["close"] = frame
    elif kind in {"unsorted_symbols", "duplicate_symbols", "non_string_symbols"}:
        frame = history["close"].copy()
        if kind == "unsorted_symbols":
            frame = frame.iloc[:, ::-1]
        elif kind == "duplicate_symbols":
            frame.columns = ["A"] * len(frame.columns)
        else:
            frame.columns = range(len(frame.columns))
        history["close"] = frame
    else:
        dtype = {"object": object, "bool": bool, "complex": complex}[kind]
        history["close"] = history["close"].astype(dtype)
    with pytest.raises(FactorError):
        compile_factor("close + open").evaluate(history)


def test_nullable_numeric_and_irrelevant_fields(history):
    history["close"] = history["close"].astype("Float64")
    history["raw_open"] = "not used by the DSL"
    actual = compile_factor("close").evaluate(history)
    expected = history["close"].astype(float)
    assert_frame_equal(actual, expected)
    with pytest.raises(FactorError, match="dictionary"):
        compile_factor("close").evaluate(None)


def test_empty_history_axes(history):
    for rows, columns in [(slice(0, 0), slice(None)), (slice(None), slice(0, 0))]:
        empty = {key: frame.iloc[rows, columns] for key, frame in history.items()}
        assert_frame_equal(compile_factor("close").evaluate(empty), empty["close"])
