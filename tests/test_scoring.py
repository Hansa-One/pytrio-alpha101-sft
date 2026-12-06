"""Regression checks for scoring policy; synthetic data never stand in for results."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from quant_tutorial.scoring import Scorer


A, B, C = "000001.SZ", "000002.SZ", "601001.SH"
NON_MAIN = "300001.SZ"
SIGNAL, ENTRY, EXIT = "2024-01-26", "2024-01-29", "2024-02-05"


@pytest.fixture
def market():
    index = pd.bdate_range("2023-12-01", "2024-03-15")
    columns = sorted([A, B, C, NON_MAIN])
    panels = {field: pd.DataFrame(100.0, index=index, columns=columns) for field in ("open", "close", "volume", "amount", "raw_open", "raw_high", "raw_low", "raw_volume")}
    for symbol, amount in ((A, 30.0), (B, 20.0), (C, 10.0), (NON_MAIN, 100000.0)):
        panels["amount"][symbol] = amount
    panels["close"][A] = 200.0
    panels["raw_high"][:] = 101.0
    panels["raw_low"][:] = 99.0
    return panels


class Factor:
    def __init__(self, operation=lambda history: history["close"]):
        self.operation = operation
        self.histories = []
        self.outputs = []

    def evaluate(self, history):
        self.histories.append(history)
        result = self.operation(history)
        self.outputs.append(result)
        return result


def scorer(market, start=SIGNAL, end=EXIT, **kwargs):
    return Scorer(market, start, end, pool_size=2, top_k=1, **kwargs)


def test_signal_receives_only_history_and_main_board_liquid_pool(market):
    factor = Factor(lambda history: history["close"].rank(axis=1, pct=True))
    result = scorer(market, cost_bps=0).score(factor)
    assert result["valid"]
    assert len(factor.histories) == 1
    assert set(factor.histories[0]) == {"open", "close", "volume", "amount"}
    for panel in factor.histories[0].values():
        assert panel.index[-1] == pd.Timestamp(SIGNAL)
        assert list(panel.columns) == [A, B]
    assert factor.outputs[0].iloc[-1].to_dict() == {A: 1.0, B: 0.5}
    payload = json.dumps(result, allow_nan=False)
    assert not re.search(r"\d{4}-\d{2}-\d{2}", payload)
    assert "2024" not in payload


def test_future_prices_and_liquidity_do_not_change_signal_or_pool(market):
    before = Factor()
    original = scorer(market, cost_bps=0).score(before)
    for field in ("close", "amount", "volume"):
        market[field].loc[market[field].index > SIGNAL, :] *= 1e6
    market["open"].loc[EXIT, A] *= 2
    after = Factor()
    changed = scorer(market, cost_bps=0).score(after)
    assert changed["strategy_net"] != original["strategy_net"]
    for field in before.histories[0]:
        pd.testing.assert_frame_equal(before.histories[0][field], after.histories[0][field])


@pytest.mark.parametrize("field", ["amount", "volume"])
def test_complete_twenty_session_liquidity_history_is_required(market, field):
    market[field].loc["2024-01-15", A] = np.nan
    factor = Factor()
    result = scorer(market, cost_bps=0).score(factor)
    assert result["valid"]
    assert list(factor.histories[0]["close"].columns) == [B, C]


def test_liquidity_history_excludes_zero_volume(market):
    market["volume"].loc["2024-01-15", A] = 0
    factor = Factor()
    assert scorer(market).score(factor)["valid"]
    assert list(factor.histories[0]["close"].columns) == [B, C]


def test_pool_reconstitutes_only_using_new_signal_history(market):
    market["amount"].loc["2024-01-29":, C] = 10000
    factor = Factor()
    result = scorer(market, end="2024-02-12").score(factor)
    assert result["valid"]
    assert list(factor.histories[0]["close"].columns) == [A, B]
    assert list(factor.histories[1]["close"].columns) == [A, C]


@pytest.mark.parametrize("boundary", [ENTRY, EXIT])
@pytest.mark.parametrize("quote", [np.nan, np.inf, 0.0, -1.0])
def test_missing_unselected_pool_valuation_invalidates_without_reselection(market, boundary, quote):
    market["open"].loc[boundary, B] = quote
    factor = Factor()
    result = scorer(market).score(factor)
    assert not result["valid"]
    assert result["net_active"] is None
    assert result["strategy_net"] is None
    assert result["errors"] == ["missing_or_invalid_open_valuation"]
    assert result["periods"][0]["missing_valuations"] == 1
    assert list(factor.histories[0]["close"].columns) == [A, B]
    json.dumps(result, allow_nan=False)


def test_missing_out_of_pool_quote_does_not_invalidate(market):
    market["open"].loc[EXIT, C] = np.nan
    assert scorer(market).score(Factor())["valid"]


def test_incomplete_warmup_never_uses_shorter_liquidity_history(market):
    truncated = {field: frame.loc["2024-01-15":] for field, frame in market.items()}
    factor = Factor()
    result = scorer(truncated).score(factor)
    assert result["net_active"] is None
    assert result["errors"] == ["insufficient_complete_liquidity_history"]
    assert factor.histories == []


@pytest.mark.parametrize("start,end,count", [
    (SIGNAL, EXIT, 1),
    ("2024-01-29", EXIT, 0),
    (SIGNAL, "2024-02-02", 0),
    (SIGNAL, "2024-02-09", 1),
    (SIGNAL, "2024-02-12", 2),
    ("2024-01-29", "2024-02-12", 1),
])
def test_inclusive_window_requires_signal_entry_and_exit(market, start, end, count):
    result = scorer(market, start=start, end=end).score(Factor())
    assert len(result["periods"]) == count
    if count == 0:
        assert result["errors"] == ["no_complete_periods"]
        assert result["net_active"] is None


def test_truncated_midweek_is_not_a_week_end(market):
    truncated = {field: frame.loc[:"2024-02-01"] for field, frame in market.items()}
    result = scorer(truncated, end="2024-02-01").score(Factor())
    assert result["periods"] == []
    assert result["net_active"] is None


def test_actual_holiday_week_uses_last_actual_session(market):
    market = {field: frame.drop(pd.Timestamp("2024-02-02")) for field, frame in market.items()}
    factor = Factor()
    result = scorer(market, end="2024-02-12").score(factor)
    assert result["valid"]
    assert [history["close"].index[-1] for history in factor.histories] == [pd.Timestamp(SIGNAL), pd.Timestamp("2024-02-01")]


def test_terminal_week_needs_observed_next_actual_session(market):
    truncated = {field: frame.loc[:"2024-02-02"] for field, frame in market.items()}
    result = scorer(truncated, end="2024-02-02").score(Factor())
    assert result["periods"] == []


def test_adjusted_open_returns_never_mix_raw_split_prices(market):
    market["open"].loc[EXIT, A] = 110
    market["raw_open"].loc[EXIT, A] = 55
    market["raw_high"].loc[EXIT, A] = 56
    market["raw_low"].loc[EXIT, A] = 54
    result = scorer(market, cost_bps=0).score(Factor())
    assert result["strategy_net"] == pytest.approx(0.10)
    assert result["benchmark_net"] == pytest.approx(0.05)
    assert result["net_active"] == pytest.approx(0.05)


def test_one_price_and_zero_raw_volume_are_flags_not_fill_claims(market):
    market["raw_high"].loc[ENTRY, A] = 100
    market["raw_low"].loc[ENTRY, A] = 100
    market["raw_volume"].loc[EXIT, B] = 0
    result = scorer(market).score(Factor())
    assert result["valid"]
    assert result["diagnostics"] == {"raw_observations": 4, "missing_or_invalid_raw": 0, "one_price": 1, "zero_volume": 1}
    assert result["method"]["execution"] == "adjusted_open_reference_only_not_fill_simulation"


def test_absent_raw_fields_report_limits_without_fabricated_execution(market):
    market = {field: frame for field, frame in market.items() if not field.startswith("raw_")}
    result = scorer(market).score(Factor())
    assert result["valid"]
    assert result["diagnostics"]["missing_or_invalid_raw"] == 4
    assert result["diagnostics"]["one_price"] == 0


def test_boundary_costs_are_self_financing_and_not_recharged_each_week(market):
    rate = 0.01
    result = scorer(market, end="2024-02-12", cost_bps=rate * 10000).score(Factor())
    expected = (1 - rate) / (1 + rate) - 1
    assert result["valid"]
    assert result["strategy_net"] == pytest.approx(expected)
    assert result["benchmark_net"] == pytest.approx(expected)
    assert result["net_active"] == pytest.approx(0)
    assert result["turnover"] == pytest.approx(1 / (1 + rate) + 1)
    assert result["benchmark_turnover"] == pytest.approx(result["turnover"])
    assert result["cost"] == pytest.approx(2 * rate / (1 + rate))
    assert result["cost"] == pytest.approx(result["benchmark_cost"])
    compounded = np.prod([1 + period["strategy_net"] for period in result["periods"]]) - 1
    assert result["strategy_net"] == pytest.approx(compounded)


@pytest.mark.parametrize("cost_bps", [0, 100])
def test_rebalance_uses_drifted_weights_and_same_cost_model_for_baseline(market, cost_bps):
    market["open"].loc["2024-02-05":, A] = 200
    result = scorer(market, end="2024-02-12", cost_bps=cost_bps).score(Factor())
    rate = cost_bps / 10000
    expected_strategy = 2 * (1 - rate) / (1 + rate) - 1
    expected_benchmark = 1.5 * (1 - rate / 3) * (1 - rate) / (1 + rate) - 1
    assert result["strategy_net"] == pytest.approx(expected_strategy)
    assert result["benchmark_net"] == pytest.approx(expected_benchmark)
    assert result["net_active"] == pytest.approx(expected_strategy - expected_benchmark)
    assert result["turnover"] == pytest.approx(1 / (1 + rate) + 1)
    assert result["benchmark_turnover"] == pytest.approx(1 / (1 + rate) + 1 / 3 + 1)
    assert result["periods"][1]["benchmark_turnover"] == pytest.approx(1 + 1 / 3)


def test_partial_factor_coverage_and_deterministic_ties(market):
    factor = Factor(lambda history: history["close"].mul(0).assign(**{A: np.nan}))
    market["open"].loc[EXIT, B] = 110
    result = scorer(market, cost_bps=0).score(factor)
    assert result["valid"]
    assert result["coverage"] == pytest.approx(0.5)
    assert result["strategy_net"] == pytest.approx(0.1)
    tied = Factor(lambda history: history["close"].mul(0))
    result = scorer(market, cost_bps=0).score(tied)
    assert result["strategy_net"] == pytest.approx(0)


def test_no_finite_values_invalidates_and_never_replaces_the_pool(market):
    result = scorer(market).score(Factor(lambda history: history["close"] * np.nan))
    assert result["net_active"] is None
    assert result["coverage"] == 0
    assert result["errors"] == ["insufficient_finite_factor_values"]


def test_factor_failure_does_not_leak_dates_or_paths(market):
    def fail(history):
        raise ValueError("/hidden/market/2024-02-05.parquet")
    result = scorer(market).score(Factor(fail))
    assert result["errors"] == ["factor_evaluation_failed"]
    payload = json.dumps(result, allow_nan=False)
    assert "/hidden" not in payload
    assert "2024" not in payload


def test_factor_output_must_be_aligned(market):
    result = scorer(market).score(Factor(lambda history: history["close"].iloc[-1:]))
    assert result["errors"] == ["factor_result_not_aligned"]
    assert result["net_active"] is None


def test_top_k_equal_to_pool_has_zero_active_return_under_costs_and_drift(market):
    market["open"].loc["2024-02-05":, A] = 140
    result = Scorer(market, SIGNAL, "2024-02-12", pool_size=2, top_k=2, cost_bps=17).score(Factor())
    assert result["valid"]
    assert result["net_active"] == pytest.approx(0)
    assert result["turnover"] == pytest.approx(result["benchmark_turnover"])


def test_extreme_returns_are_explicitly_invalid_and_remain_json_safe(market):
    market["open"].loc[ENTRY, A] = 1e-200
    market["open"].loc[EXIT, A] = 1.0
    market["open"].loc["2024-02-12", A] = 1e200
    result = scorer(market, end="2024-02-12", cost_bps=0).score(Factor())
    assert result["net_active"] is None
    assert result["errors"] == ["nonfinite_portfolio_return"]
    json.dumps(result, allow_nan=False)


def test_factor_cannot_mutate_shared_market_history(market):
    original = market["close"].copy()
    def mutate(history):
        history["close"].iloc[:, :] = 0
        return history["close"]
    result = scorer(market).score(Factor(mutate))
    assert result["valid"]
    pd.testing.assert_frame_equal(market["close"], original)
