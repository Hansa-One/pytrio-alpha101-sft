"""Changing a held-out exit must change the judge, never the agent's transcript."""
import json
from argparse import Namespace

import pandas as pd

from quant_tutorial import cli


def test_judge_price_shock_cannot_change_search(tmp_path, monkeypatch):
    dates = pd.bdate_range("2025-01-02", "2025-03-18")
    symbols = ["000001.SZ", "600000.SH"]
    market = {field: pd.DataFrame(value, index=dates, columns=symbols)
              for field, value in {"open": 10., "close": 10., "volume": 1000., "amount": 100.,
                                   "raw_open": 10., "raw_high": 11., "raw_low": 9., "raw_volume": 1000.}.items()}
    monkeypatch.setattr(cli, "load_market", lambda _: market)
    (tmp_path / "manifest.json").write_text("{}")

    def run(name):
        out = tmp_path / name
        cli.baseline(Namespace(market=tmp_path / "market.parquet", feedback=["2025-02-07", "2025-02-24"],
                               judge=["2025-03-07", "2025-03-17"], pool_size=2, top_k=1,
                               cost_bps=0, seed=17, output=out))
        return (out / "trace.json").read_bytes(), json.loads((out / "report.json").read_text())

    before, flat = run("flat")
    market["open"].loc["2025-03-17", symbols[0]] = 12.
    after, shock = run("shock")
    assert before == after
    assert flat["valid_submission"] and flat["submitted"] == shock["submitted"]
    assert flat["judge"]["net_active"] == 0
    assert abs(abs(shock["judge"]["net_active"]) - 0.1) < 1e-12
