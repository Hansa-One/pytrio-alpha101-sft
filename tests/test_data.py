"""Offline tests: synthetic source objects exercise real Parquet/cache code."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quant_tutorial import data


class _Response(BytesIO):
    def __init__(self, content: bytes):
        super().__init__(content)
        self.headers = {"Content-Length": str(len(content))}


def _parquet(frame: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cache = self.root / "cache"
        self.output = self.root / "output"
        self.objects = {
            data.CALENDAR_PATH: _parquet(pd.DataFrame({
                "TradingDate": [20240101, 20240102, 20240103, 20240104, 20240105, 20240106, 20240108],
                "IsTradingDay": [0, 1, 1, 1, 1, 0, 1],
            }))
        }
        for day in ("20240102", "20240103", "20240104"):
            self.set_partition(day, "backward", [])
            self.set_partition(day, "unadjusted", [])
        self.set_partition("20240102", "backward", [
            {"symbol": "600001.SH", "open": 100.0, "close": 110.0, "volume": 1000.0, "amount": 2.0},
            {"symbol": "688001.SH", "open": 99.0, "close": 99.0, "volume": 99.0, "amount": 99.0},
        ])
        self.set_partition("20240102", "unadjusted", [
            {"symbol": "600001.SH", "open": 10.0, "high": 12.0, "low": 9.0, "volume": 500.0},
        ])
        # An actual market session with no main-board observations is preserved.
        self.set_partition("20240103", "backward", [
            {"symbol": "688001.SH", "open": 99.0, "close": 99.0, "volume": 99.0, "amount": 99.0},
        ])
        # The historical symbol union includes a newly appearing main-board stock.
        self.set_partition("20240104", "backward", [
            {"symbol": "000001.SZ", "open": 20.0, "close": 21.0, "volume": 2000.0, "amount": 3.0},
            {"symbol": "600001.SH", "open": np.nan, "close": 120.0, "volume": 0.0, "amount": 0.0},
        ])
        self.set_partition("20240104", "unadjusted", [
            {"symbol": "000001.SZ", "open": 5.0, "high": 6.0, "low": 5.0, "volume": 2000.0},
        ])
        self.requests = []
        self.network = patch.object(data, "urlopen", side_effect=self.open_source)
        self.network.start()
        self.addCleanup(self.network.stop)

    def source_path(self, day, kind):
        return f"1_kline_data/daily_{kind}/dt={day}/data.parquet"

    def set_partition(self, day, kind, rows):
        fields = ["open", "close", "volume", "amount"] if kind == "backward" else ["open", "high", "low", "volume"]
        records = [{"time": pd.Timestamp(day), **row} for row in rows]
        frame = pd.DataFrame(records, columns=["symbol", "time", *fields])
        self.objects[self.source_path(day, kind)] = _parquet(frame)

    def open_source(self, request, timeout):
        self.assertEqual(timeout, 120)
        query = parse_qs(urlparse(request.full_url).query)
        self.assertEqual(query["Revision"], [data.REVISION])
        self.assertEqual(urlparse(request.full_url).path,
                         "/api/v1/datasets/qusong0627/LightGBM_Alpha300/repo")
        path = query["FilePath"][0]
        self.requests.append(path)
        if path not in self.objects:
            raise HTTPError(request.full_url, 404, "missing partition", {}, None)
        return _Response(self.objects[path])

    def prepare(self, **kwargs):
        return data.prepare_data(self.cache, self.output, "2024-01-02", "2024-01-04", **kwargs)

    def manifest(self):
        return json.loads((self.output / "manifest.json").read_text())

    def test_actual_sessions_missing_quotes_and_historical_union(self):
        path = self.prepare(workers=2)
        self.assertEqual(path, self.output / "market.parquet")
        market = data.load_market(path)
        self.assertEqual(set(market), set(data.FIELDS))
        expected_dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"], name="date")
        expected_symbols = pd.Index(["000001.SZ", "600001.SH"], name="symbol")
        for panel in market.values():
            pd.testing.assert_index_equal(panel.index, expected_dates)
            pd.testing.assert_index_equal(panel.columns, expected_symbols)
            self.assertTrue(panel.loc["2024-01-03"].isna().all())
            self.assertTrue(np.isnan(panel.loc["2024-01-02", "000001.SZ"]))
        self.assertTrue(np.isnan(market["open"].loc["2024-01-04", "600001.SH"]))
        self.assertEqual(market["close"].loc["2024-01-04", "600001.SH"], 120)
        self.assertEqual(market["volume"].loc["2024-01-04", "600001.SH"], 0)
        self.assertEqual(len(pq.read_table(path)), 3)  # slim observations, not a dense cross-product
        self.assertEqual(len(self.requests), 7)  # one calendar + two sources per actual session
        self.assertNotIn(self.source_path("20240101", "backward"), self.requests)

    def test_raw_adjusted_prices_and_volumes_never_mix(self):
        market = data.load_market(self.prepare())
        self.assertEqual(market["open"].loc["2024-01-02", "600001.SH"], 100)
        self.assertEqual(market["raw_open"].loc["2024-01-02", "600001.SH"], 10)
        self.assertEqual(market["raw_high"].loc["2024-01-02", "600001.SH"], 12)
        self.assertEqual(market["raw_low"].loc["2024-01-02", "600001.SH"], 9)
        self.assertEqual(market["volume"].loc["2024-01-02", "600001.SH"], 1000)
        self.assertEqual(market["raw_volume"].loc["2024-01-02", "600001.SH"], 500)
        self.assertTrue(np.isnan(market["raw_open"].loc["2024-01-04", "600001.SH"]))
        self.assertEqual(market["amount"].loc["2024-01-02", "600001.SH"], 2)

    def test_full_calendar_disambiguates_truncated_week_without_extra_quotes(self):
        self.prepare()
        manifest = self.manifest()
        self.assertEqual(manifest["sessions"][-1], "2024-01-04")
        self.assertEqual(manifest["calendar"]["sessions"][-2:], ["2024-01-05", "2024-01-08"])
        self.assertNotIn("2024-01-01", manifest["calendar"]["sessions"])
        self.assertNotIn("2024-01-06", manifest["calendar"]["sessions"])
        self.assertFalse(any("dt=20240105" in source for source in self.requests))
        self.assertFalse(any("dt=20240108" in source for source in self.requests))

    def test_manifest_exact_object_hashes_and_schemas(self):
        path = self.prepare()
        manifest = self.manifest()
        self.assertEqual(manifest["revision"], data.REVISION)
        self.assertEqual(manifest["generated"]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(manifest["generated"]["bytes"], path.stat().st_size)
        self.assertEqual([field["name"] for field in manifest["generated"]["schema"]],
                         ["date", "symbol", *data.FIELDS])
        for source in manifest["sources"]:
            content = self.objects[source["path"]]
            self.assertEqual(source["sha256"], hashlib.sha256(content).hexdigest())
            self.assertEqual(source["bytes"], len(content))
            self.assertTrue(source["schema"])
            self.assertTrue(source["selected_columns"])
            self.assertEqual(source["revision"], data.REVISION)
        self.assertEqual(manifest["units"]["amount"], "CNY 10000")

    def test_cache_reuse_is_offline_and_deterministic(self):
        path = self.prepare()
        before = path.read_bytes()
        manifest_before = (self.output / "manifest.json").read_bytes()
        with patch.object(data, "urlopen", side_effect=AssertionError("cache should be offline")):
            self.prepare()
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual((self.output / "manifest.json").read_bytes(), manifest_before)

    def test_corrupted_cache_fails_without_silent_redownload(self):
        self.prepare()
        target = self.cache / data.REVISION / self.source_path("20240102", "backward")
        target.write_bytes(b"corrupt cache")
        count = len(self.requests)
        with self.assertRaisesRegex(ValueError, "cache integrity"):
            self.prepare()
        self.assertEqual(len(self.requests), count)

    def test_unreceipted_cache_fails_closed(self):
        target = self.cache / data.REVISION / data.CALENDAR_PATH
        target.parent.mkdir(parents=True)
        target.write_bytes(self.objects[data.CALENDAR_PATH])
        with self.assertRaisesRegex(ValueError, "incomplete cache"):
            self.prepare()
        self.assertEqual(self.requests, [])

    def test_generated_digest_tampering_is_rejected_before_parquet_read(self):
        path = self.prepare()
        path.write_bytes(path.read_bytes() + b"tampering")
        with self.assertRaisesRegex(ValueError, "integrity failure"):
            data.load_market(path)

    def test_missing_manifest_is_not_accepted(self):
        path = self.prepare()
        (self.output / "manifest.json").unlink()
        with self.assertRaises(FileNotFoundError):
            data.load_market(path)

    def test_missing_partition_never_switches_source_or_revision(self):
        del self.objects[self.source_path("20240102", "unadjusted")]
        with self.assertRaises(HTTPError):
            self.prepare()
        self.assertFalse((self.output / "market.parquet").exists())
        self.assertFalse((self.output / "manifest.json").exists())

    def test_invalid_source_does_not_commit_cache_or_output(self):
        source = self.source_path("20240102", "backward")
        self.objects[source] = b"<html>upstream failure</html>"
        with self.assertRaises(Exception):
            self.prepare()
        self.assertFalse((self.cache / data.REVISION / source).exists())
        self.assertFalse((self.output / "market.parquet").exists())

    def test_truncated_download_is_rejected(self):
        def truncated(request, timeout):
            response = self.open_source(request, timeout)
            response.headers["Content-Length"] = str(int(response.headers["Content-Length"]) + 1)
            return response
        with patch.object(data, "urlopen", side_effect=truncated):
            with self.assertRaisesRegex(ValueError, "truncated"):
                self.prepare()
        self.assertFalse((self.cache / data.REVISION / data.CALENDAR_PATH).exists())

    def test_failed_generation_preserves_preexisting_output(self):
        path = self.prepare()
        before = path.read_bytes()
        manifest_before = (self.output / "manifest.json").read_bytes()
        self.set_partition("20240105", "backward", [])
        # January 5 unadjusted remains missing: no new output may be committed.
        with self.assertRaises(HTTPError):
            data.prepare_data(self.cache, self.output, "2024-01-02", "2024-01-05")
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual((self.output / "manifest.json").read_bytes(), manifest_before)

    def test_failed_publication_is_detected_as_mismatched_pair(self):
        path = self.prepare()
        old_replace = data.os.replace
        def interrupt_manifest(source, destination):
            if Path(destination) == self.output / "manifest.json":
                raise OSError("simulated interrupted publication")
            old_replace(source, destination)
        with patch.object(data.os, "replace", side_effect=interrupt_manifest):
            with self.assertRaisesRegex(OSError, "interrupted"):
                data.prepare_data(self.cache, self.output, "2024-01-02", "2024-01-02")
        with self.assertRaisesRegex(ValueError, "integrity failure"):
            data.load_market(path)

    def test_duplicate_symbols_are_not_aggregated(self):
        row = {"symbol": "600001.SH", "open": 1, "close": 1, "volume": 1, "amount": 1}
        self.set_partition("20240102", "backward", [row, row])
        with self.assertRaisesRegex(ValueError, "duplicate symbol"):
            self.prepare()

    def test_misdated_partition_is_rejected(self):
        source = self.source_path("20240102", "backward")
        frame = pd.read_parquet(BytesIO(self.objects[source]))
        frame["time"] = pd.Timestamp("2024-01-03")
        self.objects[source] = _parquet(frame)
        with self.assertRaisesRegex(ValueError, "partition contains dates"):
            self.prepare()

    def test_missing_source_fields_are_not_faked(self):
        source = self.source_path("20240102", "unadjusted")
        frame = pd.read_parquet(BytesIO(self.objects[source])).drop(columns="high")
        self.objects[source] = _parquet(frame)
        with self.assertRaisesRegex(ValueError, "schema missing.*high"):
            self.prepare()

    def test_raw_only_symbol_is_not_discarded(self):
        self.set_partition("20240102", "unadjusted", [
            {"symbol": "600002.SH", "open": 10, "high": 10, "low": 10, "volume": 0},
        ])
        market = data.load_market(self.prepare())
        self.assertIn("600002.SH", market["close"].columns)
        self.assertTrue(market["close"]["600002.SH"].isna().all())
        self.assertEqual(market["raw_open"].loc["2024-01-02", "600002.SH"], 10)

    def test_empty_main_board_range_is_explicit_error(self):
        self.set_partition("20240102", "backward", [])
        self.set_partition("20240102", "unadjusted", [])
        with self.assertRaisesRegex(ValueError, "no main-board observations"):
            data.prepare_data(self.cache, self.output, "2024-01-02", "2024-01-02")

    def test_invalid_arguments_do_not_touch_network(self):
        for start, end, workers in [
            ("2024-01-04", "2024-01-02", 1),
            ("20240102", "2024-01-04", 1),
            ("2024-01-02", "2024-01-04", 0),
            ("2024-01-02", "2024-01-04", True),
            ("2024-01-02", "2024-01-04", 1.5),
            ("2024-02-30", "2024-03-02", 1),
        ]:
            with self.subTest(start=start, end=end, workers=workers), self.assertRaises(ValueError):
                data.prepare_data(self.cache, self.output, start, end, workers)
        self.assertEqual(self.requests, [])

    def test_holidays_and_out_of_calendar_dates_are_explicit(self):
        with self.assertRaisesRegex(ValueError, "no market sessions"):
            data.prepare_data(self.cache, self.output, "2024-01-06", "2024-01-07")
        with self.assertRaisesRegex(ValueError, "beyond.*calendar"):
            data.prepare_data(self.cache, self.output, "2024-01-02", "2024-01-09")

    def test_calendar_duplicate_and_invalid_flags_are_rejected(self):
        for frame, expected in [
            (pd.DataFrame({"TradingDate": [20240102, 20240102], "IsTradingDay": [1, 1]}), "duplicate dates"),
            (pd.DataFrame({"TradingDate": [20240102], "IsTradingDay": [2]}), "invalid IsTradingDay"),
        ]:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory(dir=self.root) as cache:
                self.objects[data.CALENDAR_PATH] = _parquet(frame)
                with self.assertRaisesRegex(ValueError, expected):
                    data.prepare_data(cache, self.output, "2024-01-02", "2024-01-02")

    def test_concurrent_prepares_share_committed_cache(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: self.prepare(workers=2), range(2)))
        self.assertEqual(results[0], results[1])
        self.assertEqual(len(self.requests), len(self.objects))
        market = data.load_market(results[0])
        self.assertEqual(market["open"].shape, (3, 2))


if __name__ == "__main__":
    unittest.main()
