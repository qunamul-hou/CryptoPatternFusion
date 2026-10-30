"""Small executable checks for the failure modes that can invalidate this experiment."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cpf.data import MINUTE_MS, five_minute_bars, load, manifest_path, utc_ms
from cpf.events import build, label_path, partition, trailing_sigma
from cpf.evaluate import backtest, probability_metrics
from cpf.experiment import validate


class ProtocolTests(unittest.TestCase):
    def test_crossmonth_config_and_manifest_isolation(self):
        root = Path(__file__).resolve().parents[1]
        pilot = json.loads((root / "configs/pilot.json").read_text())
        crossmonth = json.loads((root / "configs/crossmonth.json").read_text())
        validate(pilot)
        validate(crossmonth)
        self.assertNotEqual(manifest_path(pilot, root), manifest_path(crossmonth, root))
        configs = [pilot, crossmonth]
        for filename in ("eth_crossmonth.json", "sol_crossmonth.json"):
            other = json.loads((root / "configs" / filename).read_text())
            validate(other)
            for key in crossmonth:
                if key not in ("protocol_id", "symbol", "manifest_path"):
                    self.assertEqual(other[key], crossmonth[key], (filename, key))
            wrong_asset = {"request": {key: crossmonth[key] for key in ("symbol", "start", "end")}}
            with self.assertRaisesRegex(ValueError, "different symbol/date range"):
                load(other, root, wrong_asset)
            no_manifest = {key: value for key, value in other.items() if key != "manifest_path"}
            with self.assertRaisesRegex(ValueError, "own manifest_path"):
                validate(no_manifest)
            configs.append(other)
        self.assertEqual(len({manifest_path(c, root) for c in configs}), len(configs))
        self.assertEqual(len({c["protocol_id"] for c in configs}), len(configs))
        wrong_manifest = {"request": {key: pilot[key] for key in ("symbol", "start", "end")}}
        with self.assertRaisesRegex(ValueError, "different symbol/date range"):
            load(crossmonth, root, wrong_manifest)
        too_large = json.loads(json.dumps(crossmonth))
        too_large["end"] = "2026-01-01"
        too_large["splits"]["dev_eval"][1] = "2026-01-01"
        with self.assertRaisesRegex(ValueError, "93 days"):
            validate(too_large)

    def test_aggregation_uses_completed_five_minutes(self):
        frame = pd.DataFrame({"open": np.arange(1, 7), "high": np.arange(1, 7) + 1,
                             "low": np.arange(1, 7) - 0.5, "close": np.arange(1, 7) + 0.5,
                             "volume": np.ones(6)}, index=np.arange(6) * MINUTE_MS)
        result = five_minute_bars(frame)
        self.assertEqual(result.index[0], 5 * MINUTE_MS)
        self.assertEqual(result.iloc[0].close, 5.5)
        self.assertEqual(result.iloc[0].volume, 5)
        self.assertTrue(result.iloc[1].isna().all())

    def test_path_labels_and_ambiguous_exits(self):
        cases = [([[100, 103, 99, 101]], 1, False, 102, 102),
                 ([[100, 101, 97, 99]], -1, False, 98, 98),
                 ([[100, 101, 99, 100.4]], 0, False, 100.4, 100.4),
                 ([[104, 105, 97, 101]], 1, False, 104, 104),
                 ([[100, 103, 97, 101]], np.nan, True, 98, 102)]
        for path, label, ambiguous, long_exit, short_exit in cases:
            result = label_path(np.asarray(path), 100, 102, 98)
            self.assertTrue(np.isnan(result[0]) if np.isnan(label) else result[0] == label)
            self.assertEqual(result[1:4], (ambiguous, long_exit, short_exit))

    def test_strict_partition_checks_full_source_and_max_horizon(self):
        a, b = utc_ms("2025-01-01"), utc_ms("2025-01-02")
        splits = {"train": ["2025-01-01", "2025-01-02"]}
        self.assertEqual(partition(a, a + 5000, b - 1, splits), "train")
        self.assertEqual(partition(a - 1, a + 5000, b - 1, splits), "excluded_boundary")
        self.assertEqual(partition(a, a + 5000, b, splits), "excluded_boundary")

    def test_features_and_sigma_do_not_change_when_future_changes(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "configs/pilot.json").read_text())
        start, end = utc_ms(config["start"]), utc_ms(config["end"])
        index = np.arange(start, end, MINUTE_MS)
        rng = np.random.default_rng(11)
        closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.0003, len(index))))
        opens = np.r_[100, closes[:-1]]
        frame = pd.DataFrame({"open": opens, "high": np.maximum(opens, closes) * 1.0001,
                              "low": np.minimum(opens, closes) * 0.9999, "close": closes,
                              "volume": np.ones(len(index))}, index=index)
        before, sequence1, tab1, _ = build(frame, config)
        cutoff = utc_ms("2025-01-15")
        changed = frame.copy()
        changed.loc[changed.index >= cutoff, ["open", "high", "low", "close"]] *= 2
        after, sequence2, tab2, _ = build(changed, config)
        ids = before[before.decision_time_ms <= cutoff].sample_id
        old_index = before.index[before.sample_id.isin(ids)]
        new_index = after.index[after.sample_id.isin(ids)]
        np.testing.assert_array_equal(sequence1[old_index], sequence2[new_index])
        np.testing.assert_array_equal(tab1[old_index], tab2[new_index])
        np.testing.assert_allclose(before.loc[old_index, "sigma_1m"], after.loc[new_index, "sigma_1m"])

    def test_costs_funding_and_ambiguous_trade_are_not_dropped(self):
        start, end = utc_ms("2025-01-01"), utc_ms("2025-01-02")
        index = np.arange(start, end, MINUTE_MS)
        minutes = pd.DataFrame({"close": np.full(len(index), 100.0)}, index=index)
        funding = pd.DataFrame({"funding_time_ms": [start + MINUTE_MS], "funding_rate": [0.001], "mark_price_proxy": [100.]})
        events = pd.DataFrame([{"sample_id": "x", "decision_time_ms": start, "entry_time_ms": start,
                  "label_end_ms": start + MINUTE_MS, "entry_ref_price": 100.,
                  "exit_long": 98., "exit_short": 102., "ambiguous": True, "exit_kind": "ambiguous"}])
        stats, ledger, curve = backtest(events, np.array([1]), minutes, funding,
                                ["2025-01-01", "2025-01-02"], 5, 0)
        self.assertEqual(stats["trade_count"], 1)
        self.assertEqual(stats["ambiguous_trade_count"], 1)
        self.assertEqual(stats["daily_return_observations"], 1)
        self.assertAlmostEqual(stats["net_return"], -0.02 - 0.00099 - 0.001)
        self.assertAlmostEqual(curve.iloc[-1], ledger.equity_after.iloc[-1])
        short, _, _ = backtest(events, np.array([-1]), minutes, funding,
                              ["2025-01-01", "2025-01-02"], 5, 0)
        self.assertGreater(short["funding_cash_in_initial_equity_units"], 0)
        costly, _, _ = backtest(events, np.array([1]), minutes, funding,
                               ["2025-01-01", "2025-01-02"], 5, 5)
        self.assertLess(costly["net_return"], stats["net_return"])

    def test_probability_order_and_invalid_values(self):
        result = probability_metrics(np.array([-1., 0., 1., np.nan]),
                  np.array([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8], [.3, .4, .3]]))
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["macro_f1"], 1.)
        with self.assertRaises(ValueError):
            probability_metrics(np.array([0]), np.array([[.4, .4, .4]]))


if __name__ == "__main__":
    unittest.main()
