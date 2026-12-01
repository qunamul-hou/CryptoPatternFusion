"""Money-path checks: signed funding, execution costs, no trades and corrupt ledgers."""
import unittest

import numpy as np
import pandas as pd

from cpf.costs import decompose
from cpf.data import MINUTE_MS, utc_ms
from cpf.evaluate import backtest


class CostTests(unittest.TestCase):
    def trade(self, direction=1, rate=0.001, slip_bps=2):
        start, end = utc_ms("2025-01-01"), utc_ms("2025-01-02")
        minutes = pd.DataFrame({"close": 100.0}, index=np.arange(start, end, MINUTE_MS))
        funding = pd.DataFrame({"funding_time_ms": [start + MINUTE_MS],
                                "funding_rate": [rate], "mark_price_proxy": [100.0]})
        events = pd.DataFrame([{"sample_id": "x", "decision_time_ms": start,
            "entry_time_ms": start, "label_end_ms": start + MINUTE_MS,
            "entry_ref_price": 100., "exit_long": 101., "exit_short": 99.,
            "ambiguous": False, "exit_kind": "test"}])
        stats, ledger, _ = backtest(events, np.array([direction]), minutes, funding,
                                    ["2025-01-01", "2025-01-02"], 5, slip_bps)
        return stats, ledger

    def test_signed_costs_reconcile_long_and_short(self):
        for direction in (-1, 1):
            for rate in (-0.001, 0.001):
                for slip_bps in (0, 2, 5):
                    with self.subTest(direction=direction, rate=rate, slip_bps=slip_bps):
                        stats, ledger = self.trade(direction, rate, slip_bps)
                        result = decompose(ledger, stats)
                        quantity = 1 / (100 * (1 + direction * slip_bps / 10_000))
                        exit_ref = 100 + direction
                        price = quantity
                        slippage = quantity * slip_bps / 10_000 * (100 + exit_ref)
                        fees = 0.0005 * (1 + quantity * exit_ref * (1 - direction * slip_bps / 10_000))
                        funding = -direction * quantity * 100 * rate
                        for name, expected in (("price_pnl_pp", price), ("fees_pp", fees),
                            ("slippage_pp", slippage), ("funding_pp", funding),
                            ("net_pp", price - slippage - fees + funding)):
                            self.assertAlmostEqual(result[name], 100 * expected)

    def test_empty_ledger_only_accepts_zero_metrics(self):
        stats, ledger = self.trade(direction=0)
        self.assertTrue(ledger.empty)
        self.assertTrue(all(value == 0 for value in decompose(ledger, stats).values()))
        for field, value in (("trade_count", 1), ("net_return", 0.01),
                             ("fees_in_initial_equity_units", 0.01),
                             ("funding_cash_in_initial_equity_units", -0.01)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                decompose(ledger, {**stats, field: value})

    def test_corrupt_money_columns_or_metrics_fail(self):
        stats, ledger = self.trade()
        for column in ("gross_pnl_before_cost", "execution_pnl", "fees", "funding_cash",
                       "net_pnl", "quantity", "equity_before", "equity_after", "entry_exec"):
            changed = ledger.copy()
            changed.loc[0, column] += 0.01
            with self.subTest(column=column), self.assertRaises(ValueError):
                decompose(changed, stats)
        with self.assertRaisesRegex(ValueError, "Missing"):
            decompose(ledger.drop(columns="fees"), stats)
        changed = ledger.copy()
        changed.loc[0, "net_pnl"] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            decompose(changed, stats)
        with self.assertRaisesRegex(ValueError, "stored net_return"):
            decompose(ledger, {**stats, "net_return": stats["net_return"] + 0.01})


if __name__ == "__main__":
    unittest.main()
