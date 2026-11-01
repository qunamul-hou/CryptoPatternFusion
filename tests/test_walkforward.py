import copy
import json
import unittest
from pathlib import Path

import pandas as pd

from cpf.data import manifest_path
from cpf.walkforward import build_plan, date_block_interval


class WalkForwardTests(unittest.TestCase):
    def test_shared_dates_unique_manifests_and_untouched_templates(self):
        root = Path(__file__).resolve().parents[1]
        suite = json.loads((root / "configs/walkforward_local.json").read_text())
        original = copy.deepcopy(suite)
        plan = build_plan(suite, root)
        self.assertEqual(suite, original)
        self.assertEqual(len(plan), 12)
        self.assertEqual(len({manifest_path(p["config"], root) for p in plan}), 12)
        for fold, evaluation in zip(("M1", "M2", "M3", "M4"),
                                    ("2025-03-01", "2025-04-01", "2025-05-01", "2025-06-01")):
            selected = [p["config"] for p in plan if p["fold"] == fold]
            self.assertEqual(len(selected), 3)
            self.assertEqual(len({json.dumps(c["splits"], sort_keys=True) for c in selected}), 1)
            self.assertEqual(selected[0]["splits"]["dev_eval"][0], evaluation)
        base = json.loads((root / "configs/crossmonth.json").read_text())
        self.assertEqual(plan[0]["config"], base)
        enters_holdout = {**suite, "first_train_month": "2025-10-01", "fold_count": 2}
        with self.assertRaisesRegex(ValueError, "2026 holdout"):
            build_plan(enters_holdout, root)

    def test_date_blocks_keep_assets_paired(self):
        # Opposite losses on the same dates must cancel in EVERY synchronized draw.
        rows = []
        for day, value in enumerate((1.0, 10.0, -3.0, 5.0, -7.0), 1):
            for symbol, sign in (("BTCUSDT", 1), ("ETHUSDT", -1)):
                rows.append({"fold": "M1", "symbol": symbol, "date": f"2025-03-{day:02d}",
                             "loss_difference_sum": sign * value, "count": 10})
        result = date_block_interval(pd.DataFrame(rows), 2, 200, 11)
        self.assertEqual(result["pooled_delta_log_loss"], 0.0)
        self.assertEqual(result["ci95_low"], 0.0)
        self.assertEqual(result["ci95_high"], 0.0)
        self.assertEqual(result["evaluation_days"], 5)

    def test_paired_interval_uses_counts_and_stays_reproducible(self):
        rows = []
        for fold in ("M1", "M2"):
            for day, count in enumerate((2, 17, 5, 20, 3), 1):
                rows.append({"fold": fold, "date": f"2025-03-{day:02d}",
                             "loss_difference_sum": 0.2 * count, "count": count})
        frame = pd.DataFrame(rows)
        first = date_block_interval(frame, 2, 200, 11)
        self.assertEqual(first, date_block_interval(frame, 2, 200, 11))
        for key in ("pooled_delta_log_loss", "ci95_low", "ci95_high"):
            self.assertAlmostEqual(first[key], 0.2)
        with self.assertRaises(ValueError):
            date_block_interval(frame, 0, 200, 11)


if __name__ == "__main__":
    unittest.main()
