"""Small checks for the paired estimand, perturbation IDs and missing data."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import benchmark as b


class BenchmarkTests(unittest.TestCase):
    def test_attenuation_without_loss_of_correlation(self):
        y = np.arange(1.0, 5.0)
        row = b.metrics(y, 0.5 * y)
        self.assertAlmostEqual(row["correlation"], 1.0)
        self.assertAlmostEqual(row["gain"], 0.5)
        self.assertAlmostEqual(row["mae"], 1.25)
        self.assertAlmostEqual(row["bias"], -1.25)
        frozen = b.metrics(np.zeros(4), y)
        self.assertTrue(np.isnan(frozen["gain"]) and np.isnan(frozen["correlation"]))

    def test_task_does_not_select_noise_or_model(self):
        y = np.arange(1.0, 4.0)
        outputs = {
            "raw": np.tile((y + 0.25)[:, None], (1, 3)),
            "switch": np.tile(y[:, None], (1, 3)),
        }
        audit = {
            "warn": True,
            "selection": "broad",
            "clipped_share": 0.07,
            "threshold": 0.04,
            "nearest_rms": 1.0,
        }
        with (
            patch.object(b, "challenge", return_value=("seen", "mask")) as condition,
            patch.object(b, "extract", return_value="features") as extract,
            patch(
                "dynamics_study.__main__.measure", return_value=(outputs, audit)
            ) as measure,
        ):
            for task in ("one", "two"):
                case = {
                    "case": task,
                    "task": task,
                    "family": "test",
                    "posture": "stand",
                    "seed": 77,
                    "view": "sensor",
                }
                row, trace = b.evaluate(case, "rgb", "ids", y)
                condition.assert_called_with("rgb", "ids", 77, "sensor")
                extract.assert_called_with("seen", "mask")
                measure.assert_called_with("features")
                self.assertEqual(row["delta_mae"], -0.25)
                self.assertTrue(row["warn"])
                np.testing.assert_array_equal(trace.reference, y)

    def test_failed_and_incomplete_exports_remain_counted(self):
        data = {
            "task": "synthetic",
            "seed": 7,
            "family": "test",
            "posture": "stand",
            "passed": False,
        }
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for path in (root / "one", root / "two" / "nested"):
                path.mkdir(parents=True)
                (path / "metadata.json").write_text(json.dumps(data))
                data["passed"] = True
            failures = []
            for case in b.discover(root):
                rows, traces, failed = b.worker((case, root, ["clean", "moving"]))
                self.assertEqual((rows, traces), ([], []))
                failures.extend(failed)
            self.assertEqual(
                {row["stage"] for row in failures}, {"metadata", "reference"}
            )
            total, views, groups = b.tables(
                pd.DataFrame(columns=b.SCORE), pd.DataFrame(failures)
            )
            self.assertEqual(int(total.failed.iloc[0]), 4)
            self.assertTrue((views.failed == 2).all())
            self.assertTrue((groups.n == 0).all())
            self.assertTrue(total.switch_mae.isna().all())


if __name__ == "__main__":
    unittest.main()
