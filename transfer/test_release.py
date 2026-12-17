"""Cross-check the saved results without training or any private data."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).parent / "results"


class ReleaseTests(unittest.TestCase):
    def test_switch_selection(self):
        traces = pd.read_csv(RESULTS / "traces.csv")
        conditions = pd.read_csv(RESULTS / "input_shift.csv")
        rows = traces.merge(
            conditions, on=["frozen", "mode", "scene", "seed"], validate="many_to_one"
        )
        self.assertEqual(len(rows), 3540)
        np.testing.assert_array_equal(
            rows.switch, np.where(rows.warn, rows.broad, rows.joint)
        )

    def test_component_totals(self):
        components = pd.read_csv(RESULTS / "components.csv")
        scores = pd.read_csv(RESULTS / "scores.csv")
        group = ["scene", "frozen", "mode", "method"]
        mse = (
            scores.assign(mse_from_scores=scores.rmse**2)
            .groupby(group)
            .mse_from_scores.mean()
            .reset_index()
        )
        rows = components.merge(mse, on=group, validate="one_to_one")
        self.assertEqual(len(rows), len(components))
        parts = rows[["offset_mse", "gain_mse", "shape_mse", "repeat_mse"]].sum(1)
        np.testing.assert_allclose(parts, rows.mse_from_scores, atol=1e-12)
