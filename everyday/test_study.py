"""Consistency checks on the released comparison data."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from .summarize import REFERENCE, VIEWS, matched

STUDY = Path(__file__).parent / "study"


class StudyTest(unittest.TestCase):
    def test_matching_is_order_invariant_and_posture_specific(self):
        traces = []
        for task, posture, values in [
            ("flap", "stand", np.arange(59)),
            ("same", "stand", np.arange(59)[::-1]),
            ("shifted", "stand", np.arange(59) + 1),
            ("other", "sit", np.arange(59)),
        ]:
            traces.append(
                pd.DataFrame(
                    {
                        "task": task,
                        "posture": posture,
                        "seed": 7,
                        "family": REFERENCE if task == "flap" else "control",
                        "whole_p75": values,
                    }
                )
            )
        controls = matched(pd.concat(traces, ignore_index=True))
        self.assertEqual(controls.everyday.tolist(), ["same", "shifted"])
        self.assertEqual(controls.whole_w1.tolist(), [0.0, 1.0])

    def test_complete_pairs(self):
        table = pd.read_csv(STUDY / "scores.csv")
        audit = pd.read_csv(STUDY / "mechanics.csv")
        self.assertTrue(audit.passed.all())
        self.assertTrue(audit.zero_root_assistance.all())
        self.assertEqual(set(table.case), set(audit.case))
        self.assertEqual(len(audit), 120)
        self.assertEqual(len(table), 600)
        self.assertFalse(table.duplicated(["case", "view"]).any())
        self.assertEqual(set(table["view"]), VIEWS)
        self.assertTrue((table.pairs == 59).all())
        self.assertTrue(np.isfinite(table[["dis_mae", "switch_mae"]]).all().all())

    def test_summary_and_segments(self):
        table = pd.read_csv(STUDY / "scores.csv")
        pooled = (
            pd.read_csv(STUDY / "by_view.csv")
            .query("scope=='everyday' and panel=='both' and view=='pooled'")
            .iloc[0]
        )
        tasks = table[table.family != REFERENCE]
        self.assertEqual(pooled.cases, len(tasks))
        self.assertAlmostEqual(pooled.adaptive_mae, tasks.switch_mae.mean(), places=8)
        self.assertAlmostEqual(pooled.dis_mae, tasks.dis_mae.mean(), places=8)
        segments = pd.read_csv(STUDY / "sequence_segments.csv")
        self.assertEqual(
            segments.groupby("case").pairs.sum().to_dict(),
            {"greeting": 203, "conversation": 275},
        )
