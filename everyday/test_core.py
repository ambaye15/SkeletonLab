"""Integration checks for the daily activity suite."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .__main__ import create
from .core import catalog, setup, simulate
from .restore import rebuild


class ActivityTest(unittest.TestCase):
    def test_catalog(self):
        rows = catalog()
        names = {r["task"] for r in rows}
        self.assertEqual(len(names), len(rows))
        self.assertTrue(
            {"wave", "drink", "walk", "rock", "flap", "stack_blocks", "sit_down"}
            <= names
        )
        self.assertGreaterEqual(
            sum(r["family"] != "Reference patterns" for r in rows), 56
        )
        self.assertTrue(
            all(r["title"] and r["family"] and r["description"] for r in rows)
        )

    def test_drink_occlusion_and_replay(self):
        with TemporaryDirectory() as temp:
            src = Path(temp) / "drink"
            dst = Path(temp) / "replay"
            m = create("drink", src, no_video=True, view="moving")
            self.assertTrue(m["passed"])
            self.assertTrue(m["mechanics"]["zero_root_assistance"])
            self.assertIn("tumbler", m["props"])
            with np.load(src / "rig.npz") as rig:
                self.assertEqual(len(rig["times"]), 120)
                self.assertEqual(rig["prop_pose"].shape, (len(m["props"]), 120, 4, 4))
            rebuild((src, dst))
            with (
                np.load(src / "reference.npz") as ref,
                np.load(dst / "reference.npz") as replay,
            ):
                self.assertEqual(ref["clean"].shape, (60, 160, 160, 3))
                self.assertEqual(ref["flow"].shape, (59, 160, 160, 2))
                self.assertTrue(np.any(ref["prop_ids"] > 0))
                self.assertFalse(np.any((ref["prop_ids"] > 0) & (ref["ids"] > 0)))
                self.assertFalse(np.any(ref["valid"][ref["ids"][:-1] == 0]))
                self.assertTrue(np.all(ref["valid"].sum((1, 2)) > 0))
                for key in ref.files:
                    np.testing.assert_array_equal(ref[key], replay[key])

    def test_chair_loading(self):
        _, meta = simulate("rise_sit")
        m = meta["mechanics"]
        self.assertTrue(meta["passed"] and m["transfer_verified"])
        a, b, c = m["seat_load_median_n"]
        self.assertGreater(min(a, c), 40)
        self.assertLess(b, 5)

    def test_mix(self):
        robot, meta = setup(["wave", "flap", "clap"], 42, "r", 1.0, 1.0)
        self.assertEqual(meta["duration_s"], 17)
        self.assertEqual(
            [s["task"] for s in meta["segments"]],
            ["wave", "transition", "flap", "transition", "clap"],
        )
        for t in (5.0, 6.0, 11.0, 12.0):
            self.assertLess(
                np.max(np.abs(robot.f(t + 1.0e-4) - robot.f(t - 1.0e-4))), 0.01
            )
        for tasks in (["drink", "rock"], ["wave", "nod"], ["unknown"], []):
            with self.assertRaises(ValueError):
                setup(tasks, 42, "r", 1.0, 1.0)

    def test_reproducible(self):
        a, _ = setup(["wave"], 91, "r", 1.0, 1.0)
        b, _ = setup(["wave"], 91, "r", 1.0, 1.0)
        c, _ = setup(["wave"], 91, "l", 1.0, 1.0)
        t = np.linspace(0, 5, 51)
        np.testing.assert_array_equal(a.f(t), b.f(t))
        self.assertGreater(abs(a.f(t) - c.f(t)).max(), 0.1)
