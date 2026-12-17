"""Fast tests with synthetic inputs. Use human.audit for full mechanical replay."""

import io
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from . import OnlineSession, load_model, schedule
from .fit import PROBS, crps, read
from .model import RATE, TASKS, Filter, decode, encode


class TimingTests(unittest.TestCase):
    def test_schedule(self):
        a = schedule(120, 42, "rock")
        self.assertEqual(a[:8], schedule(8, 42, "rock"))
        self.assertEqual(
            a[:8], json.loads(Path(__file__).with_name("example.json").read_text())
        )
        self.assertNotEqual(a, schedule(120, 43, "rock"))
        self.assertEqual(a[0]["task"], "rock")
        self.assertIsNone(a[0]["gap_before_s"])
        self.assertEqual(a[0]["start_s"], 0.0)
        self.assertEqual(len({(e["arms"], e["breadth"]) for e in a}), 1)
        for i, e in enumerate(a):
            self.assertGreater(e["duration_s"], 0.0)
            self.assertAlmostEqual(e["end_s"] - e["start_s"], e["duration_s"])
            if i:
                self.assertGreaterEqual(e["gap_before_s"], 0.0)
                self.assertAlmostEqual(
                    a[i - 1]["end_s"] + e["gap_before_s"], e["start_s"]
                )
            self.assertTrue(2.5 <= e["simulation_s"] <= 20)
            if e["task"] == "rock":
                self.assertTrue(0.56 < e[RATE] < 1.04)
            else:
                self.assertIsNone(e[RATE])

    def test_filter_matches_batch_gaussian_conditioning(self):
        p = {"mean": 1.8, "white": 0.27, "drift": 0.4, "person": 0.31, "rho": 0.85}
        t = np.array([0, 1, 5, 9, 10])
        y = np.array([1.7, 1.2, 1.6, 2.3])
        C = (
            p["person"]
            + p["drift"] * p["rho"] ** abs(t[:, None] - t)
            + np.eye(len(t)) * p["white"]
        )
        filt = Filter(p)
        for i, z in zip(t[:-1], y):
            filt.forecast(i)
            filt.observe(z)
        mu, sd = filt.forecast(t[-1])
        w = np.linalg.solve(C[:-1, :-1], C[:-1, -1])
        self.assertAlmostEqual(mu, p["mean"] + w @ (y - p["mean"]))
        self.assertAlmostEqual(sd**2, C[-1, -1] - w @ C[:-1, -1])

    def test_prediction_side_effects(self):
        p = OnlineSession()
        a = p.predict()
        self.assertAlmostEqual(sum(v["probability"] for v in a.values()), 1.0)
        self.assertEqual(a, p.predict())
        p.observe("rock", 8, rock_proxy_hz=0.89)
        b = p.predict()
        self.assertGreater(b["rock"]["duration_s"][1], a["rock"]["duration_s"][1])
        self.assertGreater(b["rock"][RATE][1], a["rock"][RATE][1])
        self.assertIn("gap_before_s", b["flap"])
        p.observe("rock", 4, gap_before_s=0)
        c = p.predict()
        self.assertGreater(c["rock"]["probability"], b["rock"]["probability"])
        self.assertEqual(a, OnlineSession().predict())

    def test_validation(self):
        for n, task in [(0, None), (-1, None), (1, "walk")]:
            with self.assertRaises(ValueError):
                schedule(n, first=task)
        p = OnlineSession()
        for args in [
            ("rock", 0),
            ("unknown", 1),
            ("flap", 1, 0),
            ("rock", 1, None, 0.1),
            ("both", 1, None, 0.7),
        ]:
            with self.assertRaises(ValueError):
                p.observe(*args)
            self.assertEqual(p.index, 0)

    def test_measurement_gates(self):
        d = pd.DataFrame(
            {
                "participant_id": ["a"] * 4,
                "video_id": ["a", "a", "a", "b"],
                "behavior": ["rock", "rock", "flap_rock", "rock"],
                "start_sec": [1, 4, 8, 4],
                "end_sec": [4, 7, 9, 5],
                "duration_sec": [3, 3, 1, 1],
                "topo_mask_period_reliable": [True, False, True, True],
                "topo_mask_frequency_hz": [0.8, 0.7, 0.6, 1.21],
            }
        )
        z = read(io.StringIO(d.to_csv(index=False)))
        self.assertEqual(z.rate.count(), 1)
        self.assertEqual(z.gap.dropna().tolist(), [0.0, 1.0])
        self.assertEqual(z.task.iloc[2], "both")
        self.assertTrue(z.gap.iloc[[0, 3]].isna().all())
        d.loc[1, ["start_sec", "end_sec"]] = [3, 6]
        with self.assertRaises(ValueError):
            read(io.StringIO(d.to_csv(index=False)))

    def test_roundtrip_and_crps(self):
        for k, x in [
            (RATE, 0.77),
            ("flap", 3.0),
            ("gap_same", 0.0),
            ("gap_switch", 1.0),
        ]:
            self.assertAlmostEqual(decode(k, encode(k, x)), x)
        self.assertAlmostEqual(crps(np.full_like(PROBS, 5.0), 3), 2.0)
        self.assertAlmostEqual(crps(PROBS, 0.5), 1 / 12, places=4)

    def test_prior(self):
        model = load_model()
        self.assertEqual(set(model["alpha"]), set(TASKS))
        self.assertAlmostEqual(sum(model["initial"]), 1.0)
        for p in model["channels"].values():
            self.assertTrue(p["white"] > 0 and min(p["drift"], p["person"]) >= 0)
            self.assertTrue(abs(p["rho"]) < 1)


if __name__ == "__main__":
    unittest.main()
