"""Checks for anatomy, support, units and boundaries in everyday.regions."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dynamics_study.observe import truth

from .regions import analyze, owner_labels, segments, surface_stats

BONES = np.array(
    [
        "world",
        "base",
        "torso",
        "headbody",
        "upperarm_l",
        "forearm_l",
        "handbody_l",
        "upperarm_r",
        "forearm_r",
        "handbody_r",
        "thighbody_l",
        "shinbody_l",
        "foot_l",
        "thighbody_r",
        "shinbody_r",
        "foot_r",
    ]
)


def rig_data(movement="flap"):
    t = np.arange(24) / 24.0
    xyz = np.zeros((len(t), 4, 3))
    angle = np.radians(30 * t)
    xyz[:, 1, 1] = np.cos(angle)
    xyz[:, 1, 2] = np.sin(angle)
    xyz[:, 2, 0] = t
    xyz[:, 3, 0] = -1.0
    pos = np.zeros((len(t), 16, 3))
    pos[:, 6] = xyz[:, 2]
    pos[:, 9] = xyz[:, 3]
    return {
        "movement": movement,
        "times": t,
        "fps": 24,
        "bones": BONES,
        "sites": xyz,
        "site_names": np.array(["root", "chest", "wrist_l", "wrist_r"]),
        "pos": pos,
    }


class RegionTests(unittest.TestCase):
    def test_anatomical_attachments_for_both_meshes(self):
        for pose in ("flap", "rock"):
            a = owner_labels(rig_data(pose))
            self.assertEqual(len(a), 36)
            self.assertTrue(np.all(a[16:24] == "handbody_l"))
            self.assertTrue(np.all(a[24:32] == "handbody_r"))
            self.assertTrue(np.all(a[32:] == "headbody"))

    def test_same_height_and_missing_region(self):
        ids = np.zeros((3, 160, 160), np.uint8)
        ids[:, 30:130, 60:100] = 2
        # Left hand appears on the image right. The uppermost pixel has no valid flow.
        ids[:, 10, 125] = 16
        ids[:, 15, 125] = 6
        ids[:, 15, 30] = 25
        flow = np.zeros((2, 160, 160, 2), np.float32)
        flow[:, 15, 125] = [3, 4]
        valid = ids[:-1] > 0
        valid[:, 10] = False
        valid[1, 15, 125] = False
        table = surface_stats(ids, flow, valid, owner_labels(rig_data()))
        np.testing.assert_array_equal(table.whole_p75, truth(ids, flow, valid)[:, 0])
        self.assertEqual(table.height_px[0], 120)
        self.assertAlmostEqual(table.left_hand_p75[0], 0.5)
        self.assertEqual(table.right_hand_p75[0], 0.0)
        self.assertEqual(table.left_hand_pixels[1], 0)
        self.assertTrue(np.isnan(table.left_hand_p75[1]))
        self.assertTrue(table.head_p75.isna().all())

    def test_segment_paths_and_inclination(self):
        events = [
            {"task": "reach", "start": 0.0, "stop": 0.5},
            {"task": "return", "start": 0.5, "stop": 1.0},
        ]
        meta = {
            "task": "sequence",
            "duration_s": 1.0,
            "family": "test",
            "posture": "stand",
            "seed": 1,
            "segments": events,
            "passed": True,
        }
        rig = rig_data()
        with TemporaryDirectory() as d:
            path = Path(d)
            (path / "metadata.json").write_text(json.dumps(meta))
            np.savez(path / "rig.npz", **rig)
            ids = np.full((12, 160, 160), 2, np.uint8)
            np.savez(
                path / "reference.npz",
                ids=ids,
                flow=np.zeros((11, 160, 160, 2), np.float32),
                valid=ids[:-1] > 0,
                times=rig["times"][::2],
            )
            frames, kin, clip, rows = analyze(path, path)
        self.assertEqual(frames.segment_task.tolist(), ["reach"] * 6 + ["return"] * 5)
        self.assertEqual([row["pairs"] for row in rows], [6, 5])
        self.assertAlmostEqual(clip["left_wrist_path_m"], 23 / 24.0)
        self.assertAlmostEqual(
            sum(row["left_wrist_path_m"] for row in rows), clip["left_wrist_path_m"]
        )
        self.assertEqual(clip["right_wrist_speed_m_s"], 0.0)
        self.assertAlmostEqual(clip["left_wrist_speed_m_s"], 1.0)
        self.assertAlmostEqual(clip["trunk_flexion_range_deg"], 30 * 23 / 24.0)
        self.assertTrue(np.isnan(kin.left_wrist_speed_m_s.iloc[-1]))
        self.assertEqual(clip["head_coverage"], 0.0)
        self.assertTrue(np.isnan(clip["head_p75_mean"]))
        events[1]["start"] = 0.4
        with self.assertRaises(ValueError):
            segments(meta, rig["times"])
