"""Flag input shifts relative to the fixed estimators' original training design.

Exploratory quality control, applied after inspecting aggregate model failures.
A low score is not an accuracy guarantee. The switch uses this flag to select a constituent model for the whole clip.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "study_v2"


def feature_names():
    """Coordinate order produced by dynamics_study.observe.one."""
    regions = ("all", "lower_x", "higher_x")
    names = [r + "_speed_75" for r in regions]
    descriptors = [
        "speed_25",
        "speed_50",
        "speed_88",
        "speed_95",
        "speed_99",
        "speed_sd",
        "mean_u",
        "mean_v",
        "sd_u",
        "sd_v",
        "brightness_diff",
        "warped_residual",
    ]
    names += [r + "_" + term for r in regions for term in descriptors]
    names += [
        "background_speed",
        "interior_speed_75",
        "boundary_speed_75",
        "background_difference",
        "background_residual",
        "mask_xor_fraction",
        "mask_area_change",
        "retained_fraction",
        "mask_fraction",
        "relative_height",
        "brightness_mean",
        "brightness_sd",
        "brightness_shift",
        "camera_deviation",
        "camera_failure",
    ]
    return names


class Support:
    """Compare one clip to the fixed training and validation design."""

    def __init__(self, folder=BASE):
        with np.load(folder / "measurements.npz") as data:
            x = data["x"]
        with np.load(folder / "static.npz") as data:
            static = data["x"]
        train = np.vstack((x[:132, :3], static[:12])).reshape(-1, 59, 54)
        self.mean = train.astype(float).mean((0, 1)).astype(np.float32)
        self.sd = train.astype(float).std((0, 1), ddof=1).clip(1e-5).astype(np.float32)
        if (folder / "joint.npz").is_file():
            with np.load(folder / "joint.npz") as weights:
                np.testing.assert_allclose(weights["202_mu"], self.mean, atol=1e-5)
                np.testing.assert_allclose(weights["202_sd"], self.sd, atol=1e-5)
                self.mean, self.sd = weights["202_mu"], weights["202_sd"]
        self.train = self.standardized(train).clip(-5, 5).mean(1)
        validation = x[132:168, :3].reshape(-1, 59, 54)
        self.comparison = pd.DataFrame([self.row(v) for v in validation])
        self.threshold = self.comparison["clipped_share"].max()

    def standardized(self, x):
        if (
            x.ndim not in (2, 3)
            or x.shape[-1] != len(self.mean)
            or x.size == 0
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected finite, non-empty T by F features or a batch")
        return (np.asarray(x, dtype=np.float32) - self.mean) / self.sd

    def row(self, x):
        if x.ndim != 2:
            raise ValueError("Expected a single T by F observation")
        standardized = self.standardized(x)
        distance = np.sqrt(
            ((self.train - standardized.clip(-5, 5).mean(0)) ** 2).mean(1)
        )
        return {
            "nearest_rms": float(distance.min()),
            "clipped_share": float((np.abs(standardized) > 5).mean()),
        }

    def check(self, x):
        row = self.row(x)
        return {
            **row,
            "threshold": float(self.threshold),
            "warn": bool(row["clipped_share"] > self.threshold),
        }

    def baseline(self):
        return pd.DataFrame(
            [
                {"stat": stat, **self.comparison.quantile(q).to_dict()}
                for stat, q in [("median", 0.50), ("p95", 0.95), ("maximum", 1.0)]
            ]
        )

    def attribution(self, folder=BASE):
        """Fraction of entries clipped per named input among original test views."""
        with np.load(folder / "measurements.npz") as data:
            x, views = data["x"][168:240], data["views"]
        scores = {
            view: (np.abs(self.standardized(x[:, i])) > 5).mean((0, 1))
            for i, view in enumerate(views)
        }
        return pd.DataFrame({"feature": feature_names(), **scores})

    def audit(self, folder=BASE):
        """No test clip participates in computing the cutoff."""
        with np.load(folder / "measurements.npz") as d:
            x, views = d["x"], d["views"]
        with np.load(folder / "static.npz") as d:
            static = d["x"]
        rows = []
        for group, bank in [
            ("validation", x[132:168, :3]),
            ("test", x[168:240]),
            ("static_test", static[12:24]),
        ]:
            for name, clips in zip(
                views[: bank.shape[1]], np.swapaxes(bank, 0, 1), strict=True
            ):
                results = pd.DataFrame([self.check(clip) for clip in clips])
                share = results["clipped_share"]
                rows.append(
                    {
                        "split": group,
                        "view": name,
                        "clips": len(clips),
                        "minimum": share.min(),
                        "median": share.median(),
                        "maximum": share.max(),
                        "threshold": self.threshold,
                        "warnings": int(results["warn"].sum()),
                    }
                )
        return pd.DataFrame(rows)


@lru_cache(1)
def _support():
    return Support()


def flag(features):
    """Get the descriptive clip warning using observed features only."""
    return _support().check(np.asarray(features))
