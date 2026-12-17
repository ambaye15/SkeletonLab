"""Prepare benchmark tables for rendering without a network or local server."""

import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
VIEWS = ("pooled", "clean", "sensor", "moving", "unseen", "compound")


def load(path):
    with (ROOT / path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    out = ASSETS / "data"
    out.mkdir(parents=True, exist_ok=True)
    for src in [
        "everyday/study/" + n + ".csv"
        for n in (
            "by_view",
            "catalog",
            "mechanics",
            "matched_controls",
            "regions",
            "scores",
            "sequence_segments",
        )
    ] + ["study_v2/confirm_summary.csv", "dense/results.csv", "Skeleton_Lab_Study.pdf"]:
        shutil.copyfile(ROOT / src, out / Path(src).name)
    (ASSETS / "videos").mkdir(exist_ok=True)
    for video in sorted((ROOT / "media").glob("Skeleton_Lab_*.mp4")):
        shutil.copyfile(video, ASSETS / "videos" / video.name)
    daily = load("everyday/study/by_view.csv")
    data = {}
    for panel in ("both", "A", "B"):
        data[panel] = {
            r["view"]: [float(r["dis_mae"]), float(r["adaptive_mae"])]
            for r in daily
            if r["panel"] == panel and r["scope"] == "everyday"
        }
    confirm = {
        (r["views"], r["method"]): float(r["mae"])
        for r in load("study_v2/confirm_summary.csv")
        if r["task"] == "all"
    }
    data["confirmation"] = {
        v: [confirm["all" if v == "pooled" else v, m] for m in ("raw", "switch")]
        for v in VIEWS
    }
    assert all(set(d) == set(VIEWS) for d in data.values())
    (ASSETS / "metrics.js").write_text(
        "window.SL_METRICS="
        + json.dumps(data, allow_nan=False, separators=(",", ":"))
        + ";\n"
    )


if __name__ == "__main__":
    main()
