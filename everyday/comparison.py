"""Play the nearest same-posture everyday controls beside two flapping programs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from tools.review_movies import text, write

from .reels import BG, DULL, GOLD, MINT, RULE, WHITE, frames

PAIR_TITLES = {
    "flap": "Standing hand flapping",
    "wipe": "Wiping a counter",
    "seated_flap": "Seated hand flapping",
    "explain": "Explaining with gestures",
}


def chart(d, y, data, label, top):
    text(d, (38, y), label, 32, WHITE, True)
    text(d, (926, y), "5 s mean", 23, DULL, anchor="rm")
    for j, c in enumerate((MINT, GOLD)):
        text(
            d,
            (925, y + 65 + 64 * j),
            f"{np.mean(data[j]):.4f}",
            30,
            c,
            True,
            "rm",
            True,
        )
    for val in (0, top / 2, top):
        h = y + 167 - round(119 * val / top)
        text(d, (98, h), f"{val:g}", 21, DULL, anchor="rm")
        d.line((110, h, 751, h), RULE, 2)
    for j, c in enumerate((MINT, GOLD)):
        line = [
            (110 + round(641 * i / 60), y + 167 - round(119 * val / top))
            for i, val in enumerate(data[j])
            if np.isfinite(val)
        ]
        d.line(line, fill=c, width=4, joint="curve")
    for sec in range(6):
        text(
            d,
            (110 + round(641 * sec / 5), y + 195),
            str(sec) + " s",
            19,
            DULL,
            anchor="mm",
        )


def comparisons(root):
    daily = pd.read_csv(root / "regions" / "frames.csv")
    controls = pd.read_csv(root / "study" / "matched_controls.csv")
    for j, ref in enumerate(("flap", "seated_flap")):
        best = controls[
            (controls.seed == 42)
            & (controls.reference == ref)
            & (controls["rank"] == 1)
        ]
        names = (ref, best.everyday.item())
        curves = [daily[daily.case == ("A/" + k)].sort_values("pair") for k in names]
        tracks = []
        master = Image.new("RGB", (960, 1300), BG)
        d = ImageDraw.Draw(master)
        text(d, (36, 43), "SKELETON LAB    /    MATCHED MOVEMENTS", 22, MINT, True)
        text(d, (922, 43), f"0{j + 1} / 02", 23, DULL, True, "rm", True)
        text(d, (36, 109), "How much does the whole body tell us?", 38, WHITE, True)
        for i, key in enumerate(names):
            text(
                d,
                (248 + 464 * i, 181),
                PAIR_TITLES[key],
                27,
                [MINT, GOLD][i],
                True,
                "mm",
            )
            d.rectangle((24 + 464 * i, 216, 471 + 464 * i, 222), fill=[MINT, GOLD][i])
        text(d, (35, 708), "Measurement rate     12 Hz", 23, DULL)
        text(d, (925, 708), "½ speed", 23, DULL, True, "rm")
        d.line((35, 745, 925, 745), RULE, 2)
        for top, key, label, y in (
            (0.05, "whole_p75", "Whole body", 789),
            (1.0, "hands_p75", "Hands", 1030),
        ):
            data = [a[key].to_numpy() for a in curves]
            if any(
                len(a) != 59 or not np.isfinite(a).all() or (a > top).any()
                for a in data
            ):
                raise ValueError("Check coverage and chart limits")
            chart(d, y, data, label, top)
            tracks.append((y, top, data))
        text(
            d,
            (36, 1270),
            "Visible body heights per second   •   75th percentile within each region",
            23,
            DULL,
        )
        streams = [frames(root / "panel" / "A" / k / "preview.mp4", 120) for k in names]
        for n, pair in enumerate(zip(*streams, strict=True)):
            for step in range(2):
                f = master.copy()
                d = ImageDraw.Draw(f)
                for i, img in enumerate(pair):
                    f.paste(
                        img.resize((448, 448), Image.Resampling.LANCZOS),
                        (24 + 464 * i, 223),
                    )
                t = (2 * n + step) / 48.0
                for y, top, data in tracks:
                    x = 110 + round(641 * t / 5)
                    d.line((x, y + 47, x, y + 167), WHITE, 2)
                    if 12 * t <= 58:
                        for i, c in enumerate((MINT, GOLD)):
                            val = np.interp(12 * t, np.arange(59), data[i])
                            h = y + 167 - round(119 * val / top)
                            d.ellipse((x - 7, h - 7, x + 7, h + 7), c, BG, 2)
                yield f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    write(args.output, 960, 1300, 24, comparisons(args.root))


if __name__ == "__main__":
    main()
