"""Assemble the activity reel and the two continuously simulated demonstrations."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from tools.review_movies import text, write

from .core import catalog

cv.setNumThreads(1)

# Fixed yaw and clothing give contrast across examples in the showreel only.
SHOW = [
    ("wave", -21, 1),
    ("walk", 54, 2),
    ("drink", -47, 2),
    ("type", 46, 0),
    ("wipe", -28, 1),
    ("brush_teeth", -44, 1),
    ("squat", -46, 0),
    ("clap", -28, 0),
]
MIXES = [
    ("greeting", ["wave", "flap", "clap"], -14, 19),
    ("conversation", ["nod", "explain", "rock", "touch_cheek"], 37, 7),
]
BG = "#0B1C27"
WHITE = "#F3F8FA"
DULL = "#ADC2CE"
MINT = "#6DE5C5"
GOLD = "#FFB469"
RULE = "#264450"
BLUE = "#79BDFB"
DETAILS = {
    "wave": "One hand rises, waves and returns to rest.",
    "walk": "Weight shifts between the feet with each step.",
    "drink": "The wrist turns as the cup approaches the mouth.",
    "type": "Small alternating movements at the keyboard.",
    "wipe": "The hand traces overlapping arcs on the counter.",
    "brush_teeth": "Short wrist movements repeat near the mouth.",
    "squat": "The arms extend as the hips and knees bend.",
    "clap": "Both hands move toward and away from each other.",
}


def frames(path, n):
    reader = cv.VideoCapture(str(path))
    try:
        if not reader.isOpened() or abs(reader.get(cv.CAP_PROP_FPS) - 24) > 0.01:
            raise ValueError(f"Expected a 24 Hz video at {path}")
        for i in range(n):
            ok, b = reader.read()
            if not ok:
                raise ValueError(f"Missing frame {i} in {path}")
            yield Image.fromarray(cv.cvtColor(b, cv.COLOR_BGR2RGB))
        if reader.read()[0]:
            raise ValueError(f"Extra frames in {path}")
    finally:
        reader.release()


def stripe(d, w, h, i, n):
    d.rectangle((0, h - 6, w, h), fill=RULE)
    d.rectangle((0, h - 6, int((i + 1) * w / n) - 1, h), fill=MINT)


def render_studio(root):
    from .studio import render

    for key, angle, wardrobe in SHOW:
        src = root / key
        if not (src / "film").exists():
            render(
                src,
                src / "film",
                yaw=angle,
                wardrobe=wardrobe,
                width=432,
                samples=2,
                threads=2,
            )


def show(root):
    for j, (key, _, _) in enumerate(SHOW):
        folder = root / key
        m = json.loads((folder / "metadata.json").read_text())
        if not m["passed"] or m["task"] != key:
            raise ValueError(key)
        pic = Image.new("RGB", (864, 1100), BG)
        d = ImageDraw.Draw(pic)
        text(d, (34, 44), "SKELETON LAB    /    EVERYDAY MOVEMENT", 22, MINT, True)
        text(
            d,
            (830, 44),
            f"{j + 1:02d}   /   {len(SHOW):02d}",
            22,
            DULL,
            anchor="rm",
            mono=True,
        )
        text(d, (32, 994), m["title"], 37, WHITE, True)
        text(d, (830, 994), m["family"], 22, MINT, True, "rm")
        text(d, (34, 1053), DETAILS[key], 24, DULL)
        for k, img in enumerate(frames(folder / "film" / "clip.mp4", 120)):
            canvas = pic.copy()
            canvas.paste(img.resize((864, 864), Image.Resampling.LANCZOS), (0, 88))
            stripe(ImageDraw.Draw(canvas), 864, 1100, k, 120)
            yield canvas


def mixed(root):
    titles = {c["task"]: c["title"] for c in catalog()}
    titles["transition"] = "Transition"
    for j, (case, actions, _, _) in enumerate(MIXES):
        folder = root / case
        rig = dict(np.load(folder / "rig.npz"))
        info = json.loads((folder / "metadata.json").read_text())
        if (
            not info["passed"]
            or [s["task"] for s in info["segments"] if s["kind"] != "transition"]
            != actions
        ):
            raise ValueError("Unexpected sequence or failed checks")
        t = rig["times"]
        n = len(t)
        seconds = info["duration_s"]
        wrist = rig["sites"][
            :, [list(rig["site_names"]).index(k) for k in ("wrist_l", "wrist_r")]
        ]
        v = np.linalg.norm(np.gradient(wrist, t, axis=0), axis=2)
        top = max(0.5, np.ceil(2 * v.max()) / 2)
        base = Image.new("RGB", (900, 1272), BG)
        d = ImageDraw.Draw(base)
        text(d, (36, 49), "SKELETON LAB   /   CONTINUOUS MOTION", 23, MINT, True)
        text(
            d,
            (862, 49),
            f"{info['posture'] == 'sit' and 'Seated' or 'Standing'}     {j + 1} / 2",
            23,
            DULL,
            True,
            "rm",
        )
        d.line((36, 89, 864, 89), RULE, 2)
        text(d, (37, 914), "3D wrist speed", 28, WHITE, True)
        text(d, (294, 914), "m/s", 23, DULL)
        for off, caption, c in [(530, "Left", MINT), (699, "Right", GOLD)]:
            d.line((off, 914, off + 31, 914), c, 6)
            text(d, (off + 44, 914), caption, 23, c, True)

        def x(a, seconds=seconds):
            return 99 + round(a / seconds * 745)

        def y(val, top=top):
            return 1121 - round(val / top * 142)

        for r in info["segments"]:
            if r["kind"] == "transition":
                d.rectangle((x(r["start"]), 964, x(r["stop"]), 1121), fill="#2A3D4C")
        for level in [0, top / 2, top]:
            d.line((99, y(level), 844, y(level)), RULE, 2)
            text(d, (81, y(level)), f"{level:g}", 21, DULL, anchor="rm")
        for tt in sorted(
            {
                0,
                seconds,
                *[s["start"] for s in info["segments"] if s["kind"] != "transition"],
            }
        ):
            text(d, (x(tt), 1155), f"{tt} s", 21, DULL, anchor="mm")
        for hand, c in enumerate((MINT, GOLD)):
            d.line(
                [(x(tt), y(a)) for tt, a in zip(t, v[:, hand])],
                fill=c,
                width=4,
                joint="curve",
            )
        text(
            d,
            (36, 1215),
            "Labels follow the motion script. Shaded intervals are transitions.",
            22,
            DULL,
        )
        for k, img in enumerate(frames(folder / "preview.mp4", n)):
            a = k / 24
            seg = next(s for s in info["segments"] if s["start"] <= a < s["stop"])
            canvas = base.copy()
            d = ImageDraw.Draw(canvas)
            canvas.paste(img.resize((700, 700), Image.Resampling.LANCZOS), (100, 166))
            text(d, (36, 128), titles[seg["task"]], 32, WHITE, True)
            text(d, (864, 128), f"{a:.2f} s", 25, DULL, anchor="rm", mono=True)
            d.line((x(a), 964, x(a), 1121), WHITE, 2)
            for hand, c in enumerate((MINT, GOLD)):
                X = x(a)
                Y = y(v[k, hand])
                d.ellipse((X - 7, Y - 7, X + 7, Y + 7), c, BG, 2)
            stripe(d, 900, 1272, k, n)
            yield canvas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["studio", "mixed"])
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--render",
        action="store_true",
        help="Render missing Cycles footage from trial rigs",
    )
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh filename")
    if a.kind == "studio":
        if a.render:
            render_studio(a.root)
        write(a.out, 864, 1100, 24, show(a.root))
    else:
        write(a.out, 900, 1272, 24, mixed(a.root))


if __name__ == "__main__":
    main()
