from .motion import Case
from .targets import TASKS
from .bundle import write_clip
from .evaluate import evaluate
from dataclasses import replace
from pathlib import Path
import cv2, sys


def preset(task):
    rate, amp = {
        "rock": (0.88, 14),
        "flap": (1.73, 19),
        "seated_flap": (1.73, 19),
        "both": (0.96, 13),
        "hands": (2.33, 15),
        "walk": (1.02, 23),
        "desk": (1.36, 15),
        "reach": (0.78, 14),
        "wave": (1.44, 21),
        "turn": (0.68, 26),
        "idle": (0.62, 8),
    }[task]
    return Case(
        movement=task,
        seconds=5,
        fps=18,
        rate=rate,
        amplitude=amp,
        width=256,
        height=224,
        view=42 if task in ("desk", "rock", "both", "reach") else 25,
        room="studio",
        variation=0.68,
        seed=37,
    )


def render(i, root):
    cv2.setNumThreads(1)
    if i in ("clean", "crossing", "shadow", "sway"):
        c = replace(
            preset("flap"),
            passer=i == "crossing",
            lighting="moving_shadow" if i == "shadow" else "steady",
            camera_sway_px=4.0 if i == "sway" else 0.0,
        )
        renderer = "blender"
    else:
        c = preset(i)
        renderer = "fast"
    out = write_clip(c, Path(root) / i, renderer)
    a = evaluate(out)
    if i == "sway":
        evaluate(out, camera="ransac_similarity")
    print(i, [v["dis_true_mask"] for v in a["profiles"]], flush=True)


if __name__ == "__main__":
    for i in sys.argv[2:] or [*TASKS, "clean", "crossing", "shadow", "sway"]:
        render(i, sys.argv[1])
