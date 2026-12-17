"""Compile a standalone interactive replay of the confirmation panel. Visuals are sampled from the tested arrays."""

from pathlib import Path
import argparse, cv2 as cv, numpy as np, pandas as pd, json, base64
from .extension import FOLLOW, challenge
from .fit import D
from concurrent.futures import ProcessPoolExecutor


def stills(seq):
    strip = np.vstack([np.hstack(seq[i : i + 10]) for i in range(0, len(seq), 10)])
    return base64.b64encode(
        cv.imencode(".webp", strip, [cv.IMWRITE_WEBP_QUALITY, 74])[1]
    ).decode()


def build(job):
    root, i = job
    cv.setNumThreads(1)
    f = root / "sheets" / f"{i}.json"
    if f.exists():
        return
    a = dict(np.load(root / "replay" / f"{i}.npz"))
    b = a["frames"]
    m = (a["ids"] > 0).astype("uint8")
    ex = {}
    for name in FOLLOW:
        images, ms = challenge(b, m, i, name)
        # Include visible mask outlines as static overlay paths.
        curves = []
        for mask in ms:
            parts = cv.findContours(mask.copy(), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[
                0
            ]
            curves.append(
                [
                    cv.approxPolyDP(q, 1.1, True).reshape(-1, 2).tolist()
                    for q in parts
                    if cv.contourArea(q) > 7
                ]
            )
        ex[name] = [stills(images), curves]
    vectors = []
    for v, ok in zip(a["flow"], a["valid"]):
        y, x = np.where(ok[::7, ::7])
        y *= 7
        x *= 7
        vectors.append(
            np.rint(np.column_stack([x, y, v[y, x] * 100])).astype(int).tolist()
        )
    f.write_text(json.dumps([ex, vectors], separators=(",", ":")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--all", action="store_true")
    p.add_argument("--sheets-only", action="store_true")
    a = p.parse_args()
    root = a.root
    (root / "sheets").mkdir(exist_ok=True)
    ids = list(range(240, 312 if a.all else 249))
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(build, [(root, i) for i in ids]))
    if a.sheets_only:
        return
    df = pd.read_csv(D / "confirm_scores.csv")
    h = pd.read_csv(D / "confirm_support.csv")
    params = pd.read_csv(D / "confirm.csv").set_index("id")
    models = ["switch", "joint", "broad", "accuracy", "no_loop", "raw"]
    t = dict(np.load(D / "confirm_traces.npz"))
    out = []
    for i in ids:
        ex, v = json.loads((root / "sheets" / f"{i}.json").read_text())
        entry = dict(
            id=i,
            task=params.loc[i, "task"],
            yaw=round(params.loc[i, "yaw"]),
            style=params.loc[i, "style"][4:],
            views={},
            vectors=v,
            ref=t["truth"][i - 240, :, 0].astype(float).round(6).tolist(),
        )
        for j, q in enumerate(FOLLOW):
            r = h[(h.id == i) & (h.view == q)].iloc[0]
            view = dict(
                img=ex[q][0],
                mask=ex[q][1],
                warn=bool(r.warn),
                missing=int(r.missing),
                share=round(r.clipped_share * 100, 2),
                models={},
            )
            for model in models:
                z = df[(df.id == i) & (df.view == q) & (df.method == model)].iloc[0]
                view["models"][model] = dict(
                    line=t[model][i - 240, j, :, 0].astype(float).round(6).tolist(),
                    **{
                        k: round(z[k], 6)
                        for k in ["mae", "gain", "sd_error", "correlation", "h1_error"]
                    },
                )
            entry["views"][q] = view
        out.append(entry)
    summary = pd.read_csv(D / "confirm_summary.csv")
    stats = summary[(summary.task == "all")].round(6).to_dict("records")
    src = Path(__file__).with_name("replay.tpl").read_text()
    if a.all:
        src = src.replace(
            "the first nine motions, three per task", "all 72 confirmation motions"
        )
    Path("Skeleton_Lab_Replay.html").write_text(
        src.replace("DATA_HERE", json.dumps(out, separators=(",", ":"))).replace(
            "STATS_HERE", json.dumps(stats)
        )
    )


if __name__ == "__main__":
    main()
