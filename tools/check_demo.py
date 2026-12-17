"""Offline Pages integrity check. Run python -m tools.check_demo from the repo root.

Uses only the standard library. Checks media containers and published numerical
summaries, without decoding video or rerunning the image estimators.
"""

import base64
import csv
import json
import math
from html.parser import HTMLParser
from pathlib import Path
from statistics import fmean, quantiles
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
STUDY = ROOT / "everyday" / "study"
TASKS = {"flap", "rock", "both", "wipe", "walk", "quiet_stand"}
VIEWS = {"clean", "sensor", "moving", "unseen", "compound"}


def check(ok, label):
    if not ok:
        raise ValueError(f"Demo check failed for {label}")


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def close(actual, expected, label):
    # The study CSVs use ten significant digits.
    check(
        finite(actual)
        and math.isclose(actual, float(expected), rel_tol=1e-7, abs_tol=2e-9),
        f"{label} ({actual} vs {expected})",
    )


def payload(name):
    path = DOCS / "assets" / (name + ".js")
    src = path.read_text(encoding="utf-8").strip()
    prefix = f"window.SL_{name.upper()}="
    check(src.startswith(prefix) and src.endswith(";"), path)

    def invalid(token):
        raise ValueError(f"{path} contains invalid JSON constant {token}")

    return json.loads(src[len(prefix) : -1], parse_constant=invalid)


def rows(name):
    path = STUDY / (name + ".csv")
    published = DOCS / "assets" / "data" / path.name
    check(published.read_bytes() == path.read_bytes(), published)
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def webp(uri, label):
    prefix, _, data = uri.partition(",")
    if uri.startswith("assets/sheets/"):
        check(Path(uri).parent == Path("assets/sheets"), label)
        buf = (DOCS / uri).read_bytes()
    else:
        check(prefix == "data:image/webp;base64", label)
        buf = base64.b64decode(data, validate=True)
    check(
        len(buf) > 20
        and buf[:4] == b"RIFF"
        and buf[8:15] == b"WEBPVP8"
        and int.from_bytes(buf[4:8], "little") == len(buf) - 8,
        label,
    )


def catalog_check():
    items = payload("catalog")
    catalog = {row["task"]: row for row in rows("catalog")}
    regions = {row["case"]: row for row in rows("regions")}
    check(
        len(items) == len(catalog) == 60 and {r["id"] for r in items} == set(catalog),
        "catalog task IDs",
    )
    for item in items:
        task = item["id"]
        for field in ("title", "family", "posture", "description", "props", "mixable"):
            check(str(item[field]) == catalog[task][field], f"{task}/{field}")
        webp(item["thumbnail"], f"{task}/thumbnail")
        check(item["video"] == f"assets/clips/{task}.mp4", f"{task}/video")
        clip = (DOCS / item["video"]).read_bytes()
        check(
            clip[4:8] == b"ftyp" and b"moov" in clip and b"mdat" in clip, item["video"]
        )
        row = regions["A/" + task]
        for region in ("whole", "hands", "trunk"):
            label = f"{task}/{region}"
            values = [x for x in item[region] if x is not None]
            check(len(item[region]) == int(row["pairs"]) == 59, label)
            check(
                len(values) == int(row[region + "_pairs"])
                and all(finite(x) and x >= 0 for x in values),
                label,
            )
            close(fmean(values), row[region + "_p75_mean"], label + " mean")
            p95 = quantiles(values, n=20, method="inclusive")[-1]
            close(p95, row[region + "_p75_p95"], label + " p95")
    return {item["id"]: item["whole"] for item in items}


def trial_check(reference):
    trials = payload("trials")
    scores = {(r["case"], r["view"]): r for r in rows("scores")}
    check(set(trials) == TASKS, "trial tasks")
    for task, views in trials.items():
        check(set(views) == VIEWS, task + " views")
        for view, trial in views.items():
            label = f"{task}/{view}"
            score = scores["A/" + task, view]
            webp(trial["img"], label)
            masks = trial["mask"]
            check(len(masks) == 60 and all(masks), label + " masks")
            for frame in masks:
                for ring in frame:
                    check(
                        len(ring) >= 3
                        and all(
                            len(p) == 2
                            and all(type(x) is int and 0 <= x <= 160 for x in p)
                            for p in ring
                        ),
                        label + " mask polygon",
                    )
            check(
                trial["model"] == score["selection"]
                and trial["warn"] is (score["warn"] == "True"),
                label + " routing",
            )
            ref = trial["ref"]
            check(
                len(ref) == int(score["pairs"]) == 59 and ref == reference[task],
                label + " reference",
            )
            close(fmean(ref), score["reference_mean"], label + " reference mean")
            for key, column in (("dis", "dis"), ("adaptive", "switch")):
                trace = trial[key]
                where = label + "/" + key
                check(
                    len(trace) == 59 and all(finite(x) and x >= 0 for x in trace), where
                )
                close(fmean(trace), score[column + "_mean"], where + " mean")
                mae = fmean(abs(x - y) for x, y in zip(trace, ref))
                close(mae, score[column + "_mae"], where + " trace MAE")
                close(trial[key + "Mae"], score[column + "_mae"], where + " shown MAE")


def dense_check():
    dense = payload("dense")
    check(set(dense) == {"flap", "rock", "wipe"}, "dense tasks")
    for task, views in dense.items():
        check(set(views) == {"clean", "unseen"}, task + " dense views")
        for view, data in views.items():
            label = f"{task}/{view} dense"
            webp(data["img"], label)
            for key in ("dis", "blend"):
                check(finite(data[key]) and data[key] >= 0, label + " " + key)
            check(len(data["vectors"]) == 59, label + " pair count")
            for i, vectors in enumerate(data["vectors"]):
                check(
                    vectors
                    and all(
                        len(v) == 8
                        and all(map(finite, v))
                        and all(x in range(0, 160, 6) for x in v[:2])
                        for v in vectors
                    ),
                    f"{label} pair {i}",
                )


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.local_files = 0
        self.missing = []

    def handle_starttag(self, tag, attrs):
        for attr, value in attrs:
            if attr not in {"src", "href", "poster", "data-src"} or not value:
                continue
            url = urlsplit(value)
            if url.scheme or url.netloc or not url.path:
                continue
            path = (DOCS / unquote(url.path)).resolve()
            if (
                DOCS not in path.parents
                or not path.is_file()
                or not path.stat().st_size
            ):
                self.missing.append(value)
            self.local_files += 1


def main():
    metrics = payload("metrics")
    for item in rows("by_view"):
        if item["scope"] == "everyday":
            for j, key in enumerate(("dis_mae", "adaptive_mae")):
                close(
                    metrics[item["panel"]][item["view"]][j],
                    item[key],
                    "daily benchmark",
                )
    with (ROOT / "study_v2/confirm_summary.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["task"] != "all" or row["method"] not in ("raw", "switch"):
                continue
            k = "pooled" if row["views"] == "all" else row["views"]
            if k in VIEWS or k == "pooled":
                close(
                    metrics["confirmation"][k][int(row["method"] == "switch")],
                    row["mae"],
                    "confirmation benchmark",
                )
    check(len(list((DOCS / "assets/videos").glob("*.mp4"))) == 6, "guide video count")
    for film in (DOCS / "assets/videos").glob("*.mp4"):
        check(film.read_bytes() == (ROOT / "media" / film.name).read_bytes(), film)
    reference = catalog_check()
    trial_check(reference)
    dense_check()
    parser = Assets()
    parser.feed((DOCS / "index.html").read_text(encoding="utf-8"))
    parser.close()
    check(parser.local_files, "no local assets in docs/index.html")
    check(not parser.missing, "missing or invalid assets " + ", ".join(parser.missing))
    print(
        f"Verified 60 activities, 30 benchmark trials, 6 dense trials "
        f"and {parser.local_files} local file references."
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
