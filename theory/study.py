"""Reproduce the scalar frontier and scene-held-out calibrations from the included CSV."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

from frontier import extend, metric_budget, recover

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

BASE = Path(__file__).resolve().parent
FILE = BASE / "input_prism.csv"


def load_data():
    with FILE.open() as fd:
        rows = list(csv.DictReader(fd))
    pairs = {}
    for r in rows:
        key = r["scene"], int(r["frame"]), r["mode"]
        subset = pairs.setdefault(key, {})
        assert r["model"] not in subset
        subset[r["model"]] = float(r["p75"]), float(r["ref"])
    labels = list(pairs)
    groups = list(dict.fromkeys(k[:2] for k in labels))
    assert len(groups) == 12 and len(pairs) == 144
    assert all(pair["dis"][1] == pair["labflow"][1] for pair in pairs.values())
    feats = np.array([[v["dis"][0], v["labflow"][0]] for v in pairs.values()])
    target = np.array([pairs[(s, i, "clean")]["dis"][1] for s, i, _ in labels])
    gid = np.array([groups.index(k[:2]) for k in labels])
    assert np.all(np.bincount(gid) == 12) and np.isfinite(target).all()
    return feats, target, gid, labels


def dump(name, rows):
    with (BASE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def experiment():
    x, f, g, labels = load_data()
    clean = np.array([i for i, key in enumerate(labels) if key[-1] == "clean"])
    low, high = clean[np.argmin(f[clean])], clean[np.argmax(f[clean])]
    scene = np.array([k[0] for k in labels])

    def fields(y, idx):
        return [
            {"label": labels[i], "target": float(f[i]), "features": y[i].tolist()}
            for i in idx
        ]

    audit = {
        "sha256": hashlib.sha256(FILE.read_bytes()).hexdigest(),
        "extremes": fields(x, [low, high]),
        "witnesses": [],
    }
    rows = []
    for name, y in (("DIS", x[:, :1]), ("LabFlow", x[:, 1:]), ("Both", x)):
        for drift in [*np.arange(81) / 1000, np.inf]:
            fit = recover(metric_budget(y, g, drift=drift), f)
            feasible = fit.distance[low, high] / np.ptp(f)
            rows.append(
                {
                    "features": name,
                    "drift": drift,
                    "minimax": fit.error,
                    "contrast": feasible,
                }
            )
            if drift in (0, 0.02, np.inf):
                audit["witnesses"].append(
                    {
                        "features": name,
                        "drift": "free" if np.isinf(drift) else float(drift),
                        "minimax": fit.error,
                        "contrast": float(feasible),
                        "path": fields(y, fit.witness),
                    }
                )
    dump("frontier.csv", rows)
    (BASE / "witnesses.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n"
    )
    preds = {"DIS": x[:, 0], "LabFlow": x[:, 1]}
    for drift in (0, 0.02, np.inf):
        pred = np.zeros_like(f)
        for held in np.unique(scene):
            test = scene == held
            tr = ~test
            fit = recover(metric_budget(x[tr], g[tr], drift=drift), f[tr])
            pred[test] = extend(x[tr], fit.center, x[test])
        preds["pair_" + str(drift)] = pred
    summary = []
    for name, h in preds.items():
        for fam in ["all", *np.unique(scene)]:
            test = np.ones(len(f), bool) if fam == "all" else scene == fam
            errors = abs(h[test] - f[test])
            spread = max(np.ptp(h[g == j]) for j in np.unique(g[test]))
            pairs = [
                (i, j)
                for i in clean
                for j in clean
                if test[i] and scene[i] == scene[j] and f[i] < f[j]
            ]
            refgap = np.array([f[j] - f[i] for i, j in pairs])
            gap = np.array([h[j] - h[i] for i, j in pairs])
            summary.append(
                {
                    "method": name,
                    "test": fam,
                    "n": int(test.sum()),
                    "mae": errors.mean(),
                    "worst": errors.max(),
                    "drift": spread,
                    "clean_contrasts": len(pairs),
                    "mean_abs_clean_gap": np.mean(abs(gap)),
                    "mean_reference_gap": np.mean(refgap),
                    "mae_signed_clean_gap": np.mean(abs(gap - refgap)),
                    "lost_or_reversed": int(np.sum(gap <= 1e-12)),
                }
            )
    dump("holdout.csv", summary)
    dump(
        "predictions.csv",
        [
            dict(
                scene=key[0],
                frame=key[1],
                mode=key[2],
                target=f[i],
                **{name: pred[i] for name, pred in preds.items()},
            )
            for i, key in enumerate(labels)
        ],
    )
    plot(rows)


def plot(rows):
    ink = "#18374a"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": ink,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.5))
    for i, (k, title) in enumerate(
        [("minimax", "Minimum worst error"), ("contrast", "Maximum contrast fraction")]
    ):
        ax = axes[i]
        for name, col, style in (
            ("DIS", "#bd4c22", "--"),
            ("LabFlow", "#5473aa", "-."),
            ("Both", "#00796f", "-"),
        ):
            subset = [
                r for r in rows if r["features"] == name and np.isfinite(r["drift"])
            ]
            ax.plot(
                [r["drift"] for r in subset],
                [r[k] for r in subset],
                style,
                color=col,
                lw=2.4,
                label=name,
            )
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.grid(axis="y", color="#DEE6E6", lw=0.8)
        ax.set_xlim(0, 0.08)
        ax.set_xlabel("Allowed drift (heights/s)")
        ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08])
        if i:
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.set_yticks([0.072, 0.076, 0.080, 0.084, 0.088])
            ax.set_ylim(0.070, 0.090)
            ax.set_ylabel("Heights/s")
    fig.legend(
        *axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center"
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(BASE / "limits.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    experiment()
