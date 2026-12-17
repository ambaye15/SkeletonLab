"""Plot measured displacement speeds, retaining gaps for rejected frame pairs."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def plot_flow_trace(path, rows):
    rows = list(rows)
    t = [(r["timestamp_sec"] + r["next_timestamp_sec"]) / 2 for r in rows]
    fig = Figure(figsize=(9, 3.5), layout="constrained")
    ax = fig.subplots()
    for suffix, name, color in [
        ("p75", "75th percentile", "#007765"),
        ("median", "Median", "#365473"),
        ("p75_torso_corrected", "75th percentile relative to torso", "#a33f1d"),
    ]:
        key = f"flow_pixel_{suffix}_body_heights_per_sec"
        y = np.asarray(
            [r.get(key) if r["flow_pair_valid"] else np.nan for r in rows], float
        )
        if np.isfinite(y).any():
            ax.plot(t, y, ".-", label=name, color=color, lw=1.4, ms=3)
    if ax.lines:
        ax.legend(frameon=False, fontsize=9)
    else:
        ax.text(0.5, 0.5, "No valid measurements", ha="center", transform=ax.transAxes)
    valid = sum(r["flow_pair_valid"] for r in rows)
    ax.set(
        title=f"Masked optical flow   •   {valid} of {len(rows)} frame pairs retained",
        xlabel="Time (s)",
        ylabel="Speed (body heights/s)",
        ylim=(0, None),
    )
    ax.grid(alpha=0.18)
    fig.savefig(path, dpi=150)
    return Path(path)
