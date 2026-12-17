"""Summarize sliding-window geometry and first homology for masks or signed flow."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def plot_topology_diagnostic(result, summary, output, title):
    path = Path(output) / "topology_diagnostic.png"
    fig = Figure(figsize=(8.4, 7.3), layout="constrained")
    fig.suptitle(title, color="#112b3d", weight="bold")
    axes = fig.subplots(2, 2)
    for (left, right), mode, label in zip(
        axes, ("scale", "normalized"), ("Original scale", "Sphere normalized")
    ):
        distance = result.get(f"{mode}_distance")
        if distance is None:
            for ax in (left, right):
                ax.set_axis_off()
            continue
        heat = left.imshow(distance, origin="lower", cmap="viridis", vmin=0)
        fig.colorbar(heat, ax=left, shrink=0.8)
        left.set(
            title=f"{label} · distance", xlabel="Window index", ylabel="Window index"
        )
        right.set(title=f"{label} · H₁", xlabel="Birth", ylabel="Death")
        if not summary[mode].get("h1_computed"):
            right.text(0.5, 0.5, "H₁ disabled", ha="center", transform=right.transAxes)
            right.set_axis_off()
            continue
        diagram = result[f"{mode}_diagram"]
        upper = max(1e-9, float(np.max(distance))) * 1.04
        right.plot([0, upper], [0, upper], "--", color="#72808b", lw=0.9)
        if len(diagram):
            right.scatter(*diagram.T, s=25, color="#007765", alpha=0.75)
        else:
            right.text(
                0.5, 0.75, "No finite loops", ha="center", transform=right.transAxes
            )
        right.set(xlim=(0, upper), ylim=(0, upper), aspect="equal")
    if result.get("scale_distance") is None:
        issues = summary.get("issues") or [{}]
        fig.text(
            0.5,
            0.5,
            issues[0].get("error", "No windows available"),
            ha="center",
            wrap=True,
        )
    fig.savefig(path, dpi=150)
    return path
