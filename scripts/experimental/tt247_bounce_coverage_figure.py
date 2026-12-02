"""Plot baseline scored and missed physical deliveries across the two full-table panels."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle

from . import tt245_bounded_transfer as bridge
from . import tt247_progressive_table as course
from .tt4_transfer_trial import _read

GROUPS = {
    "paid": ("#087d64", "o", "Arm returned"),
    "miss": ("#ad6a00", "o", "Missed, flight entered outer reach bound"),
    "outside": ("#b72b45", "X", "Flight outside mechanical reach"),
}


def figure():
    panels = [
        ("First 12 games", _read(course.ROOT.parent / "tt244_fixed_stock_reach/full.json")),
        ("Next 24 games", _read(course.ROOT / "unfamiliar-flight-geometry.json")),
    ]
    hull = _read(bridge.ROOT / "bounded.json")["footprint"]["polygon"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.98, top=.78, bottom=.24, wspace=.15)
    for ax, (label, data) in zip(axes, panels, strict=True):
        ax.add_patch(Rectangle((-.7625, -1.37), 1.525, 1.37, facecolor="#fafafa", edgecolor="#455460"))
        ax.add_patch(Polygon(hull, closed=True, facecolor="#c9d7dd", edgecolor="#7a909b", alpha=.65))
        clouds = {key: [] for key in GROUPS}
        for game in data["games"]:
            for o in game["offers"]:
                key = "paid" if o["paid"] else "outside" if o["swept_min_gap_m"] > 0 else "miss"
                clouds[key].append(o["bounce_xyz"][:2])
        for key in ("miss", "outside", "paid"):
            xy = np.asarray(clouds[key]).reshape(-1, 2)
            color, marker, _ = GROUPS[key]
            ax.scatter(xy[:, 0], xy[:, 1], marker=marker, s=62 if key == "paid" else 44,
                       color=color, edgecolor="white", linewidth=.65, zorder=3)
        total = sum(map(len, clouds.values()))
        ax.set_title(f"{label}  ·  {len(clouds['paid'])} / {total} returned", loc="left", fontsize=11, pad=9)
        ax.set(xlim=(-.80, .80), ylim=(-1.43, .06), aspect="equal", xlabel="Across the table (m)",
               xticks=[-.75, -.375, 0, .375, .75], yticks=[-1.37, -.685, 0], yticklabels=["Endline", "Midcourt", "Net"])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9)
    fig.text(.10, .94, "Where the full-table opponent actually landed the ball", size=17, weight="bold")
    fig.text(.10, .88, "One dot per legal delivery. Mechanical exclusions use the entire flight after the bounce.", size=10)
    handles = [Line2D([], [], marker=marker, color=color, markersize=8, linestyle="", label=label)
               for color, marker, label in GROUPS.values()]
    handles.append(Patch(facecolor="#c9d7dd", edgecolor="#7a909b", label="Earlier 32-game practice footprint"))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(.52, .04))
    fig.savefig(course.ROOT / "actual-receiving-coverage.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    figure()
