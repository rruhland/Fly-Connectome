"""Map the physically delivered replies on the fixed, complete stereo comparison."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path("artifacts/tt537_dense_streaks")
ROLES = {"stock": "30 Hz", "dense": "60 Hz", "shutter": "30 Hz + selective exposures"}


def distribution(values):
    if not values:
        return None
    stats = np.quantile(values, [0, .1, .5, .9, 1]).tolist()
    return dict(zip(("min", "p10", "median", "p90", "max"), stats, strict=True))


def summarize(rows):
    near = [r for r in rows if r["receive_line"] is not None]
    hops = [r["lateral_step"] for r in rows if r["lateral_step"] is not None]
    return {
        "deliveries": len(rows),
        "legal_arm_returns": sum(r["legal"] for r in rows),
        "lateral_receive_line_bins": {
            label: {"delivered": len(group), "legal_arm_returns": sum(r["legal"] for r in group)}
            for label, group in (
                ("x_below_minus_15_cm", [r for r in near if r["receive_line"]["xyz"][0] < -.15]),
                ("x_within_15_cm", [r for r in near if abs(r["receive_line"]["xyz"][0]) <= .15]),
                ("x_above_plus_15_cm", [r for r in near if r["receive_line"]["xyz"][0] > .15]),
            )
        },
        "receive_line_observed": len(near),
        "lateral_bounce_m": distribution([r["x"] for r in rows]),
        "longitudinal_bounce_m": distribution([r["y"] for r in rows]),
        "lateral_at_receive_line_m": distribution([r["receive_line"]["xyz"][0] for r in near]),
        "ball_speed_at_receive_line_mps": distribution([np.linalg.norm(r["receive_line"]["velocity"]) for r in near]),
        "absolute_change_in_lateral_bounce_m": distribution([abs(d) for d in hops]),
        "n_successive_lateral_steps": len(hops),
    }


def read_complete():
    protocol = json.loads((ROOT / "protocol.json").read_bytes())
    roles = {}
    sources = {}
    for role in ROLES:
        rows = []
        for i, card in enumerate(protocol["assessment"]):
            path = ROOT / f"streak-{i:02}-{role}.json.gz"
            data = path.read_bytes()
            streak = json.loads(gzip.decompress(data))
            if (len(protocol["assessment"]) != 24 or not streak["complete"] or
                    streak["role"] != role or streak["points"][0]["card"] != card):
                raise ValueError(f"Incomplete or changed assignment in {path}")
            sources[path.name] = sha256(data).hexdigest()
            for point in streak["points"]:
                previous = None
                for leg, shot in enumerate(point["placements"]["delivered"]):
                    bounce = shot["near_bounce"]
                    if leg != shot["leg"] or not shot["far_contact"] or not bounce:
                        raise ValueError(f"Uncertified physical delivery in {path}")
                    x, y = bounce["location"][:2]
                    if leg:
                        rows.append(dict(streak=i, width=card["exposure"], x=x, y=y,
                                         receive_line=shot["receive_line"], legal=shot["near_landed"],
                                         lateral_step=x-previous))
                    previous = x
        roles[role] = rows
    return roles, sources


def plot(roles):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.9), sharex=True, sharey=True)
    for ax, (role, label) in zip(axes, ROLES.items(), strict=True):
        rows = roles[role]
        ax.add_patch(Rectangle((-.7625, -1.37), 1.525, 1.37, facecolor="#edf4f4", edgecolor="#758894"))
        ax.axhline(0, color="#354c5a", linewidth=2)
        ax.plot([0, 0], [-1.37, 0], color="white", lw=1.4)
        for paid, color, marker in [(True, "#007f76", "o"), (False, "#ab3d15", "x")]:
            group = [r for r in rows if bool(r["legal"]) == paid]
            ax.scatter([r["x"] for r in group], [r["y"] for r in group], s=20 if paid else 44,
                       marker=marker, color=color, alpha=.54 if paid else .94,
                       linewidths=.15 if paid else 1.4)
        ax.set_title(f"{label}\n{len(rows)} replies", fontsize=11)
        ax.set_xlim(-.79, .79)
        ax.set_ylim(-1.40, .035)
        ax.set_aspect("equal")
        ax.set_xticks([-.5, 0, .5])
        ax.set_xlabel("Lateral position (m)")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(alpha=.13)
    axes[0].set_ylabel("Position from net (m)")
    fig.suptitle("Where the opponent’s replies actually bounced", x=.055, ha="left",
                 fontsize=16, fontweight="bold", y=.98)
    fig.legend(handles=[Line2D([], [], ls="", marker="o", color="#007f76", label="Arm returned legally"),
                        Line2D([], [], ls="", marker="x", color="#ab3d15", label="Arm faulted")],
               loc="upper left", bbox_to_anchor=(.049, .91), ncol=2, frameon=False)
    fig.text(.055, .035, "Top view of the arm’s half. Each point is one physical opponent reply after the opening exchange. "
             "All 24 assigned streaks per role are included.", fontsize=8.8)
    fig.subplots_adjust(left=.075, right=.985, top=.73, bottom=.13, wspace=.11)
    fig.savefig(ROOT / "incoming-coverage.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    roles, sources = read_complete()
    stats = {role: {w: summarize([r for r in rows if w == "all" or r["width"] == w])
                    for w in ("all", "compact", "lateral")} for role, rows in roles.items()}
    doc = dict(sources=sources, roles=stats,
               meaning="Actual post-opening legal far deliveries, separately for each complete native trajectory. "
                       "Steps compare consecutive actual bounces within a point. The near paddle can change the "
                       "next opponent reply. This describes coverage, not equality of later trajectories or all-table reach.")
    (ROOT / "incoming-coverage.json").write_text(json.dumps(doc, indent=2) + "\n")
    plot(roles)


if __name__ == "__main__":
    main()
