"""CL1887. Plot only previously archived classifications and opportunity counts."""
import json

import numpy as np

from .subread_velocity_replay import ROOT, WINDOWS
from .subread_velocity_score import SUMMARY
from .subread_velocity_menu import SUMMARY as MENU


def main():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    source = json.loads(SUMMARY.read_bytes())["short"]["5"]
    conditions = source["conditions"]
    actions = json.loads(MENU.read_bytes())
    ink, teal, red = "#152f45", "#006860", "#ad4414"
    plt.rcParams.update({"font.size": 11, "text.color": ink, "xtick.color": ink, "ytick.color": ink,
                         "axes.labelcolor": ink, "axes.titlecolor": ink, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#bdd0da"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.6), gridspec_kw={"width_ratios": [1.37, 1.]})
    fig.subplots_adjust(left=.080, right=.964, top=.748, bottom=.30, wspace=.24)
    fig.text(.055, .921, "A small delay can reverse what joint speed tells us", size=20, weight="bold")
    fig.text(.055, .858, "CL1887    /    21 short simulated drops still active after five readings    /    synthetic joint feedback", size=12)
    windows = [str(w) for w in WINDOWS] + ["full"]
    ages = ["16", "age4", "age8", "age16"]
    modes = [(windows, "Averaging window (ms)", "Fresh speed sample"),
             (ages, "Age of latest sample (ms)", "Fixed 16 ms window")]
    for ax, (names, label, title) in zip(axes, modes, strict=True):
        x = np.array([*WINDOWS, 1000/30]) if names == windows else np.array([0, 4, 8, 16])
        for key, color, point, name in (("auc", teal, "o", "Rank probability, late vs early motion"),
                                         ("accuracy", red, "s", "Correct path, three choices")):
            y = np.array([conditions[k][key] for k in names])
            ax.plot(x, y, color=color, lw=2.6, marker=point, ms=6., label=name)
            if names == ages:
                for i in (0, 3):
                    ax.annotate(f"{y[i]:.0%}", (x[i], y[i]), va="center", color=color,
                                xytext=(7, 6 if i == 3 else -12), textcoords="offset points",
                                fontsize=10, weight="bold")
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=9)
        ax.set_ylim(-.04, 1.04)
        ax.set_axisbelow(True)
        ax.set_yticks(np.linspace(0, 1., 5))
        ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="y", color="#dfe8eb")
        ticks = [*map(str, WINDOWS), "33⅓"] if names == windows else ["0", "4", "8", "16"]
        ax.set_xticks(x, ticks)
        ax.set_xlabel(label, labelpad=9)
        ax.set_xlim((1.6, 35.) if names == windows else (-1., 18.7))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .170),
               ncol=2, frameon=False, fontsize=11)
    totals = [actions[k]["45"]["one_choice"] for k in ("3", "5")]
    assert all(actions[k]["45"]["extra"] == 0 for k in ("3", "5"))
    fig.text(.055, .083, "In hindsight, one movement per drop matched all three response paths after either three or five reads.",
             fontsize=11, weight="bold")
    fig.text(.055, .039, f"Across 24 drops × 3 paths, the resulting ceilings were {totals[0]} and {totals[1]} powered lifts. No new player was tested.",
             fontsize=10.5)
    fig.savefig(ROOT / "timing.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
