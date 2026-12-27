"""View missed high-travel cases across the two fresh panels."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .movement_horizon_audit import ROOT, source, signals


def main():
    audit = json.loads((ROOT/"audit.json").read_text())
    margin = audit["warnings"]["margin"][0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.98, top=.76, bottom=.22, wspace=.10)
    fig.text(.084, .918, "The largest movements are often underestimated",
             fontsize=18, color="#162d46", weight="bold")
    fig.text(.085, .855, "192 unannounced stops per panel   /   Largest joint travel in the next 500 ms",
             fontsize=11, color="#4a6074")
    for ax, label, name in zip(axes, ["test", "challenge"], ["Mixed arms", "Added compliance"], strict=True):
        forecast, y = signals(source.read(ROOT/(label+".json.gz"))["rows"], "actual")
        x = forecast[:, 0]
        miss = (y > 15) & (x <= 15)
        ax.set_title(f"{name}   ·   {miss.sum()} of {(y>15).sum()} missed",
                     fontsize=12, color="#203a55", weight="bold", loc="left", pad=9)
        ax.set(xlim=(-1, 47), ylim=(-1, 47), xticks=range(0, 46, 5), yticks=range(0, 46, 5))
        ax.set_xlabel("Forecast travel in counts")
        ax.tick_params(length=0, colors="#405265")
        ax.spines[:].set_visible(False)
        ax.grid(color="#e2e9ed", linewidth=.6)
        ax.set_axisbelow(True)
        ax.plot([0, 47], [0, 47], ls="--", color="#29384b", linewidth=1)
        ax.axhline(15, color="#ad4128", lw=.8)
        ax.axvline(15, color="#ad4128", lw=.8)
        ax.axvline(15-margin, color="#63528e", lw=1.5, ls=":", label="With warning margin")
        ax.scatter(x[~miss], y[~miss], s=14, color="#077b75", alpha=.62)
        ax.scatter(x[miss], y[miss], s=22, color="#b53720", label="Above 15 but forecast at or below 15")
    axes[0].set_ylabel("Simulated travel in counts")
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=2, loc="lower center", frameon=False)
    with (ROOT/"travel.png").open("xb") as f:
        fig.savefig(f, format="png", dpi=150)


if __name__ == "__main__":
    main()
