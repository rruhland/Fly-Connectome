"""CL1812. Entire prospective panel and one selected long run."""
import gzip
import json
from pathlib import Path


def main():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    root = Path("artifacts/cl1812_bounce_discovery")
    result = json.loads(gzip.decompress((root / "play.json.gz").read_bytes()))
    rows = result["rows"][:20]
    focus = rows[8]
    assert focus["seed"] == 181209
    roles = ("ordinary", "individual", "individual_fixed", "average")
    labels = ("Ordinary", "Individual", "Frozen", "Average")
    colors = ("#475467", "#007775", "#be5625", "#7651af")
    ink, grey = "#152842", "#5d6a7e"
    mpl.rcParams.update({"font.size": 11, "text.color": ink, "xtick.color": grey,
                         "ytick.color": grey, "axes.labelcolor": grey, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#cbd7e1"})
    fig = plt.figure(figsize=(15, 9.6), facecolor="#fff")
    fig.text(.05, .942, "How long did the arm keep the ball up?", fontsize=23, weight="bold")
    fig.text(.05, .901, "Twenty simulated first drops   /   Each player receives its own camera images and joint readings",
             color=grey, fontsize=13)
    ax = fig.add_axes([.104, .121, .316, .70])
    hits = np.array([[row["slots"][role]["hits"] for role in roles] for row in rows])
    ax.imshow(hits, cmap=mpl.colors.LinearSegmentedColormap.from_list("depth", ["#f0f4f8", "#c6e5e3", "#007775"]),
              vmin=0, vmax=max(6, hits.max()), aspect="auto")
    ax.set_yticks(range(20), [row["seed"] for row in rows], fontsize=10)
    ax.set_xticks(range(4), labels, weight="bold")
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    ax.set_xticks(np.arange(-.5, 4), minor=True)
    ax.set_yticks(np.arange(-.5, 20), minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="white", lw=1.4)
    for i in (3, 7, 11, 15):
        ax.axhline(i+.5, color="white", lw=4)
    ax.spines["bottom"].set_visible(False)
    for i in range(20):
        for j in range(4):
            ax.text(j, i, str(hits[i, j]), ha="center", va="center", weight="bold",
                    color="white" if hits[i, j] >= 5 else ink)
    ax.text(-.56, 20.25, "Total", ha="right", va="center", weight="bold")
    for i, value in enumerate(hits.sum(0)):
        ax.text(i, 20.25, str(value), ha="center", va="center", weight="bold", color=colors[i])
    for t, c in zip(ax.get_xticklabels(), colors, strict=True):
        t.set_color(c)
    fig.text(.50, .835, "Drop 181209", fontsize=17, weight="bold")
    fig.text(.50, .797, "A six-lift example selected after evaluation", color=grey)
    for j, (field, name, top, limit) in enumerate(((1, "Rise after contact (mm)", 120, 45),
                                                  (2, "Offset from paddle center (mm)", 84, 76))):
        a = fig.add_axes([.537, .516-.355*j, .413, .219])
        a.set_ylabel(name, labelpad=12)
        a.set_ylim(0, top)
        a.set_xlim(.75, 6.25)
        a.set_xticks(range(1, 7))
        a.grid(axis="y", color="#e4e9ef")
        a.tick_params(length=0)
        a.axhline(limit, color="#8391a5", linestyle=(0, (3, 3)), lw=1)
        a.text(6.19, limit + 2, "45 mm minimum" if j == 0 else "76 mm edge", color=grey,
               ha="right", fontsize=10)
        for i, (role, label, color) in enumerate(zip(roles, labels, colors, strict=True)):
            slot = focus["slots"][role]
            n = slot["hits"]
            values = 1000*np.array(slot["contacts"])[1:n+1, field]
            a.plot(np.arange(1, n+1), values, lw=2.2, color=color, marker="os^D"[i],
                   ms=7, label=label, markeredgecolor="white", markeredgewidth=.7)
        if j == 1:
            a.set_xlabel("Consecutive powered lift", labelpad=10)
            a.legend(loc="upper left", bbox_to_anchor=(0, .81), frameon=False, ncol=2, fontsize=10, markerscale=.9)
    fig.text(.05, .033,
             "Power requires a rise of at least 45 mm and paddle speed above 50 mm/s, starting at contact two. Runs end at the first failure or time limit.",
             color=grey, fontsize=10)
    fig.savefig(root/"play.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
