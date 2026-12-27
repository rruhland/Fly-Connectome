"""CL1840. Contrast prediction on familiar movements with play on all films."""
import gzip
import json
from pathlib import Path

ROOT = Path("artifacts/cl1840_kernel_recall")


def measures(panel):
    """Keep the different forecast and play denominators explicit."""
    familiar = panel["stats"]["familiar"]
    actual = panel["plays"]
    error = [familiar["roles"][role]["mae"] for role in ("ready", "selected")]
    powers = [actual[role]["n"] for role in ("ready", "association")]
    return familiar["n"], len(panel["rows"]), error, powers


def render(data, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    rows = [measures(data["panels"][key]) for key in ("original", "varied")]
    ink, muted, hair = "#142b40", "#4b6173", "#d9e2e9"
    colors = ("#496681", "#007b6d")
    fig = Figure(figsize=(12.5, 4.7), dpi=160, facecolor="white")
    FigureCanvasAgg(fig)

    def text(x, y, s, size=11, color=ink, bold=False, align="left"):
        fig.text(x, y, s, fontsize=size, color=color, ha=align, va="center",
                 family="DejaVu Sans", weight="bold" if bold else "normal")

    def rule(x0, x1, y):
        fig.add_artist(Line2D([x0, x1], [y, y], color=hair, linewidth=.8,
                              transform=fig.transFigure, zorder=-2))

    text(.029, .925, "Recall lowered forecast error and cost two lifts per panel", 19, bold=True)
    text(.97, .924, "CL1840", 11, muted, bold=True, align="right")
    rule(.029, .97, .852)
    text(.029, .775, "Preparation", 12, bold=True)
    text(.029, .707, "Offers for error / lifts", 10, muted)
    text(.272, .775, "Joint error two reads ahead", 12, bold=True)
    text(.272, .707, "Mean absolute error in encoder counts", 10, muted)
    text(.65, .775, "Powered lifts ≥45 mm", 12, bold=True)
    text(.65, .707, "Total across fixed camera histories", 10, muted)
    rule(.029, .97, .642)
    rule(.029, .97, .408)
    rule(.029, .97, .174)

    for y, title, (n, offers, _, _) in zip((.525, .291), ("Original", "Varied"), rows):
        text(.029, y+.027, title, 12, bold=True)
        text(.029, y-.038, f"{n} / {offers}", 11, muted)
        for j, role in enumerate(("Ready", "Selected")):
            text(.253, y+.046-.092*j, role, 10.5, colors[j], bold=True, align="right")

    # Each metric shares a zero baseline and one scale across both preparations.
    for side, (x, width, upper) in enumerate(((.272, .271, 2.47), (.65, .246, 89))):
        ax = fig.add_axes([x, .174, width, .468], frameon=False)
        ax.set_axis_off()
        ax.set_xlim(0., upper)
        ax.set_ylim(.174, .642)
        for y, (_, _, errors, powers) in zip((.525, .291), rows):
            pair = powers if side else errors
            for j, amount in enumerate(pair):
                yy = y+.046-.092*j
                ax.barh(yy, amount, height=.055, color=colors[j], edgecolor="none")
                ax.text(amount+upper*.023, yy, f"{amount}" if side else f"{amount:.3f}",
                        color=ink, fontsize=10.5, ha="left", va="center", family="DejaVu Sans")
            delta = pair[1]-pair[0]
            label = f"{delta:+d}" if side else f"{delta/pair[0]:+.0%}"
            text(x+width+.065, y, label.replace("-", "−"), 13, bold=True, align="right")
    text(.029, .11, "Error uses the first five eligible decisions on repeated or restored setups. Lift totals include all offers.", 10.5)
    text(.029, .048, "Ready starts from the current preparation. Selected also recalls responses learned during earlier strokes.", 10, muted)
    fig.savefig(path, format="png", dpi=fig.dpi, metadata={"Software": "CL1840"})


def main():
    with gzip.open(ROOT/"results.json.gz", "rt") as stream:
        render(json.load(stream), ROOT/"transfer.png")


if __name__ == "__main__":
    main()
