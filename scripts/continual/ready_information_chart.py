"""CL1941. Which uncertainty mattered before the first request?"""
from io import BytesIO
import argparse
import json
from time import process_time

from . import ready_information_audit as audit


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    data = json.loads(audit.OUTPUT.read_text())
    teal, gray, ink, orange = "#067568", "#667684", "#1f303f", "#b34a22"
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.edgecolor": "#cad2d6",
                         "text.color": ink, "axes.titlecolor": ink, "axes.labelcolor": ink,
                         "xtick.color": gray, "ytick.color": gray, "font.size": 10}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.7), dpi=130)
        fig.subplots_adjust(left=.065, right=.973, bottom=.23, top=.76, wspace=.26)
        fig.text(.065, .91, "Detecting a delay did not give the arm time to recover",
                 fontsize=17, fontweight="bold")
        for axis in (left, right):
            axis.grid(axis="y", color="#e8edee")
            axis.set_axisbelow(True)
            axis.spines[["top", "left", "right"]].set_visible(False)
            axis.tick_params(length=0, pad=6)
        left.set_title("A    Correct joint response during Ready", loc="left", pad=11, fontweight="bold")
        left.axvspan(12, 24, color="#f1f5f5", zorder=-2)
        for k, label, color, dy in (("learned", "Selected", teal, 3), ("fixed", "Fixed", gray, -4),
                                    ("negative", "Reversed or still", orange, 3)):
            y = np.array(data["calibration"][k]["by_read"])*100
            left.plot(np.arange(25), y, color=color, linewidth=2.3)
            left.text(23.5, y[-1]+dy, f"{label}   {y[-1]:.0f}%", ha="right", color=color,
                      va="bottom" if dy > 0 else "top", fontweight="bold")
        left.set(ylim=(25, 103), xlim=(0, 24), xticks=[0, 6, 12, 18, 24],
                 yticks=[33.33, 50, 75, 100], yticklabels=["33%", "50%", "75%", "100%"])
        left.set_xlabel("Elapsed time (ms)", labelpad=8)
        left.set_xticklabels([0, 200, 400, 600, 800])
        right.set_title("B    Bounce tracking error on the first five reads",
                        loc="left", pad=11, fontweight="bold")
        keys = ("lead", "signed", "delay")
        x = np.arange(3)
        for dx, key, color, label in ((-.18, "idle", gray, "Still"), (.18, "learned", teal, "Selected")):
            vals = [data["bounce"][k]["roles"][key]["early"] for k in keys]
            right.bar(x+dx, vals, width=.34, label=label, color=color)
            for a, b in zip(x+dx, vals, strict=True):
                right.text(a, b+.085, f"{b:.2f}", color=color, ha="center", fontsize=9)
        for j, k in enumerate(keys):
            floor = data["bounce"][k]["lower"]
            right.plot([j-.4, j+.4], [floor, floor], color=orange, linewidth=2.2,
                       label="Lower bound" if not j else None, zorder=5, clip_on=False)
        right.set(xticks=x, xticklabels=["Early", "Nominal", "Delayed"], ylim=(0, 3.45),
                  yticks=[0, 1, 2, 3], ylabel="Encoder counts")
        right.legend(loc="upper left", frameon=False, fontsize=9)
        fig.text(.065, .05, "Simulated arms. A pools 96 movements under three timing responses. "
                 "B uses 48 bounce excerpts per response and relaxes the shared effort limit.",
                 fontsize=9, color=gray)
        buf = BytesIO()
        fig.savefig(buf, format="png", metadata={"Software": "CL1941"})
        plt.close(fig)
        return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    raw = plot()
    file = audit.trial.ROOT/"calibration.png"
    if parser.parse_args().record:
        with file.open("xb") as f:
            f.write(raw)
    assert file.read_bytes() == raw
    print(process_time())
