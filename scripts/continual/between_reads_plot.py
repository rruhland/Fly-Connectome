"""Illustrate the two measurement gaps on one CL1746 movement."""
import gzip
import json

import numpy as np

from . import between_reads as study


def plot():
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    film = study.load_archive()["1736"][2]["both"]["film"]
    saved = json.loads(gzip.decompress((study.ROOT/"results.json.gz").read_bytes()))
    row = next(r for r in saved["rows"] if r["seed"] == film["seed"] and r["player"] == "both")
    assert film["seed"] == 172603
    p, u = np.array(film["params"]), film["tape"]
    with study.runtime() as simulate:
        base, ahead = [simulate(p, u, path, trace=True) for path in ("base", "ahead")]
        p[[130, 135]] = 0
        rigid = simulate(p, u, "base", trace=True)
    np.testing.assert_array_equal(base[::20, :5], ahead[::20, :5])
    np.testing.assert_array_equal(base[:, :5], rigid[:, :5])
    start = film["stop"]*20
    alert = row["motion"]["base"]["hold"]["first"]
    at = round(alert["at"]*600)
    rise = [1000*row["trials"]["native"][path]["contacts"][2][1] for path in ("base", "ahead")]
    assert rise[0] > 45 > rise[1]

    ink, grey, teal, red = "#172e47", "#46617b", "#007d75", "#c04323"
    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "cl1746",
                         "font.size": 11, "text.color": ink, "axes.labelcolor": grey})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.7))
    fig.subplots_adjust(left=.075, right=.968, bottom=.25, top=.735, wspace=.22)
    fig.text(.034, .91, "What the arm’s 30 Hz readings miss", weight="bold", size=21)
    fig.text(.034, .84, "One simulated movement with fixed commands, recorded timing and unchanged encoder samples.",
             size=12, color=grey)
    for ax in (left, right):
        ax.tick_params(length=0, pad=6, colors=grey)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dbe5ec", lw=.9)
        ax.set_axisbelow(True)

    left.set_title("Elbow angle difference, degrees", loc="left", weight="bold", pad=14, size=12)
    time = (np.arange(len(base))+20*p[107])/0.6
    left.set_xlim(370, 730)
    left.set_ylim(-.05, .04)
    left.set_yticks([-.04, -.02, 0, .02, .04])
    left.axhline(0, lw=1, color=grey)
    left.plot(time, ahead[:, 2]-base[:, 2], lw=2.2, color=teal)
    left.scatter(time[::20], np.zeros(len(time[::20])), s=27, color=ink, zorder=4)
    left.set_xlabel("Time from release, ms", labelpad=10)
    fig.text(.075, .087, "Every black dot is a matching read. The faster start", size=11)
    fig.text(.075, .039, f"cut the second rise from {rise[0]:.2f} to {rise[1]:.2f} mm, below 45 mm.", size=11)

    right.set_title("Blade height change after expiry, mm", loc="left", weight="bold", pad=14, size=12)
    time = np.arange(301)/.6
    right.set_xlim(0, 500)
    right.axvspan(time[at], time[at+60], color="#fce9dc")
    for points, color, title in ((base, red, "Flexible"), (rigid, ink, "Rigid")):
        right.plot(time, points[start:start+301, 7]-points[start, 7], color=color, lw=2.3, label=title)
    right.legend(loc="upper right", frameon=False)
    right.set_xlabel("Time from expiry, ms", labelpad=10)
    fig.text(.56, .087, "After two identical readings on every axis, the blade", size=11)
    fig.text(.56, .039, f"moved {alert['excursion']:.2f} mm in the shaded 100 ms. Joint motion matched.", size=11)
    out = study.ROOT/"observability.svg"
    with out.open("x") as f:
        fig.savefig(f, format="svg", metadata={"Date": None})
    plt.close(fig)
    out.write_text("\n".join(line.rstrip() for line in out.read_text().splitlines())+"\n")


if __name__ == "__main__":
    plot()
