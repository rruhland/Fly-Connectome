"""Plot actual receiving-side bounces and blade contacts in the verified 114-return point."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from .tt4_transfer_trial import _read

BASE = Path("artifacts/tt258_receive_contract")
OUTPUT = Path("artifacts/tt257_bound_games/verified-114.png")


def main():
    tape = _read(BASE / "record-114-tape.json.gz")["rows"][0]
    proof = _read(BASE / "record-114.json")
    offers = tape["placements"]["delivered"]
    if len(offers) != 115 or sum(bool(o["near_landed"]) for o in offers) != 114:
        raise ValueError("Wrong game for the 114-return figure")
    times = [o["near_contact"]["time"] for o in offers]
    impact = np.array([o["near_contact"]["ball"] for o in offers])
    bounce = np.array([o["near_bounce"]["location"] for o in offers])
    pace = [-o["near_contact"]["incoming"][1] for o in offers]
    fig, (map_ax, series) = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"width_ratios":[1, 1.55]},
                                         layout="constrained")
    fig.suptitle("One continuous rally with the fixed SO-101", fontsize=17, fontweight="bold")
    sizes = dict(s=22, edgecolors="white", linewidths=.35, cmap="viridis", norm=Normalize(min(pace), max(pace)))
    map_ax.set_facecolor("#f3f7f6")
    map_ax.axvline(0, color=".68", lw=.8)
    map_ax.scatter(bounce[:,0], bounce[:,1], c=pace, **sizes)
    map_ax.set(xlim=(-.7625,.7625), ylim=(-1.37,0), aspect="equal", xlabel="Lateral position (m)",
               ylabel="Depth from net (m)", title="115 actual bounces on the receiving half")
    map_ax.set_yticks([-1.37,-1,-.5,0], ["−1.37 (endline)","−1","−0.5","0 (net)"])
    series.axhline(0, color=".73", lw=.9)
    series.plot(times, impact[:,0], color="#a3aeb1", lw=.8, zorder=1)
    marker=series.scatter(times,impact[:,0], c=pace, **sizes, zorder=2)
    series.scatter(times[-1],impact[-1,0], marker="x", color="#b5443c", s=92, label="Last shot landed on own half",zorder=3)
    series.axvline(proof["first_100_arm_landing_s"],color="#376b74",ls="--",lw=1,label="100th legal arm return")
    series.set(xlabel="Time since launch (s)", ylabel="Lateral blade contact (m)", title="Where the arm met each ball")
    series.legend(fontsize=8,loc="lower left")
    fig.colorbar(marker,ax=series,orientation="horizontal",shrink=.75,aspect=42,pad=.12,
                 label="Incoming speed toward arm at contact (m/s)")
    fig.savefig(OUTPUT,dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
