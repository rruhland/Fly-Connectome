"""Side elevation of the actual native ball paths on both repaired held arrivals."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .tt4_transfer_trial import _read
from .tt568_fixed_lineage import ROOT


def main():
    witness = _read(ROOT/"held-signed-witness.json")
    repaired = [pair for pair in witness["rows"] if not pair[0]["outcome"]["legal"] and pair[1]["outcome"]["legal"]]
    fig, axes = plt.subplots(1,len(repaired),figsize=(9.4,3.35),sharex=True,sharey=True,layout="constrained")
    for ax, (before,after) in zip(np.atleast_1d(axes),repaired,strict=True):
        ax.plot([-1.37,1.37],[.76,.76],lw=3,color="#44566a",solid_capstyle="butt")
        ax.plot([0,0],[.76,.9125],lw=3,color="#44566a",solid_capstyle="butt")
        for row,color,label in ((before,"#b85a2e","Earlier movement"),(after,"#087f75","Learned movement")):
            trace=np.asarray(row["flight_to_first_obstacle"])
            ax.plot(trace[:,2],trace[:,3],lw=2,color=color,label=label)
            ax.scatter(trace[-1,2],trace[-1,3],s=25,color=color)
        ax.set(xlabel="Along the table (m)",xlim=(-1.67,1.42),ylim=(.70,1.65),
               title=f"{after['width'].capitalize()} incoming shot")
        ax.grid(axis="y",alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Height (m)")
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle("Two missed shots that the direct arm learned to return",fontweight="bold")
    fig.savefig(ROOT/"repaired-departures.png",dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
