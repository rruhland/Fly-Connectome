"""Plot actual low-right exercise trajectories from the already verified stationary games."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .tt4_transfer_trial import _read

ROOT=Path("artifacts/tt311_low_practice_opponent")


def plot():
    data=_read(ROOT/"results.json")
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.3),sharex=True,sharey=True,layout="constrained")
    for ax,(role,title) in zip(axes,(("ordinary","Ordinary opponent"),("practice","Targeted opening")),strict=True):
        ledger=data[role]["rows"]
        original=_read(ROOT/(role+".json.gz"))["rows"]
        ax.axvspan(1.4,1.55,color="#e2e8f0")
        ax.axhline(1.0,color="#687886",linestyle="--",lw=1)
        for r,source in zip(ledger,original,strict=True):
            if r["id"]!=source["card"]["id"]:
                raise ValueError("Trace and physical ledger differ")
            if not r["delivered"]:
                continue
            low=r["deep_interval"] and r["deep_interval"]["right"] and r["deep_interval"]["low"]
            path=np.asarray(source["observations"][0]["path"])
            keep=(path[:,2]<-.75)&(path[:,2]>-1.75)
            ax.plot(-path[keep,2],path[keep,3],c="#13846d" if low else "#8695a6",
                    lw=1.5 if low else .8,alpha=.95 if low else .55,zorder=3 if low else 2)
        ax.set(title=f"{title} · {data[role]['counts']['qualifying']} of 24 qualify",
               xlim=(.75,1.75),ylim=(.76,1.30),xlabel="Distance from net toward the arm (m)")
    axes[0].set_ylabel("Ball-center height above floor (m)")
    fig.suptitle("Actual ball flights after the bounce",fontsize=15)
    fig.supxlabel("Green paths stayed below 1.00 m and within the right-side band throughout the shaded depth interval.",fontsize=9)
    fig.savefig(ROOT/"deep-flights.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    plot()
