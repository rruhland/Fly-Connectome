"""CL1877. Simulated pitch travel from the first stopped read on common records."""
import gzip
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("artifacts/cl1877_pitch_harmonic")


def main():
    data = json.loads(gzip.decompress((ROOT/"horizon.json.gz").read_bytes()))
    ink, teal, rust, muted = "#183045", "#007367", "#b54719", "#536c83"
    mpl.rcParams.update({"font.size":10, "text.color":ink, "axes.labelcolor":ink,
                         "xtick.color":ink, "ytick.color":ink, "axes.edgecolor":"#cbd7dc"})
    fig, axes = plt.subplots(2,2,figsize=(10.5,6.25),gridspec_kw={"height_ratios":[1,.6]})
    fig.subplots_adjust(left=.095,right=.965,top=.77,bottom=.20,hspace=.61,wspace=.20)
    fig.text(.045,.918,"The arm kept moving after the final command",weight="bold",size=18)
    fig.text(.045,.858,"Reducing pitch effort on overdue flights changed only two final writes in replication. Both reduced later travel.",size=10.5)
    for i, panel in enumerate(("development","replication")):
        a,b = axes[:,i]
        rows = [r for r in data[panel]["rows"] if "travel" in r["slots"]["join"]]
        z = data[panel]["stats"]["overdue"]
        a.set_title(f"{panel.capitalize()}  ·  {len(rows)} expiries", loc="left",weight="bold")
        for r in ("join","overdue"):
            y = np.array([t["slots"][r]["tail"] for t in rows])
            delta = np.linalg.norm(np.diff(y,axis=1),axis=2)
            line = np.c_[np.zeros(len(rows)), np.cumsum(delta,axis=1)].mean(0)
            col = muted if r=="join" else teal
            label = "Joined" if r=="join" else "Overdue"
            a.plot(np.arange(16)*1000/30,line, color=col,linewidth=2.3,
                   ls="--" if r=="join" else "-", label=label)
            a.text(500,line[-1]+(.09 if r=="join" else -.17),f"{line[-1]:.3f}°", color=col,
                   ha="right",weight="bold")
        a.set(xlim=(0,510),ylim=(0,1.86),xticks=range(0,501,100),xlabel="Time after expiry (ms)")
        a.legend(frameon=False,loc="lower right")
        gain = np.sort([x["slots"]["overdue"]["travel"]-x["slots"]["join"]["travel"] for x in rows])
        b.axhline(0,color="#a5b4c4",lw=.8)
        b.vlines(np.arange(len(gain)),0,gain,color=teal,lw=1.8)
        b.scatter(np.arange(len(gain)),gain,color=[teal if x < -1.e-8 else rust if x>1.e-8 else "#a5b4c4"
                                                    for x in gain],s=20,zorder=3)
        b.set(xlim=(-1,len(gain)),xticks=[],ylim=(-2,.34),yticks=[-2,-1,0])
        b.text(.99,.05,f"{z['lower']} lower   ·   {z['higher']} higher   ·   {len(rows)-z['lower']-z['higher']} tied",
               transform=b.transAxes,ha="right",weight="bold",fontsize=9)
        for ax in (a,b):
            ax.grid(axis="y",alpha=.20)
            ax.spines[["left","right","top"]].set_visible(False)
            ax.tick_params(length=0,pad=6)
    axes[0,0].set_ylabel("Mean pitch travel (°)")
    axes[1,0].set_ylabel("Change (°)")
    fig.text(.53,.143,"Each dot is one expiry, sorted by change in travel over 500 ms. Negative values mean less motion.",ha="center")
    fig.text(.53,.064,"CL1877   /   Simulated shoulder, elbow and wrist. Partial records continue under the unchanged final command.",ha="center",
             size=9,color=muted)
    fig.savefig(ROOT/"travel.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
