"""Plot a representative bounce on the fixed-action stereo audit tapes."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path("artifacts/tt536_interleaved_vision")


def choose():
    pool = []
    for file in sorted(ROOT.glob("audit-*-dense.json.gz")):
        with gzip.open(file) as stream:
            tape=json.load(stream)
        for row in tape["optical_rows"]:
            state=row["native_evaluation_only"]
            if (row["t"] % 2 and row["native_post_bounce_20ms"] and -1.64 < state[1] < -.50
                    and state[4] < -1.10 and state[2] > .74 and row["base"] and row["used"]):
                mm=1000*np.linalg.norm(np.array(row["base"][:3])-state[:3])
                pool.append((mm,tape["id"],row["t"],tape))
    midpoint=np.median([p[0] for p in pool])
    return min(pool,key=lambda p:(abs(p[0]-midpoint),p[1],p[2]))


def main():
    _,ident,tick,data=choose()
    bounce=max(e["time"] for e in data["events"] if e["kind"]=="bounce" and e["side"]==1 and e["time"]<=tick/60)
    rows=[r for r in data["optical_rows"] if r["base"] and r["used"] and -.090 <= r["t"]/60-bounce <= .095]
    times=np.array([(r["t"]/60-bounce)*1000 for r in rows])
    fig,axes=plt.subplots(1,2,figsize=(10,3.9))
    colors=["#263746","#c0512a","#007b75"]
    for ax,component,label in zip(axes,[2,5],["Ball-center height (m)","Vertical velocity (m/s)"],strict=True):
        for key,color in zip(["native_evaluation_only","base","used"],colors,strict=True):
            val=[r[key][component] for r in rows]
            if key=="native_evaluation_only":
                ax.plot(times,val,color=color,lw=1.8)
            elif key=="base":
                ax.scatter(times,val,color=color,marker="x",s=38,linewidths=1.7,zorder=4)
            else:
                ax.scatter(times,val,edgecolors=color,facecolors="none",s=44,linewidths=1.4,zorder=5)
        ax.axvline(0,color="#71808b",lw=1,ls="--")
        ax.set_xlabel("Time relative to bounce (ms)")
        ax.set_ylabel(label)
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[1].axhline(0,color="#71808b",lw=.6)
    fig.suptitle("The ball was already rising at the next joint command",x=.075,ha="left",fontsize=15,fontweight="bold",y=.98)
    handles=[Line2D([],[],color=colors[0],label="Simulated ball"),
             Line2D([],[],color=colors[1],marker="x",linestyle="",label="30 Hz camera estimate"),
             Line2D([],[],color=colors[2],marker="o",markerfacecolor="none",linestyle="",label="60 Hz camera estimate")]
    fig.legend(handles=handles,ncol=3,loc="upper left",bbox_to_anchor=(.066,.901),frameon=False)
    fig.text(.075,.016,f"Same joint commands on serve {ident}. The illustrated clock was closest to the median original position error across 12 post-bounce samples.",fontsize=8.1)
    fig.subplots_adjust(left=.075,right=.985,top=.72,bottom=.17,wspace=.25)
    fig.savefig(ROOT/"bounce-camera-timing.png",dpi=165,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
