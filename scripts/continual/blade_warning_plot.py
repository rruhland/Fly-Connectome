"""CL1927. Plot the warning evidence at the two change points."""
import gzip
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .blade_warning import LIMIT

ROOT = Path("artifacts/cl1927_blade_warning")


def main():
    with gzip.open(ROOT/"results.json.gz") as f:
        rows = json.load(f)["rows"]
    ink,muted,color = "#142d41","#476074","#087b72"
    fig,axes = plt.subplots(1,2,figsize=(11.8,5.2),dpi=130)
    fig.subplots_adjust(left=.102,bottom=.255,right=.975,top=.705,wspace=.32)
    fig.text(.033,.909,"The warning caught replacements more often than returns",size=18,
             weight="bold",color=ink)
    fig.text(.033,.838,"CL1927   /   Constant ball    •    One matched release per row    •    Warning above 0.15",
             size=11,color=muted)
    legend = [Line2D([],[],linestyle="",color=c,marker=m,markersize=9,label=label)
              for c,m,label in ((ink,"o","Unchanged blade"),(color,"s","Two drops with a substitute blade"))]
    fig.legend(handles=legend,ncol=2,loc="lower left",frameon=False,bbox_to_anchor=(.017,.028),fontsize=11)
    for index,(ax,slot) in enumerate(zip(axes,(2,4),strict=True)):
        ax.set_xlim(0,.3)
        ax.set_ylim(3.45,-.5)
        ax.axvspan(LIMIT,.3,facecolor="#e2f5f2",zorder=-4)
        ax.axvline(LIMIT,color=color,ls="--",lw=1.2)
        ax.hlines(np.arange(4),0,.3,color="#d8e1e5",lw=.8,zorder=-3)
        ax.set_title(("First replacement","Original blade returns")[index],size=13,color=ink,weight="bold",loc="left")
        ax.set_xlabel("Absolute change in observed movement ratio",size=10,color=muted,labelpad=10)
        ax.set_yticks(range(4),[str(192501+slot+6*g) for g in range(4)])
        ax.tick_params(labelsize=10,length=0,pad=7,labelcolor=muted)
        ax.spines[:].set_visible(False)
        for g in range(4):
            a,b = (rows[k]["constant"][slot+6*g]["forecast"] for k in ("same","swap"))
            if a is None or b is None:
                ax.text(.013,g,"No activation",va="center",color=muted,fontsize=10,
                        bbox=dict(facecolor="white",edgecolor="none"))
                continue
            x,y = (t["difference"]["change"] for t in (a,b))
            ax.hlines(g,x,y,color="#6db4aa",lw=3,zorder=-1)
            ax.scatter([x],[g],c=ink,marker="o",s=86,edgecolors="white",lw=1.)
            ax.scatter([y],[g],c=color,marker="s",s=86,edgecolors="white",lw=1.)
    fig.savefig(ROOT/"warning.png",metadata={"Software":"CL1927"})
    print("CPU",time.process_time())


if __name__=="__main__":
    main()
