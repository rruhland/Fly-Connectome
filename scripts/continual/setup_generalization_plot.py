"""CL1889. Plot predeclared activation comparisons and expose switching costs."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("artifacts/cl1889_setup_generalization")


def main():
    scores = json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes()))["predictions"]
    ink, grey, teal, gold, blue = "#152D45","#4B6177","#007F71","#C16A2C","#57699A"
    fig, axes = plt.subplots(1,2,figsize=(12,5.35))
    fig.subplots_adjust(left=.134, right=.969, bottom=.26, top=.715, wspace=.33)
    fig.text(.03,.913,"Can the arm tell which earlier flight to use?", weight="bold", size=17, color=ink)
    fig.text(.03,.848,"Mean absolute drift-speed error at activation in mm/s. Lower is better.",
             size=11, color=grey)
    ax, right = axes
    panels = ("visible","hidden","natural","desk40")
    names = ("Arm changed","Same arm","CL1884","Desk 65")
    for a in axes:
        a.set_axisbelow(True)
        a.spines[:].set_visible(False)
        a.tick_params(length=0,pad=7,labelcolor=ink,labelsize=9)
    ax.set_title("All later readable flights",size=12,loc="left",weight="bold",color=ink,pad=17)
    n = np.arange(4)
    for offset,method,label,color in ((-.23,"carry","Matched memory",teal),
                                     (0,"latest","Latest flight",gold),(.23,"reset","Current fall",blue)):
        values = [scores[p]["later"]["estimates"][method]["mae"] for p in panels]
        ax.barh(n+offset, values, height=.196, color=color,label=label)
        for j,v in enumerate(values):
            ax.text(v+3,j+offset,f"{v:.0f}",color=color,fontsize=8,va="center")
    ax.set_xlim(0,212)
    ax.set_xticks([0,50,100,150,200])
    ax.set_yticks(n,[f"{name}  ({scores[p]['later']['n']})" for name,p in zip(names,panels,strict=True)])
    ax.invert_yaxis()
    ax.grid(axis="x", color="#DDE4EB",lw=.8)
    legend = ax.legend(loc="upper left",ncol=3,frameon=False,fontsize=9,labelcolor=ink,
                       bbox_to_anchor=(-.04,-.113),columnspacing=1.1,handlelength=1.)
    legend.set_in_layout(False)
    right.set_title("Matched memory at each drop",size=12,loc="left",weight="bold",color=ink,pad=17)
    right.axvspan(1.5,3.5,color="#EDEFF6")
    right.grid(axis="y",color="#DDE4EB",lw=.8)
    for p,label,style,marker in (("visible","Arm changed","-","o"),("hidden","Same arm","--","s")):
        values = [v["estimates"]["carry"]["mae"] for v in scores[p]["slot"]]
        right.plot(range(6),values,linestyle=style,lw=2.,marker=marker,ms=6,
                   markerfacecolor=teal if p=="visible" else "white",color=teal,label=label)
    right.set_xticks(range(6), ["A1","A2","B1","B2","A3","A4"])
    right.set_ylim(0,360)
    right.set_yticks([0,100,200,300])
    right.legend(loc="upper left",bbox_to_anchor=(-.03,-.113),frameon=False,ncol=2,fontsize=9,labelcolor=ink)
    fig.text(.03,.092,"In the first two panels spin direction reverses on B. Only the first also changes the arm and camera mount.",
             size=9.5,color=grey)
    fig.text(.03,.046,"CL1884 varies spin by release. Desk has one arm and no Ready record. Each point on the right covers one to four readable flights.",
             size=9.5,color=grey)
    fig.savefig(ROOT/"transfer.png",dpi=150)


if __name__ == "__main__":
    main()
