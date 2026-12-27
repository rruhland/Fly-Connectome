"""CL1896. Horizontal forecast and matched-time movement."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("artifacts/cl1896_low_deceleration")


def main():
    data = json.loads(gzip.decompress((ROOT/"summary.json.gz").read_bytes()))
    o, m = data["optics"]["all"], data["motion"]["all"]
    ink, grey, green, orange = "#12334C","#455C72","#007B70","#B95228"
    fig, axes = plt.subplots(1,2,figsize=(11,4.05))
    fig.subplots_adjust(left=.205,right=.96,bottom=.33,top=.69,wspace=.225)
    fig.text(.035,.893,"When the direction is clear, how far can the blade still move?",
             weight="bold",fontsize=14,color=ink)
    fig.text(.035,.81,"60 simulated drops. Dots show the mean absolute change in blade position at a shared collision time.",
             color=grey,fontsize=10)
    names = ("activation","low","early","rise")
    labels = ("At activation","First low gap","Slowing or rising","Confirmed rise")
    ax, arm = axes
    for a, title in zip(axes,("Forecast error   ·   mm","Blade movement   ·   mm"),strict=True):
        a.set_axisbelow(True)
        a.spines[:].set_visible(False)
        a.tick_params(length=0,pad=6,colors=ink)
        a.grid(axis="x",color="#DDE5EB",lw=.85)
        a.set_title(title,color=ink,fontsize=11,weight="bold",loc="left",pad=12)
        a.set_ylim(3.65,-.6)
    ax.set_yticks(range(4),labels)
    ax.set_xlim(0,32)
    arm.set_yticks([])
    arm.set_xlim(0,2.5)
    for i,k in enumerate(names):
        v = o[k]["mae"]
        ax.barh(i,v,color=green,height=.52)
        ax.text(v+.55,i,f"{v:.1f}",va="center",fontsize=9,color=ink)
        delta,_,end = m[k]["depth"]
        arm.plot([0,end],[i,i],lw=3,color="#F1CCB8",solid_capstyle="round")
        arm.scatter(delta,i,color=orange,zorder=4,s=56)
        arm.scatter(end,i,color=orange,zorder=3,s=72,marker="|")
        arm.text(delta+.06,i-.26,f"{delta:.3f}",va="center",fontsize=9,color=ink)
    fig.text(.035,.12,"Left uses 52 readable flights. Right uses 55–56 paired interventions. End ticks show the largest change.",
             color=grey,fontsize=9.5)
    fig.text(.035,.06,"Blade positions are compared at the earlier second contact. Camera observations stay fixed after actions diverge.",
             color=grey,fontsize=9.5)
    fig.savefig(ROOT/"authority.png",dpi=150)


if __name__=="__main__":
    main()
