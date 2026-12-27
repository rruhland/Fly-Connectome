"""CL1915. Render the eleven matched soft releases and one inactive start."""
import gzip
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path("artifacts/cl1915_velocity_match")


def main():
    with gzip.open(ROOT/"contact.json.gz") as f:
        roster = json.load(f)["records"]["rehearsal"]
    rows = [r for r in roster if r["level"]==.54]
    active = [r for r in rows if r["active"]]
    at = np.array([j for j,r in enumerate(rows) if r["active"]])
    text,muted = "#182736","#465c70"
    colors = {"observed":text,"rigid":"#B26017","impulse":"#00817D"}
    kinds = ("observed","rigid","impulse")
    fig,axs = plt.subplots(1,2,figsize=(11,6.45),dpi=135)
    fig.subplots_adjust(left=.106,right=.97,top=.746,bottom=.115,wspace=.125)
    fig.text(.034,.933,"Blade bending reduced lift on all 11 active drops",color=text,
             fontsize=19,weight="bold")
    fig.text(.034,.885,"CL1915   /   Rehearsed movement on the softer ball   /   First eligible contact",
             fontsize=11,color=muted)
    handles = [Line2D([],[],linestyle="",marker=m,markersize=8,color=colors[k],label=name)
               for k,m,name in zip(kinds,("o","D","s"),("Original simulation",
               "Rigid throughout","Bending speed removed at impact only"),strict=True)]
    fig.legend(handles=handles,ncol=3,loc="upper left",bbox_to_anchor=(.021,.865),
               frameon=False,columnspacing=1.65,handletextpad=.4,fontsize=10)
    for i,(ax,title,right,minimum) in enumerate(zip(axs,("Upward speed (mm/s)","Rise (mm)"),(300,65),(50,45),strict=True)):
        left = (0,25)[i]
        ax.set_xlim(left,right)
        ax.set_ylim(len(rows)-.5,-.5)
        ax.set_title(title,loc="left",fontsize=11,color=text,weight="bold",pad=10)
        ax.axvspan(minimum,right,facecolor="#eaf7f5",zorder=-3)
        ax.axvline(minimum,color="#799592",lw=1.1,linestyle="--")
        ax.set_yticks(range(len(rows)),[str(r["seed"]) for r in rows] if i==0 else [])
        ax.set_xticks(np.arange(left,right+1,(50,5)[i]))
        ax.tick_params(axis="both",labelsize=10,length=0,pad=6,labelcolor=muted)
        ax.spines[:].set_visible(False)
        ax.hlines(range(len(rows)),left,right,color="#dae2e8",zorder=-2,lw=.6)
        def values(k):
            return np.array([1000*r[k]["hits"][1][i] for r in active])
        ax.hlines(at,values("observed"),values("impulse"),color="#70b8af",lw=2,zorder=-1)
        for k,m,dy in zip(kinds,("o","D","s"),(0.,-.18,0.),strict=True):
            ax.scatter(values(k),at+dy,s=50,marker=m,color=colors[k],edgecolor="white",linewidth=.7)
        ax.text(.04,1.-(2.5/12.),"No activation",va="center",transform=ax.transAxes,
                color=muted,fontsize=9,bbox=dict(edgecolor="none",facecolor="white",pad=1.5))
    fig.text(.034,.025,"A powered lift requires both shaded thresholds before expiry. The impact-only change is an artificial test.",
             fontsize=10,color=muted)
    fig.savefig(ROOT/"contact.png",metadata={"Software":"CL1915"})
    print("CPU",time.process_time())


if __name__=="__main__":
    main()
