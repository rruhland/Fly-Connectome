"""Show both legality changes at +.04 on the withheld ordinary matched receives."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT=Path("artifacts/tt516_recurring_error")


def load_cases():
    cases=[]
    for path in sorted((ROOT/"contrasts").glob("*.json.gz")):
        with gzip.open(path) as f:rec=json.load(f)
        c=rec.get("case",{})
        if c.get("role")!="independent_hold":continue
        branches={b["amount"]:b for b in rec.get("branches",[]) if b.get("target")}
        if 0 in branches and .04 in branches and branches[0]["target"]["legal"]!=branches[.04]["target"]["legal"]:
            cases.append((c,branches))
    if len(cases)!=2:raise ValueError("Require both withheld legality changes")
    return sorted(cases,key=lambda r:r[1][0]["target"]["legal"])


def flight(branch):
    contact=branch["target_contact"]
    end=next(e for e in branch["events"] if e["time"]>=contact["time"] and e["kind"] in ("bounce","point"))
    # Use only new stereo exposures; stop at the first real table bounce.
    pts=[(r["t"],r["x"][1],r["x"][2]) for r in branch["public"]
         if r["t"]%2==0 and contact["time"]<=r["t"]/60<=end["time"] and r["x"] and r["x"][4]>.9]
    return pts,end


def main():
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.1),sharex=True,sharey=True)
    colors=["#305873","#ce5a28"]
    ymax=0.
    for ax,(c,b) in zip(axes,load_cases(),strict=True):
        ax.hlines(.76,-1.37,1.37,color="#40524b",lw=2)
        ax.vlines(0,.76,.9125,color="#40524b",lw=2)
        for dose,col in zip([0,.04],colors,strict=True):
            pts,end=flight(b[dose])
            bounce=end["ball"]
            if not pts:raise ValueError("No post-contact RGB exposures")
            for seg in np.split(np.asarray(pts),np.flatnonzero(np.diff(np.asarray(pts)[:,0])>4)+1):
                ax.plot(seg[:,1],seg[:,2],color=col,lw=2.1,marker=".",ms=2.8)
            ax.plot(bounce[1],bounce[2],"o" if end["kind"]=="bounce" else "X",ms=7,color=col,mec="white",mew=1)
            ymax=max(ymax,max(v[2] for v in pts))
        word="Return rescued" if b[.04]["target"]["legal"] else "Return lost"
        ax.set_title(f"{word}   ·   receive {c['leg']+1}",loc="left",fontsize=12,fontweight="bold")
        ax.grid(axis="y",alpha=.18);ax.spines[["top","right"]].set_visible(False)
        ax.set_xlim(-1.67,1.46);ax.set_xlabel("Distance from net (m)");ax.set_xticks([-1.5,-1,-.5,0,.5,1])
    axes[0].set_ylabel("Ball height (m)")
    axes[0].set_ylim(.70,ymax+.10)
    fig.suptitle("What the earlier paddle correction changed",x=.075,ha="left",fontsize=16,fontweight="bold",y=.98)
    fig.legend(handles=[Line2D([0],[0],lw=2.5,color=col,label=n) for col,n in zip(colors,["Original arm","With correction"])]
               +[Line2D([0],[0],marker="o",color="#40524b",ls="",label="First table bounce"),
                 Line2D([0],[0],marker="X",color="#40524b",ls="",label="Long past end line")],
               loc="upper left",bbox_to_anchor=(.065,.897),frameon=False,ncol=4)
    fig.text(.075,.016,"Side view. Dots trace stereo-camera estimates after contact. The arm is on the left. End markers come from the referee.",
             fontsize=9,color="#39464b")
    fig.subplots_adjust(left=.075,right=.985,bottom=.17,top=.73,wspace=.15)
    fig.savefig(ROOT/"held-flight-comparison.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__=="__main__":main()
