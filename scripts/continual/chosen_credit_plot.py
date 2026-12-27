"""CL1934. Compare early reliability and movement on the paired switch histories."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from . import chosen_credit_score as source


def main():
    study = source.read(source.RESULT)
    groups = [study["report"][k] for k in ("constant_first","speed_first")]
    modes = ["rehearsal","mixed","frozen","online","reset"]
    labels = ["Rehearsal only","Later motor only","Prior + optical cue",
              "Online values","Reset between drops"]
    blue,teal,paper,ink = "#4357A0","#027B74","#FAF9F6","#172D40"
    fig = plt.figure(figsize=(11.6,5.3),facecolor=paper)
    fig.text(.05,.88,"The same total can hide a different tradeoff",fontsize=21,weight="bold",color=ink)
    fig.text(.05,.808,"48 simulated drops with unannounced changes. Every policy earned 45 openings.",fontsize=12,color=ink)
    a,b = [fig.add_axes(bounds,facecolor=paper) for bounds in ((.25,.21,.35,.45),(.69,.21,.245,.45))]
    y = -np.arange(len(modes))
    for ax in (a,b):
        ax.set(ylim=(-4.55,.55))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelcolor=ink,labelsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    a.set_yticks(y,labels)
    a.tick_params(pad=13)
    reach = np.array([sum(np.array(g[k]["reach"][:3]) for g in groups) for k in modes])
    joint = np.array([sum(g[k]["motion"]["measured"]["rapid"] for g in groups) for k in modes])
    a.set_xlim(0.,51)
    b.set_xlim(0.,118)
    a.set_title("Additional powered lifts",fontsize=13,color=ink,weight="bold",loc="left",pad=14)
    b.set_title("Rapid measured turns",fontsize=13,color=ink,weight="bold",loc="left",pad=14)
    for offset,j,color in ((0,1,teal),(reach[:,1],2,blue)):
        a.barh(y,reach[:,j],left=offset,height=.65,color=color)
    b.barh(y,joint,height=.65,color="#B66335")
    for pos,(_,two,three),turns in zip(y,reach,joint,strict=True):
        a.text(two/2,pos,str(two),color="white",fontsize=11,weight="bold",ha="center",va="center")
        if three:
            a.text(two+three/2,pos,str(three),color="white",fontsize=11,weight="bold",ha="center",va="center")
        a.text(two+three+1,pos,str(45+two+three),color=ink,fontsize=11,va="center")
        b.text(turns+2,pos,str(turns),color=ink,fontsize=11,va="center")
    fig.text(.25,.123,"Second",fontsize=11,color=teal,weight="bold")
    fig.text(.327,.123,"Third",fontsize=11,color=blue,weight="bold")
    fig.text(.39,.123,"Totals include openings",fontsize=11,color=ink)
    fig.text(.05,.041,"CL1934   /   Paired responsive histories from CL1925. Each value update used only the chosen trajectory.",fontsize=10,color=ink)
    fig.savefig(source.ROOT/"choices.png",dpi=130)
    plt.close(fig)


if __name__=="__main__":
    main()
