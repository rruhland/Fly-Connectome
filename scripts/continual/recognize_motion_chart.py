"""CL1916. Show changes, choices and powered prefixes on matched histories."""
import gzip
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from . import recognize_motion_report as score


def main():
    data = json.loads(gzip.decompress(score.REPORT.read_bytes()))
    ink,muted,white = "#152d43","#475f75","#ffffff"
    palette = ["#eef3f6","#176b67"]
    fig = plt.figure(figsize=(12.5,8.3),facecolor=white)
    fig.text(.055,.94,"Does earlier experience change the next movement?",color=ink,weight="bold",fontsize=19)
    fig.text(.055,.902,"Four simulated setups per sequence  /  six releases each  /  same starting conditions for both players",
             color=muted,fontsize=12)
    keys = ["rehearsal","mixed","carry"]
    for j,name in enumerate(score.SERIES):
        col,row = j%2,j//2
        left,top = .072+col*.476,.80-row*.35
        track = data["paths"][name]
        a = fig.add_axes([left,top-.211,.22,.201])
        xs = np.arange(6)
        trace = track["paths"]["carry"]
        a.set_xlim(-.58,5.58)
        a.set_ylim(3.6,-.6)
        for t in trace:
            g,x = divmod(t["i"],6)
            a.scatter(x,g,s=675,marker="s",color=palette[t["j"]],zorder=1)
            a.text(x,g,str(t["n"]),ha="center",va="center",color=white if t["j"] else ink,weight="bold",fontsize=12)
        a.set_xticks(xs,["C" if s=="constant" else "S" for s in track["laws"][:6]])
        a.xaxis.tick_top()
        a.set_yticks(range(4),["A","B","C","D"])
        a.tick_params(length=0,colors=muted,labelsize=10)
        for s in a.spines.values():
            s.set_visible(False)
        b = fig.add_axes([left+.24,top-.211,.157,.201])
        counts = data["report"][name]
        for m,x in enumerate(keys):
            color = palette[1] if x=="carry" else muted
            b.text(0,2-m+.2,["Rehearsal","Mixed","Memory"][m],color=color,fontsize=11,weight="bold" if m==2 else "normal")
            b.barh(2-m,counts[x]["n"],height=.16,color=color)
            b.text(67,2-m,str(counts[x]["n"]),ha="right",va="center",color=ink,weight="bold",fontsize=11)
        b.set(xlim=(0,69),ylim=(-.42,2.65))
        b.axis("off")
        fig.text(left,top+.044,["Constant response","Speed-dependent response",
                  "Constant → speed-dependent → constant","Speed-dependent → constant → speed-dependent"][j],
                  fontsize=12.5,color=ink,weight="bold")
    fig.legend(handles=[Patch(color=palette[0],label="Memory chose rehearsal"),Patch(color=palette[1],label="Memory chose mixed")],
               ncol=2,loc="lower left",bbox_to_anchor=(.047,.137),frameon=False,fontsize=11,labelcolor=ink)
    fig.text(.055,.10,"Each square shows consecutive powered lifts. Bars total all 24 releases. C and S indicate the simulated impact law.",
             fontsize=11,color=muted)
    fig.text(.055,.059,"The switch histories reuse paired trials. The learner sees only earlier camera observations from its chosen movements.",
             fontsize=10,color=muted)
    fig.savefig(score.ROOT/"history.png",dpi=145)


if __name__=="__main__":
    main()
