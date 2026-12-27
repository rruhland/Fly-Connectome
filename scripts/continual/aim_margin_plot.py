"""CL1898. Paired openings and coverage on additional installations."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("artifacts/cl1898_aim_margin")


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    ink,muted,light,blue,green,amber = "#162f43","#496072","#c6d3de","#3478b8","#007869","#c55f32"
    high = read(ROOT/"results.json.gz")["rows"]["80"][:24]
    wide = read(ROOT.parent/"cl1894_wider_table"/"results.json.gz")["rows"]
    static = read(ROOT/"stationary.json.gz")["rows"]
    fig = plt.figure(figsize=(11.0,5.35))
    fig.text(.055,.91,"A single paddle view helped recover eight missed starts",color=ink,size=17,weight="bold")
    fig.text(.055,.85,"Simulated high releases   ·   24 matched drops in six groups   ·   Each column follows the same drop",size=11,color=muted)
    ax = fig.add_axes([.215,.555,.715,.21])
    for j,(rows,k) in enumerate(((high,"normal"),(wide,"wider"),(high,"aim"))):
        v = [r[k] for r in rows]
        for i,r in enumerate(v):
            c = light if r["onset"] is None else (amber,blue,green)[r["n"]]
            ax.scatter(i,j,marker="s",s=235,color=c)
        ax.text(24.2,j,str(sum(r["n"] for r in v)),ha="center",va="center",color=ink,weight="bold",size=11)
    for p in np.arange(3.5,23,4):
        ax.axvline(p,color=light,lw=.9)
    ax.set_yticks([0,1,2],["As placed","Wider lens","One re-aim"])
    ax.set(ylim=(2.55,-.55),xlim=(-.5,24.9),xticks=[])
    ax.tick_params(length=0,pad=12,labelcolor=ink,labelsize=11)
    ax.text(24.2,-.68,"Lifts",ha="center",color=ink,weight="bold")
    ax.spines[:].set_visible(False)
    for x,c,name in zip((.223,.38,.555,.703),(light,amber,blue,green),
                        ("No start","Start, no lift","One lift","Two lifts"),strict=True):
        fig.text(x,.493,"■",color=c,size=14)
        fig.text(x+.024,.495,name,color=muted,size=10)
    fig.text(.055,.389,"Both held heights visible on 96 other setups",size=13,color=ink,weight="bold")
    bar = fig.add_axes([.30,.111,.61,.227])
    for j,k in enumerate(("original","angle","margin","fit")):
        v = sum(r["modes"][k]["complete"] for r in static)
        bar.barh(j,96,color="#edf2f6",height=.61)
        bar.barh(j,v,color=green if k=="margin" else "#648296",height=.61)
        bar.text(v+1,j,str(v),va="center",size=10,weight="bold",color=ink)
    bar.set_yticks(range(4),["As placed","Earlier angle check","One re-aim","Angle and distance"])
    bar.set(ylim=(3.45,-.45),xlim=(0,96),xticks=[])
    bar.tick_params(length=0,pad=12,labelcolor=ink,labelsize=10)
    bar.spines[:].set_visible(False)
    fig.text(.055,.042,"The lower comparison uses stationary simulated pictures only. Seeing the ball does not guarantee a legal start.",size=10,color=muted)
    fig.savefig(ROOT/"coverage.png",dpi=140)


if __name__=="__main__":
    main()
