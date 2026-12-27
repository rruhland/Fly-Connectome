"""CL1903. Where the latest optical error helps, and where the score stops."""
import json
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("artifacts/cl1903_material_partition")


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    ink,grey,teal,ochre = "#142f48","#4f6678","#00756a","#ad5226"
    stats = read(ROOT/"results.json.gz")["stats"]["correction"]
    grades = read(ROOT/"motion.json.gz")["summary"]["menu"]
    summary = json.loads((ROOT.parent/"cl1902_repeat_damping"/"summary.json").read_text())
    forecast = summary["report"]["fixed"]["control"]
    fig = plt.figure(figsize=(11.4,5.55))
    fig.text(.04,.91,"What did the last bounce teach the arm?",weight="bold",color=ink,size=17)
    fig.text(.04,.84,"Four setups, each tested with two materials   ·   Camera lessons from earlier simulated drops only",size=11,color=grey)
    axes = [fig.add_axes([x,.292,w,.383]) for x,w in ((.18,.285),(.688,.27))]
    for a in axes:
        a.spines[:].set_visible(False)
        a.set_axisbelow(True)
        a.grid(axis="x",lw=.8,color="#dae2e9")
        a.tick_params(length=0,pad=6,colors=ink)
    ax,b = axes
    ax.set_title("Next rise error  ·  mm",weight="bold",loc="left",color=ink,size=12,pad=14)
    v = [stats["mae"][k][0] for k in ("both","setup","material","neither")]+[stats["nominal"][0]]
    ax.barh(range(5),v,color=[teal,grey,grey,grey,ochre],height=.59)
    for i,y in enumerate(v):
        ax.text(y+.6,i,f"{y:.1f}",color=ink,va="center",size=10,weight="bold")
    ax.set_yticks(range(5),["Both match","Setup only","Material only","Neither","No memory"])
    ax.set(xlim=(0,33),ylim=(4.6,-.6),xticks=[0,10,20,30])
    b.set_title("Extra powered lifts  ·  hindsight",weight="bold",loc="left",color=ink,size=12,pad=14)
    ref = forecast["base"]["n"]
    v = [grades[k]["separate"]-ref for k in ("scores","turns","jerk","tail")]
    b.set_yticks(range(4),["Preserve scores","+ Rapid turns","+ Jerk and speed","+ Settling"])
    b.barh(range(4),v,color=[teal,teal,ochre,ochre],height=.47)
    for i,y in enumerate(v):
        b.text(y+.32,i,str(y),color=ink,va="center",size=10,weight="bold")
    b.set(ylim=(3.55,-.55),xlim=(0,15),xticks=[0,4,8,12])
    fig.text(.04,.158,"36 timely follow-ups. Closer matches gave better forecasts.\nThe setup includes the arm, cameras and drop sequence.",
             color=grey,size=9.6,va="top",linespacing=1.5)
    fig.text(.526,.158,"48 offers. Each row adds a per-drop requirement.\nEven choosing the best of eight rules, no gains survived all four.",
             color=grey,size=9.6,va="top",linespacing=1.5)
    fig.savefig(ROOT/"comparison.png",dpi=140)


if __name__=="__main__":
    main()
