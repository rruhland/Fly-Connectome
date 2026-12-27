"""CL1922. Visualize the difference between one shared fit and individual motor capacity."""
import gzip
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path("artifacts/cl1922_joint_echo")


def read(name):
    with gzip.open(ROOT/(name+".json.gz"),"rt") as f:
        return json.load(f)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    data = read("diagnostic")
    rows = read("results")["rows"]["transfer"]
    teacher = sorted(data["rows"][-24:],key=lambda r:r["i"])
    transfer = sorted([r for r in data["transfer"][-48:] if r["panel"]=="speed"],key=lambda r:r["i"])
    shared = sorted([r for r in rows if r["panel"]=="speed"],key=lambda r:r["i"])
    assert [r["seed"] for r in teacher]==[r["seed"] for r in transfer]==[r["seed"] for r in shared]
    matrix = ([[r["live"]["floor"] for r in shared]]+
              [[r[role]["floor"] for r in teacher] for role in ("live","time")]+
              [[r["scores"][k]["floor"] for r in transfer] for k in range(16)])
    names = ["Shared history","Fit here with history","Fit here without"]+[str(r["seed"]) for r in data["rows"][:16]]
    colors = ["#f6e4dd","#eff1f3","#c6d3de","#85b3c7","#00755f"]
    fig,ax = plt.subplots(figsize=(11.3,7.7))
    fig.subplots_adjust(left=.19,right=.96,top=.80,bottom=.18)
    ax.imshow(np.minimum(matrix,4),aspect="auto",cmap=ListedColormap(colors),vmin=0,vmax=4)
    for i,row in enumerate(matrix):
        for j,v in enumerate(row):
            ax.text(j,i,str(v),ha="center",va="center",color="#17314b" if v<4 else "white",
                    fontsize=9,fontweight="bold" if v>=4 else "normal")
    for x in np.arange(.5,24):
        ax.axvline(x,lw=2.8 if (x+.5)%6==0 else .4,color="white")
    for y in np.arange(.5,19):
        ax.axhline(y,lw=3 if y in (.5,2.5,6.5,10.5,14.5) else .4,color="white")
    ax.set_xticks(range(24),[f"{i:02d}" for i in range(1,25)])
    ax.set_yticks(range(19),names)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,labelsize=9,pad=7,colors="#273d50")
    ax.spines[:].set_visible(False)
    fig.text(.035,.944,"How many lifts survive a change in timing?",size=19,weight="bold",color="#172d44")
    fig.text(.035,.903,"CL1916 speed-dependent drops  ·  minimum consecutive powers over 13 timing shifts, by release",size=11,color="#38516e")
    for j in range(4):
        ax.text(j*6+2.5,-1.95,f"Setup {j+1}",ha="center",size=10,weight="bold",color="#2d566a")
    fig.text(.035,.112,"The middle two rows use a separate hindsight fit on each drop.",size=11,weight="bold",color="#172d44")
    fig.text(.035,.076,"Numbered rows reuse one CL1902 practice fit per row. Green marks four or more lifts at every timing shift.",size=10,color="#38516e")
    fig.text(.035,.043,"Recorded optics with recomputed commands, arm motion and contacts. No responsive camera rerun.",size=9,color="#53697e")
    fig.savefig(ROOT/"transfer.png",dpi=140)
    plt.close(fig)
    print(time.process_time())


if __name__=="__main__":
    main()
