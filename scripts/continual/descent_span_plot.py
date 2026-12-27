"""CL1835. Paired scores and the distinction between the two camera ages."""
import gzip
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

ROOT = Path("artifacts/cl1835_descent_span")


def draw():
    data = json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes()))
    rows = [r for r in data["rows"] if "proof" in r]
    ink, sea, red = "#173344","#00746c","#bc421d"
    plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":ink,
                         "xtick.color":ink,"ytick.color":ink,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False})
    fig,(a,b) = plt.subplots(1,2,figsize=(10,7.3),gridspec_kw={"width_ratios":[.9,1.3]})
    fig.subplots_adjust(left=.104,right=.96,bottom=.17,top=.787,wspace=.105)
    fig.text(.035,.94,"Ten openings recovered, three direction conflicts",size=19,weight="bold")
    fig.text(.035,.897,"18 simulated drops with early size errors   /   consecutive powered bounces   /   development data",size=11)
    values = np.array([[r[m]["n"] for m in ("ordinary","strict","double","span")] for r in rows])
    a.imshow(values,vmin=0,vmax=3,cmap=ListedColormap(["#fae2d7","#b7e9dd","#179080","#055456"]),aspect="auto")
    a.set_xticks(range(4),["Original","Narrow","Paired\nloss","Across\ngap"])
    a.xaxis.tick_top()
    a.set_yticks(range(len(rows)),[str(r["seed"]) for r in rows])
    a.set_yticks(np.arange(.5,len(rows)-1),minor=True)
    a.set_xticks(np.arange(.5,3),minor=True)
    a.grid(True,which="minor",color="white",lw=1.4)
    a.tick_params(which="both",length=0,pad=6)
    for (j,k),n in np.ndenumerate(values):
        a.text(k,j,str(n),ha="center",va="center",weight="bold",color=ink if n<2 else "white")
    for k,total in enumerate(values.sum(axis=0)):
        a.text(k,len(rows)+.28,str(total),ha="center",weight="bold")
    a.text(-.59,len(rows)+.28,"Total",ha="right",weight="bold")
    b.set_ylim(a.get_ylim())
    b.set_xlim(60,155)
    b.set_xticks([70,90,110,120,130,150])
    b.xaxis.tick_top()
    b.tick_params(axis="x",length=0)
    b.set_yticks([])
    b.grid(axis="x",color="#e7eef2")
    b.axvspan(120,155,color="#faf2e8")
    b.axvline(120,color="#9a7f62",ls="--",lw=1)
    b.set_title("Age of the earlier position at the two polls (ms)",loc="left",fontsize=11,pad=10)
    for j,r in enumerate(rows):
        if not r["event"]:
            b.text(63,j,"No estimate",size=9,va="center",color="#687d87")
            continue
        e = r["event"]
        x = 1000*(e["read"]-e["anchor"])
        before = x-1000/30
        opposite = e["contrast"]>0
        b.plot([before,x],[j,j],lw=1.5,color="#abc0c6")
        b.scatter([before],[j],s=32,edgecolor=ink,facecolor="white",zorder=4)
        b.scatter([x],[j],s=55 if opposite else 36,c=red if opposite else sea,
                  marker="X" if opposite else "o",zorder=4)
    b.text(60,len(rows)+.28,"○  Prior poll",size=10)
    b.text(85,len(rows)+.28,"●  New position",size=10,color=sea)
    b.text(120,len(rows)+.28,"×  Sign conflict",size=10,color=red)
    fig.text(.035,.062,"The player checks the 120 ms limit after it processes new measurements. In nine saved openings the older point")
    fig.text(.035,.032,"was already past 120 ms at arrival. Direction is compared with the adjacent camera estimate, without contact labels.")
    fig.savefig(ROOT/"timing.png",dpi=154)
    plt.close(fig)


if __name__=="__main__":
    draw()
