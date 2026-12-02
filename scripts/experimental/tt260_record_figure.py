"""Plot the actual (not requested or inferred) receives on TT260's verified long point."""
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
import numpy as np

from . import tt260_record_witness as w
from .tt4_transfer_trial import _read

OUT=w.t.ROOT/"record-13905.png"
COLORS={"left":"#147d92","center":"#a7591d","right":"#765cae","touched_before_plane":"#6b7280"}


def draw():
    d=_read(w.RECORD)
    fig,ax=plt.subplots(1,2,figsize=(10.2,4.2),layout="constrained",gridspec_kw={"width_ratios":[1.1,1.]})
    traces=[np.asarray(p["native_path"])[:,[1,2]] for p in d["paths"]]
    by_sector=[p["depth_sector"].split("/")[0] for p in d["paths"]]
    colors=[COLORS[s] for s in by_sector]
    ax[0].add_patch(Rectangle((-.7625,-1.37),1.525,1.37,facecolor="#edf2f7",edgecolor="#64748b"))
    ax[0].add_collection(LineCollection(traces,colors=colors,alpha=.24,linewidth=.8))
    b=np.asarray([p["bounce"] for p in d["paths"]])
    ax[0].scatter(b[:,0],b[:,1],c=colors,s=7,alpha=.56,linewidths=0)
    ax[0].axhline(-1.52,color="#64748b",linestyle="--",linewidth=.8)
    ax[0].set(xlim=(-.8,.8),ylim=(-1.78,.04),xlabel="Side to side x (m)",ylabel="Court depth y (m)",
              title="Actual post-bounce paths")
    ax[0].text(-.73,-1.50,"Measurement plane",fontsize=8,color="#334155",va="bottom")
    for x in (-.09,.09):
        ax[1].axvline(x,color="#cbd5e1",linewidth=.75)
    for z in (1.,1.08):
        ax[1].axhline(z,color="#cbd5e1",linewidth=.75)
    counts=Counter(by_sector)
    for k in ("left","center","right"):
        marked=[p["measure"][:2] for p,c in zip(d["paths"],by_sector,strict=True) if c==k]
        if marked:
            x,z=np.asarray(marked).T
            ax[1].scatter(x,z,s=17,color=COLORS[k],label=f"{k.title()} ({counts[k]})",alpha=.72,linewidths=0)
    ax[1].legend(loc="upper center",ncol=3,frameon=False,fontsize=8)
    ax[1].set(xlabel="Side to side x (m)",ylabel="Ball-center height z (m)",title="Measured at y = −1.52 m",
              xlim=(-.4,.4),ylim=(.92,1.18))
    ax[1].text(.5,.035,f"{counts['touched_before_plane']} shots touched before this plane",
               transform=ax[1].transAxes,ha="center",fontsize=8,color="#334155")
    for a in ax:
        a.spines[["top","right"]].set_visible(False)
    fig.suptitle("One verified stock-arm point · 120 arm returns and 120 opponent returns",fontsize=13,fontweight="bold")
    fig.savefig(OUT,dpi=180,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw()
