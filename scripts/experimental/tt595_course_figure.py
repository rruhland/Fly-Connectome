"""Plot medians from successive 24-start blocks and survival across the final untouched roster."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path("artifacts/tt595_every_receive")


def main():
    q = json.loads((ROOT/"results.json").read_text())
    colors = dict(carry="#05796c", reset="#97491b", frozen="#7a6998", stock="#293644")
    names = dict(carry="Carried learning", reset="Reset each game", frozen="Frozen start", stock="Original arm")
    fig, (left,right) = plt.subplots(1,2,figsize=(10,4.8))
    for ax in (left,right):
        ax.grid(axis="y",color="#dbe2e6",lw=.75)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
    starts = sorted(int(v) for v in q["bins"])
    for role in ("carry","reset","frozen"):
        left.plot(np.array(starts)+24, [q["bins"][str(i)][role]["median"] for i in starts],
                  marker="o",ms=4,lw=2,c=colors[role],label=names[role],alpha=.95)
    left.axvspan(169,192,color="#dae4ea",alpha=.46)
    left.set(xticks=np.array(starts)+24,xlabel="Starts played (24 in each block)",
             ylabel="Median legal arm returns",title="Learning through 192 starts",ylim=(0,None))
    left.yaxis.set_major_locator(MaxNLocator(integer=True))
    for role in ("carry","reset","frozen","stock"):
        scores=np.array(q["closing"][role]["scores"])
        n=np.arange(0,31)
        right.step(n,[(scores>=k).mean() for k in n],where="post",c=colors[role],lw=2,
                   ls="--" if role=="stock" else "-",label=names[role])
    right.set(xlim=(0,30),ylim=(-.02,1.02),xlabel="At least this many legal arm returns",
              ylabel="Share of the 24 games",title="Final 24 starts, paired across policies")
    right.yaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(*right.get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,.065))
    fig.text(.5,.035,"Each block uses different starts. Opening control is identical across all four policies.",
             ha="center",fontsize=9)
    fig.subplots_adjust(left=.08,right=.98,bottom=.28,top=.86,wspace=.28)
    fig.savefig(ROOT/"course-progress.png",dpi=150,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
