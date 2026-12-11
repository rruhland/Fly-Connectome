"""Plot whole-streak survival from completed acquisitions and independent retention trials."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .tt4_transfer_trial import _read


def main():
    root = Path("artifacts/tt588_earn_once")
    first = _read(Path("artifacts/tt584_population_motor/results.json"))["exam"]
    release = _read(root/"results.json")["panels"]
    cohorts = [("Direct controller throughout", "24 fresh starts", first["fresh"]),
               ("Switch after first return", "24 different fresh starts", release["fresh"]),
               ("Switch after first return", "12 previously played starts", release["retention"])]
    fig, axs = plt.subplots(1,3,figsize=(12.6,4.45),sharey=True)
    fig.subplots_adjust(top=.74,bottom=.21,left=.075,right=.985,wspace=.12)
    fig.suptitle("How long does a rally last?",x=.075,ha="left",fontsize=17,fontweight="bold")
    fig.text(.075,.865,"Fraction of complete streaks reaching each return count",fontsize=11)
    for ax,(title,sub,p) in zip(axs,cohorts):
        for role,color,label in (("stock","#3e5669","Retained arm"),("trained","#008678","Learned arm")):
            scores=np.array(p["overall"][role]["scores"])
            k=np.arange(33)
            ax.step(k,(scores[:,None]>=k).mean(axis=0),where="post",label=label,color=color,linewidth=2.4)
        ax.axhline(.5,color="#a5a9ad",linewidth=.9,linestyle="--",zorder=0)
        ax.axvline(30,color="#ab673d",linewidth=1.3,linestyle=":",zorder=0)
        ax.set_title(title+"\n"+sub,fontsize=10.5,loc="left")
        ax.set(xlim=(0,32),ylim=(-.025,1.03),xticks=[0,5,10,20,30],yticks=[0,.25,.5,.75,1])
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis="y",alpha=.13)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(length=3)
        ax.set_xlabel("Legal arm returns")
    axs[0].legend(frameon=False,fontsize=9,loc="upper right")
    fig.text(.075,.04,"Dotted line marks 30 returns. The goal requires a median of 30 and a separately verified streak of 100.",fontsize=9)
    fig.savefig(root/"rally-survival.png",dpi=145,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
