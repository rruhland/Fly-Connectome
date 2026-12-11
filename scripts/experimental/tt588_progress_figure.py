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
    episodic = _read(Path("artifacts/tt585_episodic_memory/whole-results.json"))
    if not episodic["complete"]:
        raise ValueError("Wait for every preassigned protected and fresh game")
    old_memory = {"overall": {"stock":episodic["summary"]["old"]["base"]["all"],
                              "trained":episodic["summary"]["old"]["episodic"]["all"]}}
    cohorts = [("Direct controller throughout", "24 fresh starts", first["fresh"]),
               ("Switch after first return", "24 different fresh starts", release["fresh"]),
               ("Switch after first return", "12 previously played starts", release["retention"]),
               ("Protect remembered successful movements", "Same 12 previously played starts", old_memory)]
    fig, axs = plt.subplots(2,2,figsize=(10.8,7.0),sharey=True)
    fig.subplots_adjust(top=.82,bottom=.105,left=.085,right=.985,hspace=.56,wspace=.16)
    fig.suptitle("How long does a rally last?",x=.085,ha="left",fontsize=17,fontweight="bold")
    fig.text(.085,.91,"Fraction of complete streaks reaching each return count",fontsize=11)
    for ax,(title,sub,p) in zip(axs.flat,cohorts):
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
    axs.flat[0].legend(frameon=False,fontsize=9,loc="upper right")
    fig.text(.085,.018,"Dotted line marks 30 returns. The goal requires a median of 30 and a separately verified streak of 100.",fontsize=9)
    fig.savefig(root/"rally-survival.png",dpi=145,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
