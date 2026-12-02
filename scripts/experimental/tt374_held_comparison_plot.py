"""Plot every enrolled held point, including absent opening deliveries."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .tt4_transfer_trial import _read

ROOT = Path("artifacts/tt374_functional_online")


def plot():
    data = _read(ROOT/"results.json")["frozen"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.8), sharex=True, layout="constrained")
    styles = [("after-six", "Six-game checkpoint", "#36454f", "o"),
              ("fifo", "After 24 more games, keep recent", "#047c79", "s"),
              ("guard", "After 24 more games, protect used movements", "#ac4a22", "^")]
    for ax, (deck,title) in zip(axes, (("fresh","New launches"),("reuse","Previously evaluated launches")), strict=True):
        roles = data[deck]["roles"]
        ids = roles["after-six"]["ids"]
        if any(roles[k]["ids"] != ids for k,*_ in styles):
            raise ValueError("A held lineup changed")
        for j, ident in enumerate(ids):
            values = [roles[k]["own"][j] for k,*_ in styles]
            ax.plot([min(values),max(values)],[j,j],c="#b1bbbd",lw=1.4,zorder=0)
        for offset, (k,label,color,marker) in zip((-.14,0,.14),styles,strict=True):
            ax.scatter(roles[k]["own"],np.arange(len(ids))+offset,label=label,c=color,marker=marker,s=43,zorder=3)
        ax.set(yticks=range(len(ids)),yticklabels=ids,xlim=(-1,33),xticks=range(0,31,5),xlabel="Consecutive legal arm returns")
        ax.set_title(title,fontsize=13)
        ax.invert_yaxis()
        ax.grid(axis="x",color="#e2e6e8",lw=0.7)
        ax.spines[["top","right","left"]].set_visible(False)
    axes[0].set_ylabel("Launch")
    fig.suptitle("What another 24 practice games changed on each launch", fontsize=16, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    fig.savefig(ROOT/"held-comparison.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    plot()
