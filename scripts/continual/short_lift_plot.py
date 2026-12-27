"""CL1885. Report offer-level maxima, not a playable policy."""
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from .short_lift import ROOT


def main():
    d=json.loads((ROOT/"summary.json").read_text())
    fig,ax=plt.subplots(figsize=(9,4.8))
    fig.subplots_adjust(top=.75,bottom=.23,left=.1,right=.97)
    ink="#163451"
    fig.text(.045,.91,"The weakest drops ran out of height",fontsize=18,weight="bold",color=ink)
    fig.text(.045,.84,"Best opening rise above the paddle-speed cutoff on each activated drop. Each dot can use a different motion.",
             fontsize=10,color=ink)
    bands=(.47,.51,.55,.58,.61,.64)
    for k,name,color,off in (("all","Earlier rates and timing shifts","#35608b",-.12),
                             ("extreme","Common rate limits","#b34923",.12)):
        x,y=[],[]
        for i,t in enumerate(d[k]["start"]["rows"]):
            if t and t["qualified_first_mm"] is not None:
                g,j=divmod(i,4)
                x.append((5-g if j==2 else g)+off+(j-1.5)*.043)
                y.append(t["qualified_first_mm"])
        ax.scatter(x,y,color=color,edgecolor="white",s=45,label=name,zorder=3)
    ax.axhline(45,ls="--",color="#3e746d")
    ax.text(5.35,42,"45 mm",ha="right",color="#3e746d")
    ax.set(xticks=range(6),xticklabels=bands,ylim=(10,92),xlim=(-.45,5.45),
           xlabel="Nominal restitution band",ylabel="Best qualifying rise (mm)")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.grid(axis="y",alpha=.18)
    ax.legend(loc="upper left",frameon=False)
    fig.text(.5,.05,"CL1885   /   Fixed camera histories. Two inactive drops and one expiry without a qualifying speed omitted here.",ha="center",fontsize=9)
    fig.savefig(ROOT/"rise.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    main()
