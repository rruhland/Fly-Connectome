"""Plot representative receive locations on the independently measured SO-101 grid."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from .tt358_full_coverage import ROOT, OLD, _read


def render():
    d=_read(ROOT/"results.json")["pooled_frozen_across_laws"]
    old=_read(OLD)["grids"]["standard"]
    previous={(q["ix"],q["iz"]) for q in old["cells"] if q["paid"]}
    colors=("#eceff1","#b5d1e8","#dd945d","#237454")
    fig,ax=plt.subplots(figsize=(8.7,5.8))
    for q in d["grid"]["cells"]:
        if not q["supported"]:continue
        x,z=q["ix"],q["iz"]
        shade=0 if not q["offers"] else 1 if q["starts"]<5 else 3 if q["paid"]>=.9*q["offers"] else 2
        ax.add_patch(Rectangle((x/10,z/20),.1,.05,facecolor=colors[shade],edgecolor="white"))
        if q["offers"]:
            ax.text((x+.5)/10,(z+.5)/20,f'{q["paid"]}/{q["offers"]}',ha="center",va="center",
                    color="white" if shade==3 else "#263542",fontsize=7)
        if q["paid"] and (x,z) not in previous:
            ax.plot((x+.88)/10,(z+.84)/20,".",markersize=4,color="#172a3a")
    ax.autoscale_view()
    ax.set_xlabel("Lateral position relative to table center (m)")
    ax.set_ylabel("Ball height (m)")
    ax.set_title("Where the fixed SO-101 returned the ball",loc="left",weight="bold",pad=20)
    ax.text(0,1.014,"56 distinct starts · one frozen learner · 389 legal returns on 438 offers",
            transform=ax.transAxes,color="#455565",fontsize=10)
    ax.spines[["right","top"]].set_visible(False)
    labels=["No primary offer","Fewer than 5 starts","5+ starts, below 90% returned","5+ starts, at least 90% returned"]
    ax.legend([Patch(facecolor=c) for c in colors],labels,ncol=2,loc="upper left",
              bbox_to_anchor=(0,-.14),frameon=False,fontsize=9)
    fig.text(.125,.025,"Cells show returns / offers at one measured location per ball. Dots mark newly returned cells.",
             fontsize=8,color="#455565")
    fig.subplots_adjust(left=.12,right=.98,top=.86,bottom=.25)
    fig.savefig(ROOT/"reachable-coverage.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    render()
