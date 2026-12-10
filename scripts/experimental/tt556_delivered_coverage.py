"""Map physically delivered shots from the new frozen pupil's ordinary games."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from . import tt537_delivered_coverage as coverage
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt556_relative_replication")


def read_games(paths):
    rows = []
    for path in paths:
        game = _read(path)
        if not game["complete"]:
            raise ValueError(f"Incomplete enrolled streak in {path}")
        count = 0
        for p in game["points"]:
            before = None
            for r, state in zip(p["placements"]["delivered"], rally_outcomes(p["events"]), strict=True):
                if not r["near_bounce"] or bool(r["near_landed"]) != state["legal"]:
                    raise ValueError("Delivery and independently awarded score differ")
                x,y = r["near_bounce"]["ball"][:2]
                rows.append(dict(width=p["card"]["exposure"],x=x,y=y,legal=state["legal"],answered=state["powered"],
                                 receive_line=r["receive_line"],lateral_step=None if before is None else x-before))
                before=x
                count+=state["legal"]
        if count != game["returns"]:
            raise ValueError("Scored return missing from native stroke stream")
    return rows


def plot(panels):
    fig, axes = plt.subplots(1,3,figsize=(11.3,4.8),sharex=True,sharey=True)
    fig.subplots_adjust(top=.77,bottom=.19,left=.075,right=.985,wspace=.1)
    fig.suptitle("Where the opponent’s shots landed",x=.075,y=.97,ha="left",fontsize=19,fontweight="bold")
    for ax,(name,rows) in zip(axes,panels.items(),strict=True):
        ax.add_patch(Rectangle((-.7625,-1.37),1.525,1.37,facecolor="#e4f0ef",edgecolor="#708786",lw=1))
        ax.plot([-.7625,.7625],[0,0],lw=3,color="#345958")
        ax.plot([0,0],[-1.37,0],lw=1.5,color="white")
        for paid,marker,color in ((True,"o","#007669"),(False,"x","#b54520")):
            group=[r for r in rows if r["legal"]==paid]
            ax.scatter([v["x"] for v in group],[v["y"] for v in group],marker=marker,color=color,
                       alpha=.62 if paid else .96,s=24 if paid else 45,linewidths=.1 if paid else 1.6)
        ax.set_title(f"{name}\n{sum(r['legal'] for r in rows)} legal returns / {len(rows)} deliveries",fontsize=10.6)
        ax.set_xlim(-.82,.82)
        ax.set_ylim(-1.42,.06)
        ax.set_aspect("equal")
        ax.set_xticks([-.5,0,.5])
        ax.set_yticks([-1.25,-1.,-.75,-.50,-.25,0])
        ax.spines[:].set_visible(False)
        ax.grid(lw=.5,alpha=.15)
        ax.tick_params(length=0,labelsize=8)
        ax.set_xlabel("Lateral position (m)",fontsize=9)
    axes[0].set_ylabel("Position from the net (m)",fontsize=9)
    fig.legend([Line2D([],[],ls="",marker="o",color="#007669"),Line2D([],[],ls="",marker="x",color="#b54520")],
               ["Arm returned legally","Arm fault"],loc="upper right",bbox_to_anchor=(.985,.963),ncol=2,frameon=False,fontsize=10)
    fig.text(.075,.065,"Top view of the arm’s half. The record came on a previously tested start. The two right panels show all 24 prospectively assigned starts.",fontsize=9)
    fig.savefig(ROOT/"arrival-coverage.png",dpi=155,facecolor="white")
    plt.close(fig)


def main():
    fresh=[ROOT/f"fresh-{i:02d}-learned.json.gz" for i in range(24)]
    record=ROOT/"retention-00-learned.json.gz"
    target=_read(record)
    if len(target["points"])!=1 or target["points"][0]["card"]["id"]!=3719 or target["returns"]!=53:
        raise ValueError("Wrong record source")
    ordinary=read_games(fresh)
    panels={"53-return streak":read_games([record]),"12 fresh compact starts":[r for r in ordinary if r["width"]=="compact"],
            "12 fresh lateral starts":[r for r in ordinary if r["width"]=="lateral"]}
    stats={k:dict(**coverage.summarize(v),answered=sum(r["answered"] for r in v)) for k,v in panels.items()}
    _write(ROOT/"arrival-coverage.json",dict(sources={p.name:_hash(p) for p in [record,*fresh]},panels=stats,
        meaning="Native legal opponent landings. All subsequent delivered shots stay with their original physical point. Evaluation geometry is kept outside the acting controller. The single record is historical and compact; the other panels are prospectively assigned under the broad and compact distributions."))
    plot(panels)


if __name__=="__main__":
    main()
