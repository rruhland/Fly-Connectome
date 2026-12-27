"""CL1910. Independent cross-check and post hoc diagnosis of strike changes."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .low_return_panel import ROOT, RESULT, ROLE, source


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def verify(rows,donor):
    """Check all reference controls, including the two no-release offers."""
    assert len(rows)==24 and donor["holds"]==[24,25]
    for row,ref in zip(rows,donor["rows"],strict=True):
        base = row["base"]
        assert ref["seed"]==row["seed"]
        for k in ("start","stop","deadline"):
            assert row[k]==ref[ROLE][k]
        for k in ("pitch","shifts","upper","n","high","floor","strong","hits"):
            assert base[k]==ref[ROLE][k]
        assert base["motion"]==ref[ROLE]["own"]


def impact(rows,k):
    a = np.array([r["base"]["hits"][1] for r in rows])
    b = np.array([r[k]["hits"][1] for r in rows])
    y = b-a
    return dict(speed_gain=np.mean(y[:,0]),rise_gain_mm=np.mean(y[:,1])*1000,
                higher=np.sum(y[:,1]>1.e-8),lower=np.sum(y[:,1]<-1.e-8),
                unchanged=np.sum(abs(y[:,1])<=1.e-8),different_time=np.sum(abs(y[:,3])>1.e-8),
                lost=[r["seed"] for r in rows if r[k]["n"]<r["base"]["n"]],
                gained=[r["seed"] for r in rows if r[k]["n"]>r["base"]["n"]])


def figure(summary):
    import matplotlib.pyplot as plt
    keys = ["base","age","latest","carry","frozen","constant","shift"]
    labels = ["Original","Age alone","Latest","Running mean","First lesson","Prior study + age","Fixed phase shift"]
    colors = ["#4d6077","#8994a3","#8994a3","#04695a","#8994a3","#04695a","#8994a3"]
    fig,ax = plt.subplots(1,2,figsize=(9,3.65),layout="constrained",gridspec_kw={"width_ratios":[1.4,1]})
    for j,title in enumerate(("Contact timing error, ms","Powered returns, 45 mm")):
        values = [summary["later"][k]["mae"] if j==0 else summary["mechanics"][k]["n"] for k in keys]
        bars = ax[j].barh(np.arange(len(keys)),values,color=colors,height=.72)
        ax[j].bar_label(bars,fmt="%.1f" if j==0 else "%.0f",padding=4)
        ax[j].set_yticks(range(len(keys)),labels if j==0 else [])
        ax[j].set_xlim(0,41 if j==0 else 19)
        ax[j].invert_yaxis()
        ax[j].spines[["top","left","right"]].set_visible(False)
        ax[j].tick_params(axis="y",length=0)
        ax[j].set_title(title,loc="left",fontsize=12,fontweight="bold")
        ax[j].set_xlabel("19 later predictions" if j==0 else "24 offers, matched replay")
    fig.savefig(ROOT/"timing.png",dpi=160)
    plt.close(fig)


def main():
    original = ROOT.parent/"cl1909_motion_return"/"results.json.gz"
    rows = read(RESULT)["rows"]
    verify(rows,read(original))
    summary = json.loads((ROOT/"summary.json").read_bytes())
    changed = [r for r in rows if r["first_command"] is not None]
    stats = dict(verified=len(rows),changed=len(changed),
                 lessons_changed=sum(r["live"]["lesson"]!=r["recorded"]["lesson"] for r in rows),
                 lead_ms=np.median([r["recorded"]["lead_ms"] for r in changed]),
                 outcomes={k:impact(changed,k) for k in summary["mechanics"]},
                 pins={str(p):sha256(p.read_bytes()).hexdigest() for p in (RESULT,original,ROOT/"summary.json")})
    source.save(ROOT/"audit.json",stats)
    figure(summary)


if __name__=="__main__":
    main()
