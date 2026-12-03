"""Summarize all frozen checkpoints across the same 12 unseen starts."""
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

from . import tt444_conditional_prior as study
from .tt4_transfer_trial import _read, _write


def report():
    deck = _read(study.ROOT / "held-plan.json")["assessment"]
    tapes = [_read(study.ROOT / f"acquisition-{c['id']}.json") for c in deck]
    totals = []
    for n in range(study.N["practice"]+1):
        rows = [t["curve"][n] for t in tapes]
        scores = [r["own"] for r in rows]
        traces = [t["traces"][r["trace"]] for t,r in zip(tapes,rows,strict=True)]
        assert all(r["practiced_points"] == n and r["actual_probes"] == rows[0]["actual_probes"] for r in rows)
        totals.append(dict(checkpoint=n, probes=rows[0]["actual_probes"], simulation_s=rows[0]["practiced_sim_seconds"],
                           returns=sum(scores), median=median(scores), zeros=scores.count(0),
                           five_plus=sum(s >= 5 for s in scores), powered_openings=sum(t["opening_powered"] for t in traces)))
    matrix = np.array([[r["own"] for r in t["curve"]] for t in tapes])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9.2, 6.3), sharex=True,
                                      gridspec_kw=dict(height_ratios=(1, 2)), layout="constrained")
    x = np.arange(matrix.shape[1])
    top.step(x, matrix.sum(axis=0), where="mid", color="#175e70", linewidth=2.3)
    top.axhline(totals[0]["returns"], color="#73818a", linestyle="--", linewidth=1)
    top.set_ylabel("Total arm returns")
    top.spines[["top","right"]].set_visible(False)
    top.set_title("What the arm retained after each point of practice", loc="left", weight="bold", pad=9)
    edges = [-.5,.5,1.5,2.5,4.5,7.5,12.5,max(19.5,matrix.max()+.5)]
    palette = ListedColormap(["#f1f3f5","#d9e9ec","#abcfd5","#72b6b8","#3a9399","#226d78","#153e50"])
    bottom.imshow(matrix, aspect="auto", interpolation="nearest", cmap=palette, norm=BoundaryNorm(edges,palette.N))
    bottom.set_ylabel("Unseen opening")
    bottom.set_yticks(np.arange(len(deck)), [str(c["id"]) for c in deck], fontsize=8)
    bottom.set_xticks(np.arange(0,len(x),2))
    bottom.set_xlabel("Completed practice points at evaluation")
    for j in range(matrix.shape[0]):
        for n in range(len(x)):
            if n == 0 or matrix[j,n] != matrix[j,n-1]:
                v = matrix[j,n]
                bottom.text(n,j,str(v),ha="center",va="center",fontsize=7,
                            color="white" if v>=5 else "#162831")
    fig.savefig(study.ROOT/"checkpoint-learning.png", dpi=150)
    plt.close(fig)
    _write(study.ROOT/"checkpoint-curve.json", dict(checkpoints=totals,
           distinct_physical_games=sum(t["distinct_physical_games"] for t in tapes),
           checkpoint_games=matrix.size, ids=[c["id"] for c in deck]))
    print(totals, flush=True)


if __name__ == "__main__":
    report()
