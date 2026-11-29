"""Plot the measured native flight of the one matched short-practice rescue."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import tt192_fast_credit as probe
from .tt4_transfer_trial import _read
from .tt19_view_full_game import digest_json


def flight(arena, card, row):
    arena.launch(row["shot"], card=card)
    arena.partner.reset(seed=card["seed"])
    samples = [(arena.data.time, *arena.ball.copy())]
    for u in row["actions"]:
        arena.exchange(u, np.zeros(5))
        samples.append((arena.data.time, *arena.ball.copy()))
    if digest_json(arena.events) != digest_json(row["events"]):
        raise ValueError("Native replay diverged from the adjudicated stroke")
    departure = next(e["time"] for e in row["events"] if e.get("collider") == "learner_racket")
    bounce = next(e for e in row["events"] if e["kind"] == "bounce" and e["time"] > departure)
    hit = next(e for e in row["events"] if e.get("kind") == "contact" and e.get("side") == 1)
    arr = np.array(samples)
    arc = arr[(arr[:,0] >= hit["time"]) & (arr[:,0] <= bounce["time"])]
    return np.vstack((hit["ball"], arc[:,1:], bounce["ball"]))


def main():
    result = next(row for row in _read(probe.OUT)["rows"] if row["qualified"])
    c = next(x["card"] for x in _read(probe.PLAN)["cases"] if x["id"] == result["id"])
    ready = _read(probe.mpc.BANK.with_suffix(".json"))["ready"]
    with probe.enabled(), probe.mpc.centered(ready):
        a = probe.mpc.arena()
        try:
            paths = {k:flight(a, c, result["arms"][k]) for k in ("short", "evict")}
        finally:
            a.close()

    fig, ax = plt.subplots(figsize=(8.6, 4.4), layout="constrained")
    ax.hlines(.76, -1.37, 1.37, color="#626f77", linewidth=3)
    ax.vlines(0,.76,.9125,color="#78848c",lw=4)
    ax.text(.025,.897,"Net",fontsize=10,color="#515a60")
    for k, label, color, style in [
        ("short","Four fragments from a three-return practice game","#087653","-"),
        ("evict","Same eviction, no new fragments","#ac4513","--"),
    ]:
        p = paths[k]
        ax.plot(p[:,1],p[:,2],style,color=color,lw=2.7,label=label)
        ax.plot(p[-1,1],p[-1,2],"o",color=color,markersize=7)
    ax.annotate("Legal far-side bounce",xy=paths["short"][-1,1:],xytext=(.36,.843),
                arrowprops=dict(arrowstyle="-",color="#087653"),color="#075c42")
    ax.annotate("Net, then own-half bounce",xy=paths["evict"][-1,1:],xytext=(-1.3,.818),
                arrowprops=dict(arrowstyle="-",color="#ac4513"),color="#873509")
    ax.set(xlim=(-1.7,1.5),ylim=(.735,1.62),xlabel="Distance along the table (m, net at 0)",
           ylabel="Ball center height (m)",title="The same incoming ball produced two different departures")
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False,loc="upper right",fontsize=10)
    fig.savefig(probe.ROOT / "matched-departures.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
