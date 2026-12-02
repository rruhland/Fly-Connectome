"""Combine independently assigned ordinary starts played by the same frozen arm."""
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

from . import tt272_reachable_coverage as area
from . import tt321_early_opportunities as prior
from . import tt330_ordinary_proof as new
from .tt4_transfer_trial import _hash, _read, _write


def run():
    source, key = new.SOURCES["stock"]
    files = [(f, f.parent / "coverage" / f.name) for f in prior.SOURCES]
    files.append((source / (key + ".json.gz"), new.ROOT / "stock.json.gz"))
    releases = {}
    offers = []
    failed = []
    inputs = {}
    fixed = None
    zones = defaultdict(Counter)
    low_miss_phase = defaultdict(Counter)
    for tape, path in files:
        arena, verified = _read(tape), _read(path)
        if verified["source_sha256"] != _hash(tape):
            raise ValueError(f"Stale trajectory audit for {tape}")
        inputs[str(tape)] = dict(tape=_hash(tape), replay=_hash(path))
        for row, game in zip(arena["rows"], verified["games"], strict=True):
            shot = row["shot"]["id"]
            if shot != game["id"] or shot in releases:
                raise ValueError("Overlapping or mismatched measured releases")
            signature = (arena["ready"], row["memory"]["before"], arena["optical_sha256"])
            if fixed is None:
                fixed = signature
            if signature != fixed or row["memory"]["after"] != row["memory"]["before"]:
                raise ValueError("Frozen physical receiver changed")
            receipts = [q for q in game["requests"] if q["delivery"]]
            if game["score"] != [sum(q["paid"] for q in receipts), len(receipts)]:
                raise ValueError("Omitted a return or legal incoming ball")
            actual = {o["leg"]: o for o in row["placements"]["delivered"]}
            releases[shot] = game["score"]
            for q in game["requests"]:
                if not q["delivery"]:
                    failed.append(dict(shot=shot, leg=q["leg"], reason=q["outcome"]))
                    continue
                xyz = q["xyz"]
                if xyz is None:
                    raise ValueError("An actual ball lacks a spatial witness")
                x, _, z = xyz
                side = "left" if x < -.25 else "right" if x > .25 else "middle"
                height = "low" if z < 1 else "high" if z >= 1.25 else "mid"
                if q["paid"]:
                    outcome = "paid"
                elif actual[q["leg"]]["near_contact"]:
                    outcome = "touch_fault"
                else:
                    outcome = "no_touch"
                zones[f"{height}_{side}"][outcome] += 1
                if height == "low" and outcome != "paid":
                    phase = "opening" if q["leg"] == 0 else "later"
                    low_miss_phase[phase][outcome] += 1
                offers.append((shot, xyz, q["paid"]))
    poses = area.calibration()
    grids = {g[0]: area.analyze(poses, offers, g) for g in area.GRIDS}
    grid = grids["standard"]
    scores = [s[0] for s in releases.values()]
    result = dict(inputs=inputs, frozen_memory=fixed[1], exposures=len(offers), paid=sum(scores),
                  released=len(scores), scores=releases, median=float(np.median(scores)),
                  survival={n: sum(s >= n for s in scores) for n in (1, 5, 15, 30, 100)},
                  undelivered=failed, zones=dict(zones), low_miss_phase=dict(low_miss_phase), grids=grids)
    _write(new.ROOT / "pooled-stock.json", result)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.8), width_ratios=[1.3, 1], layout="constrained")
    labels = ("No measured offer", "Under 5 starts", "5+ starts, below 90%", "5+ starts, 90%+ returned")
    colors = ("#e1e5e9", "#adaac7", "#ce704b", "#287f73")
    for cell in grid["cells"]:
        if not cell["supported"]:
            continue
        ix = (0 if not cell["offers"] else 1 if cell["starts"] < 5
              else 2 if cell["paid"] < .9*cell["offers"] else 3)
        ax.add_patch(Rectangle((.1*cell["ix"], .05*cell["iz"]), .1, .05,
                               facecolor=colors[ix], edgecolor="white", lw=.8))
    ax.autoscale()
    ax.set(aspect="equal", xlabel="Lateral position (m)", ylabel="Height (m)",
           title="Returns within the measured arm workspace")
    ax.legend(handles=[Patch(color=c, label=s) for c, s in zip(colors, labels, strict=True)],
              loc="upper center", bbox_to_anchor=(.5, -.19), ncol=2, fontsize=8)
    levels = list(result["survival"])
    bars = bx.barh(range(len(levels)), list(result["survival"].values()), color="#287f73")
    bx.bar_label(bars, padding=3)
    bx.set(yticks=range(len(levels)), yticklabels=levels, xlim=(0, len(scores)),
           xlabel=f"Games reaching this length (of {len(scores)})", ylabel="Legal arm returns",
           title="Whole-game consistency")
    bx.invert_yaxis()
    bx.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Ordinary reactive opponent · one frozen arm · {len(scores)} distinct starts")
    fig.savefig(new.ROOT / "pooled-stock.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    run()
