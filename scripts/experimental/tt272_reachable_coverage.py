"""Measure sampled stock workspace coverage under the actual reactive opponent."""
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt272_reachable_coverage")
ROUTES = Path("artifacts/tt259_stock_sweep/native-routes.json.gz")
POSES = Path("artifacts/tt256_stock_reachable/atlas.json.gz")
COHORTS = {
    "entry": Path("artifacts/tt263_reactive_opponent/entry-native-audit.json.gz"),
    "carried": Path("artifacts/tt264_reactive_games/carried-native.json.gz"),
}
GRIDS = (("standard", .10, .05, .0, .0), ("shifted", .10, .05, .05, .025),
         ("coarse", .15, .10, .0, .0))


def calibration():
    # Use the center of the incoming ball at a face-center contact in both sources.
    rows = []
    for route in _read(ROUTES)["rows"]:
        for w in route["attained"]:
            if w["ingress_vectors"] and w["clearance_lower_bound_m"] >= .008 and w["normal"][1] >= .55:
                rows.append((("route", route["program"]["id"]), w["ball_center"]))
    poses = _read(POSES)
    pad = poses["ball_radius_m"] + poses["blade_half_thickness_m"]
    for w in poses["witnesses"]:
        if w["kind"] == "clock_pose" and w["normal"][1] >= .55 and w["cad_clearance_m"] >= .008:
            point = np.asarray(w["blade"]) + pad*np.asarray(w["normal"])
            rows.append((("game", w["release"]), point.tolist()))
    return rows


def offers(path):
    items = []
    for row in _read(path)["rows"]:
        delivered = {d["leg"]: d for d in row["placements"]["delivered"]}
        for q in row["replies"]:
            if q["legal_delivery"]:
                d = delivered[q["leg"]]
                support = q["actual_physical_support"]
                if support:
                    point = support["state"][1:4]
                elif d["near_contact"]:
                    point = d["near_contact"]["ball"]
                else:
                    point = None
                items.append((row["card"]["id"], point, bool(d["near_landed"])))
        if len(delivered) != row["score"]["opponent"]:
            raise ValueError("Lost a legal delivery")
    return items


def analyze(poses, exposures, grid):
    _, dx, dz, ox, oz = grid
    def cell(p):
        return (int(np.floor((p[0]-ox)/dx)), int(np.floor((p[2]-oz)/dz)))
    distinct = defaultdict(set)
    for source, p in poses:
        distinct[cell(p)].add(source)
    cells = {c for c, sources in distinct.items() if len(sources) >= 2}
    observed = defaultdict(list)
    for game, p, paid in exposures:
        if p is not None:
            observed[cell(p)].append((game, paid))
    rows = []
    for c in sorted(cells | observed.keys()):
        landed = sum(x[1] for x in observed[c])
        ids = {x[0] for x in observed[c]}
        rows.append(dict(ix=c[0], iz=c[1], support_sources=len(distinct[c]), offers=len(observed[c]),
                         paid=landed, starts=len(ids), supported=c in cells))
    return dict(support=len(cells), all_offers=len(exposures), unknown=sum(p is None for _,p,_ in exposures),
                offered=sum(r["supported"] and r["offers"]>0 for r in rows),
                at_least_one_return=sum(r["supported"] and r["paid"]>0 for r in rows),
                at_least_five_starts=sum(r["supported"] and r["starts"]>=5 for r in rows),
                qualified=sum(r["supported"] and r["starts"]>=5 and r["paid"]>=.9*r["offers"] for r in rows),
                cells=rows)


def plot(groups, data):
    fig, axes = plt.subplots(1, 2, figsize=(10.5,4.7), sharex=True, sharey=True, layout="constrained")
    for (role, cohort), ax in zip(data.items(), axes, strict=True):
        result = groups["standard"][role]
        for r in result["cells"]:
            if r["supported"]:
                ax.add_patch(Rectangle((.10*r["ix"], .05*r["iz"]), .10, .05,
                                       facecolor="#e4e9eb", edgecolor="white", lw=.9, zorder=0))
        for paid, color, label in ((True, "#147d70", "Legal return"), (False, "#b73a33", "Missed return")):
            xyz = np.asarray([p for _,p,won in cohort if p is not None and won==paid]).reshape(-1,3)
            ax.scatter(xyz[:,0],xyz[:,2],c=color,label=label,s=27 if paid else 47,marker="o" if paid else "x",alpha=.82)
        ax.set_title("Before inner practice" if role=="entry" else "After 12 inner practice games")
        ax.set(xlabel="Lateral position (m)", aspect="equal", xlim=(-.58,.58),ylim=(.70,1.47))
    axes[0].set_ylabel("Height (m)")
    axes[0].legend(loc="upper left",fontsize=8)
    fig.suptitle("Incoming balls across the sampled fixed-arm workspace",fontweight="bold")
    fig.supxlabel("Gray cells contain attainable paddle poses from at least two separate calibration sources.",fontsize=10)
    fig.savefig(ROOT/"coverage.png",dpi=170)
    plt.close(fig)


def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    poses=calibration()
    samples={k:offers(p) for k,p in COHORTS.items()}
    groups={g[0]:{k:analyze(poses,v,g) for k,v in samples.items()} for g in GRIDS}
    _write(ROOT/"results.json",dict(grids=GRIDS, sources={str(f):_hash(f) for f in (POSES, ROUTES, *COHORTS.values())},
                                    evidence=len(poses),groups=groups))
    plot(groups, samples)
    for grid,scores in groups.items():
        print(grid,{k:{name:v for name,v in row.items() if name!="cells"} for k,row in scores.items()})


if __name__=="__main__":
    run()
