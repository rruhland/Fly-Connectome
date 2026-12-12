"""Matched physical distribution and repeat counts for the TT1016 partner."""
from collections import Counter
from math import comb
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial import cKDTree

from . import tt988_public_support as familiar
from . import tt1015_incoming_coverage as reach
from . import tt1016_second_option as trial
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt1017_supply_report")
ROLES = {"original": trial.stock, "second": trial}
DEPTH = -1.40


def occupancy(keys, n):
    """Count equal-sized samples without replacement, treating unknowns as losses."""
    if not 0 <= n <= len(keys):
        raise ValueError("Sample larger than the assigned supply")
    counts = Counter(k for k in keys if k is not None)
    present = sum(counts.values())
    pairs = sum(m*(m-1) for m in counts.values())
    return dict(measured=present, unique=len(counts), repeats=present-len(counts),
                pairs_same_fraction=pairs/(present*(present-1)) if present >= 2 else None,
                expected_unique=sum(1.-comb(len(keys)-m, n)/comb(len(keys), n) for m in counts.values()),
                sample_size=n, counts=[dict(cell=list(k), n=m) for k, m in sorted(counts.items())])


def extreme(p):
    return bool(p and (abs(p[0]) > .30 or p[2] < 1. or p[2] >= 1.25))


def crossing(path):
    k = np.flatnonzero((path[:-1, 2] >= DEPTH) & (path[1:, 2] < DEPTH))
    if len(k):
        a = path[k[0]]
        b = path[k[0]+1]
        return (a + (DEPTH-a[2])/(b[2]-a[2])*(b-a)).tolist()


def gather(module, tree, cutoff):
    files = [module.ROOT / f"early-{i:02}.json.gz" for i in trial.INDICES]
    results = _read(module.ROOT / "early.json")
    if results["files"] != [_hash(f) for f in files] or results["protocol"] != _hash(module.PLAN):
        raise ValueError("Game or enrollment changed")
    rows = list(reach.audit(files))
    games = [_read(f) for f in files]
    state = _read(module.PLAN)["start"]
    offset = 0
    for i, game in enumerate(games):
        if module is trial:
            trial.validate(game)
        if game["start"] != state or game["protocol"] != results["protocol"]:
            raise ValueError("Incomplete carried memory")
        state = game["end"]
        for j, pt in enumerate(game["points"]):
            arrivals = list(reach.incoming(pt))
            for a, (path, _, _), w in zip(arrivals, reach.paths(arrivals), pt["windows"], strict=True):
                row = rows[offset]
                offset += 1
                if (row["game"], row["point"], row["leg"]) != (i, j, a["leg"]):
                    raise ValueError("Mismatched exposure")
                req = pt["placements"]["requested"][a["leg"]]
                d = pt["placements"]["delivered"][a["leg"]]
                extra = module is trial and "portfolio" in req and req["selected_index"] == len(req["portfolio"])-2
                view = familiar.U.H.view(w["ticks"][6]["x"]) if len(w["ticks"]) > 6 else None
                distance = tree.query(view/familiar.U.R.SCALE[:6], k=5)[0][-1] if view is not None else None
                row.update(second=extra, depth=crossing(path), bounce=d["near_bounce"]["location"],
                           distance=distance, novel=bool(distance > cutoff) if distance is not None else None)
    if offset != len(rows) or sum(r["paid"] for r in rows) != results["stats"]["total"]:
        raise ValueError("Lost a delivery or a score")
    return rows, games, results


def footprint(rows, poses, sample):
    support = {(r["ix"], r["iz"]) for r in reach.touches(rows, poses)["cells"] if r["supported"]}
    touch = [reach.patches.cell(r["touch"])[:2] if r["touch"] else None for r in rows]
    mid = [reach.patches.cell(r["depth"][1:4])[:2] if r["depth"] else None for r in rows]
    bounce = [tuple(np.floor(np.array(r["bounce"][:2])/.10).astype(int).tolist()) for r in rows]
    expanded = [r for r in rows if r["requested"] != "ordinary"]
    return dict(deliveries=len(rows), attempted_expansions=len(expanded),
                fallback=sum(r["selected"] == "core" for r in expanded),
                extreme=sum(extreme(r["touch"]) for r in rows),
                extreme_paid=sum(extreme(r["touch"]) and r["paid"] for r in rows),
                at_depth_extreme=sum(extreme(r["depth"] and r["depth"][1:4]) for r in rows),
                optical_novel=sum(bool(r["novel"]) for r in rows),
                optical_missing=sum(r["novel"] is None for r in rows),
                bounce=occupancy(bounce, sample), at_depth=occupancy(mid, sample),
                supported_touches=occupancy([k if k in support else None for k in touch], sample),
                all_touches=occupancy(touch, sample))


def paired(games, ledger):
    """Count physical changes only while the feed and pre-draw histories match."""
    results = []
    indexed = {k: {(r["game"], r["point"], r["leg"]): r for r in rows} for k, rows in ledger.items()}
    for i, (ga, gb) in enumerate(zip(games["original"], games["second"], strict=True)):
        for j, (pa, pb) in enumerate(zip(ga["points"], gb["points"])):
            if pa["card"] != pb["card"]:
                break
            ra, rb = [p["placements"]["requested"] for p in (pa, pb)]
            for k, (a, b) in enumerate(zip(ra, rb)):
                if "portfolio" not in a or a["selected_sector"] != "core":
                    continue
                stamp = a["time_s"]
                prefix = [[e for e in p["events"] if e["time"] <= stamp] for p in (pa, pb)]
                if (prefix[0] != prefix[1] or any(a[field] != b[field] for field in
                    ("target", "time_s", "observed_ball", "observed_incoming", "observed_spin", "carriage"))):
                    continue
                key = i, j, k
                old, new = (indexed[role].get(key) for role in ROLES)
                if old is None:
                    continue
                if new is not None and not new["second"] and new["bounce"] != old["bounce"]:
                    raise ValueError("Unchanged reply moved the matched bounce")
                results.append(dict(game=i, point=j, leg=k, launch=old["launch"],
                                    switched=bool(new and new["second"]), delivered=new is not None,
                                    bounce_m=float(np.linalg.norm(np.subtract(old["bounce"], new["bounce"]))) if new else None,
                                    extreme=[extreme(r and r["touch"]) for r in (old, new)],
                                    novel=[r and r["novel"] for r in (old, new)]))
    return results


def run():
    t0 = process_time()
    ROOT.mkdir(exist_ok=True)
    data = _read(familiar.ROOT / "observations.json.gz")
    stats = _read(familiar.ROOT / "summary.json")
    cutoff = stats["report"]["6-6"]["standard"]["cutoff"]
    tree = cKDTree([r["6"][:6] for r in data["base"]])
    ledger, games, scores = {}, {}, {}
    for role, module in ROLES.items():
        ledger[role], games[role], scores[role] = gather(module, tree, cutoff)
    matched = paired(games, ledger)
    poses = reach.grid.calibration()
    earned = {k: [r for r in v if r["leg"]] for k, v in ledger.items()}
    sample = min(len(v) for v in earned.values())
    roles = {}
    for role, rows in ledger.items():
        supply = footprint(earned[role], poses, sample)
        switched = [r for r in rows if r["second"]]
        roles[role] = dict(scores=[g["returns"] for g in games[role]], stats=scores[role]["stats"],
                           total=reach.describe(rows, poses), sectors=reach.sectors(rows), earned=supply,
                           extra=dict(n=len(switched), extreme=sum(extreme(r["touch"]) for r in switched),
                                      missed=sum(not r["touch"] for r in switched), paid=sum(r["paid"] for r in switched),
                                      novel=sum(bool(r["novel"]) for r in switched)))
        print(role, roles[role]["scores"], roles[role]["extra"], flush=True)
        print({k: ({a: b for a, b in v.items() if a != "counts"} if isinstance(v, dict) else v)
               for k, v in supply.items()}, flush=True)

    a, b = (roles[k]["earned"] for k in ROLES)
    total = roles["second"]["total"]
    gate = dict(reliability=total["answered"] >= .99 * total["paid"],
                less_fallback=b["fallback"]/b["attempted_expansions"] < a["fallback"]/a["attempted_expansions"],
                more_extreme=b["extreme"]/b["deliveries"] > a["extreme"]/a["deliveries"],
                preserves_diversity=b["supported_touches"]["expected_unique"] >= a["supported_touches"]["expected_unique"])
    print(gate, "matched", len(matched), "changed", sum(r["switched"] for r in matched))
    files = [Path(m.__file__) for m in (reach, trial, familiar, trial.stock)]
    files += [Path(__file__), familiar.ROOT / "summary.json", familiar.ROOT / "observations.json.gz",
              reach.ROOT / "summary.json", *(m.PLAN for m in ROLES.values()),
              *(m.ROOT / "early.json" for m in ROLES.values())]
    receipts = ROOT / "deliveries.json.gz"
    _write(receipts, ledger)
    _write(ROOT / "summary.json", dict(roles=roles, matched=matched, gates=gate, passes=all(gate.values()),
            depth_m=DEPTH, cutoff=cutoff, ledger=_hash(receipts), cpu_s=process_time()-t0,
            pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files}))


if __name__ == "__main__":
    run()
