"""Find which real changes between consecutive physical incoming shots correlate with arm faults."""
from collections import defaultdict

import numpy as np

from . import tt530_followup_ledger as ledger
from .tt4_transfer_trial import _read, _write
from .tt_rally_credit import rally_outcomes


def extract():
    result = []
    for group,(pattern,_) in (ledger.original.SOURCES | ledger.FILES).items():
        for f in sorted(ledger.A.glob(pattern)):
            a = _read(f)
            for game in a.get("rows",[a]):
                opening = game["points"][0]["card"]["id"]
                for point in game["points"]:
                    prev = None
                    outcomes = rally_outcomes(point["events"])
                    for obs, grade in zip(point["placements"]["delivered"],outcomes,strict=True):
                        bounce = obs["near_bounce"]
                        if not bounce:
                            prev = None
                            continue
                        pos = np.asarray(bounce["ball"][:2])
                        if prev is not None:
                            change = pos-prev
                            contact = obs["near_contact"]
                            window = None if contact is None else float(contact["time"] - bounce["time"])
                            result.append(dict(bounce_to_contact_s=window,release=opening,group=group,cohort="original" if group in ledger.original.SOURCES else "additional",
                                width=point["card"]["exposure"],x=float(pos[0]),y=float(pos[1]),dx=float(change[0]),dy=float(change[1]),
                                switch=bool(pos[0]*prev[0]<0),legal=bool(grade["legal"])))
                        prev=pos
    return result


def cells(data):
    # Fixed physical thresholds in metres for both disjoint groups.
    groups = dict(all=lambda r:True, lateral_shift_below_20cm=lambda r:abs(r["dx"])<.20,
        lateral_shift_at_least_20cm=lambda r:abs(r["dx"])>=.20,
        depth_shift_below_20cm=lambda r:abs(r["dy"])<.20,depth_shift_at_least_20cm=lambda r:abs(r["dy"])>=.20,
        deep_destination=lambda r:r["y"] < -.685,
        short_destination=lambda r:r["y"] >= -.685,
        central_destination=lambda r:abs(r["x"])<.20,outer_destination=lambda r:abs(r["x"])>=.20,
        same_side=lambda r:not r["switch"],crosses_midline=lambda r:r["switch"])
    out={}
    for name, cond in groups.items():
        rows=[r for r in data if cond(r)]
        ok=sum(r["legal"] for r in rows)
        timing = [r["bounce_to_contact_s"] for r in rows if r["bounce_to_contact_s"] is not None]
        out[name]=dict(n=len(rows),legal=ok,rate=ok/len(rows),releases=len({r["release"] for r in rows}),
                       touched=len(timing),median_bounce_to_contact_s=float(np.median(timing)))
    return out


def depth_interval(rows):
    counts = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))
    for r in rows:
        k = 0 if r["y"] < -.685 else 2
        group = counts[r["group"], r["width"]][r["release"]]
        group[k] += r["legal"]
        group[k+1] += 1
    rng = np.random.default_rng(530685)
    boot = np.zeros((10000,4))
    for group in counts.values():
        matrix = np.array(list(group.values()))
        idx = rng.integers(len(matrix),size=(len(boot),len(matrix)))
        boot += matrix[idx].sum(axis=1)
    difference = boot[:,0]/boot[:,1] - boot[:,2]/boot[:,3]
    return np.quantile(difference,[.025,.975]).tolist()


def main():
    rows=extract()
    stats={}
    for split in ("original","additional"):
        data=[r for r in rows if r["cohort"]==split]
        stats[split]={k:cells([r for r in data if r["width"]==k] if k!="both" else data) for k in ("compact","lateral","both")}
        stats[split]["depth_rate_difference_cluster95"] = depth_interval(data)
    print({k:{name:(v["legal"],v["n"]) for name,v in s["both"].items()} for k,s in stats.items()})
    _write(ledger.A/"tt530_role_crossover"/"consecutive-placement.json",
           dict(coverage="Consecutive real deliveries within the same physical point, including the terminal playable fault. Bounce displacements in metres from the native evaluation tape. These observations do not establish a causal movement target and are never passed to the near actor.",
                rows=rows,summary=stats))


if __name__=="__main__":
    main()
