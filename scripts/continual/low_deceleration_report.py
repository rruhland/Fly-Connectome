"""CL1896. Keep the observation clock and physical contact clock separate."""
from pathlib import Path
import numpy as np

from . import low_deceleration_score as score
from .low_deceleration_score import pair, prior, actor

RESULT = score.ROOT/"summary.json.gz"
CUES = ("activation","low","slow","early","mixed","rise","stale","position")


def median(x):
    return np.median(x) if len(x) else None


def measurements(cases,key):
    seen = [(row["events"][key],item) for row,item in cases if key in row["events"]]
    complete = [(event,item) for event,item in seen if item["target"] is not None]
    usable = [(event,item) for event,item in complete if event["read"]<item["mid"]]
    predicted = np.array([event["speed"]*.22 for event,_ in usable])
    actual = np.array([item["target"]*(item["second"]-item["first"])/1000. for _,item in usable])
    signed = predicted-actual
    return dict(calls=len(seen), paired=len(complete), n=len(usable), positive=sum(actual>0),
                earlier=sum(e["read"]<d["confirmed"]-1.e-8 for e,d in usable),
                right=sum(predicted*actual>0), mae=np.mean(abs(signed)) if usable else None,
                bias=np.mean(signed) if usable else None,
                first=median([e["read"]-(d["exposure"][0]["mid"] if "exposure" in d else d["first"]-40) for e,d in usable]),
                lead=median([d["mid"]-e["read"] for e,d in usable]),
                gain=median([d["confirmed"]-e["read"] for e,d in usable]),
                physical=median([d["actual"][1]-e["read"] for e,d in usable if len(d.get("actual",[]))>=2]))


def arm(rows,k):
    summary = score.mechanical.stats(rows,k)
    moves = [r[k]["change"] for r in rows if r[k]["change"] is not None]
    calls = [v for v in moves if v["lead"] is not None]
    if not calls:
        return summary
    pairs = [m for m in calls if m["from_low"] is not None]
    dist = np.abs([m["delta"][0] for m in calls])
    radius = np.array([m["radius"] for m in calls])
    g = {}
    for row in rows:
        item = row[k]["change"]
        if item:
            group = row["name"]+str(row["i"]//(4 if row["name"]=="natural" else 6))
            g[group] = g.get(group,0.)+item["radius"]
    summary.update(paired=len(moves),calls=len(calls),issue=sum(v["issue"] for v in calls),
        moved=sum(v["moved"] for v in calls),lead=median([v["lead"] for v in calls]),
        low=[median([m["from_low"][i] for m in pairs if m["from_low"][i] is not None]) for i in range(3)],
        depth=[np.mean(dist),np.median(dist),np.max(dist)], mm=sum(dist>=1.),
        ever=sum(m["first_mm"] is not None for m in calls),
        height=np.mean([abs(m["delta"][1]) for m in calls]),
        speed=np.mean([m["speed"] for m in calls]),rise=np.mean([m["rise"] for m in calls]),
        radius=radius.mean(),closer=sum(radius < -1.e-6),farther=sum(radius>1.e-6),
        omit_radius=sum(g.values())-min(g.values()))
    return summary


def main():
    records = pair.read(score.RESULT)
    reference = pair.read(prior.RESULT)["groups"]
    rows = records["rows"]
    raw = {r["seed"]:r for g in ("natural","visible","hidden") for r in reference[g]}
    inputs = [(r,raw[r["seed"]]) for r in rows]
    panels = {k:[(r,d) for r,d in inputs if r["name"]==k] for k in ("natural","visible","hidden")}
    panels.update(all=inputs,desk=[(r,r) for r in records["desk"]],
                  slows=[(r,d) for r,d in inputs if "slow" in r["events"]])
    for n in ("visible","hidden"):
        for i in range(6):
            panels[n+str(i)] = [(r,d) for r,d in panels[n] if d["slot"]==i]
    optics = {name:{k:measurements(items,k) for k in CUES} for name,items in panels.items()}
    motion = {name:{k:arm([r for r,_ in items],k) for k in actor.ROLES}
              for name,items in panels.items() if name in ("natural","visible","hidden","all")}
    files = [score.RESULT,prior.RESULT,Path(__file__),Path(score.mechanical.__file__)]
    score.source.sessions.base.write(RESULT,dict(optics=optics,motion=motion,cpu=pair.cpu(),
                                                pins=score.source.films.src.pins(files)))


if __name__=="__main__":
    main()
