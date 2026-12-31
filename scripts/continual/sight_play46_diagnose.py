"""CL2046. Offline attribution of rise, moving clearance and second-contact timing."""
from collections import Counter
import json
from time import process_time
import numpy as np

from .sight_play46_report import ROOT,ROLES,N,archive,setup,base,threshold
from .sight_play46 import delivery

c = setup.c
FIELDS = ("time_ms","lift_mm_s","radius_mm","rise_mm","common_mm","face_rise_mm","peak_delay_ms")


def trace(p,law,row):
    trial = delivery.sim.Court(p,law)
    full = trial.advance(np.asarray(row["command"])[None],dense=True)[0]
    assert c.contacts(full).tolist()==row["hits"]
    series = full[:row["end"]].reshape(-1,26)
    ids = np.flatnonzero(series[:,c.CLOSING]>0.)
    assert len(ids)==len(row["clearance"])
    out = []
    for k,start in enumerate(ids[:3]):
        stop = ids[k+1] if k+1<len(ids) else len(series)
        arc = series[start:stop]
        lost = np.flatnonzero(arc[:,c.LIVE]<=0.)
        if len(lost):
            arc = arc[:lost[0]]
        hit = series[start]
        rise = arc[:,c.BALL][:,2]-hit[c.BALL][2]
        peak = arc[int(rise.argmax())] if len(rise) else hit
        lift = hit[c.LIFT]
        maximum = float(rise.max(initial=0.))
        common = row["clearance"][k][1]
        assert common<=maximum+1.e-10
        status = "pass"
        if lift<=.05:
            status = "speed"
        elif maximum<.045:
            status = "rise"
        elif common<.045:
            status = "clearance"
        values = [hit[c.TIME],lift,hit[c.RADIUS],maximum,common,
                  peak[c.FACE][2]-hit[c.FACE][2],peak[c.TIME]-hit[c.TIME]]
        out.append(dict(status=status,**{key:float(v*1000.) for key,v in zip(FIELDS,values,strict=True)}))
    if not row["active"]:
        label = "wait"
    elif len(out)<2:
        label = "missing_second"
    elif out[1]["status"]!="pass":
        label = "second_"+out[1]["status"]
    elif len(out)<3:
        label = "missing_third"
    elif out[2]["status"]!="pass":
        label = "third_"+out[2]["status"]
    else:
        label = "pair"
    assert (label=="pair")==bool(row["combined"]>=2)
    assert bool(len(out)>=2 and out[1]["status"]=="pass")==bool(row["combined"]>=1)
    first = threshold(row,"observed_pitch") if row["active"] else None
    return dict(label=label,contacts=out,start=row["start"],active=row["active"],
                first_change=first,relative_to_own=bool(first is not None and row["hits"]
                                                      and first/30.<row["hits"][0][3]))


def summarize(games,comparison):
    ans = {}
    for k in range(3):
        common = [game for game in games if all(len(game[v]["contacts"])>k for v in ("learned",comparison))]
        def group(rows,role):
            x = [a[role]["contacts"][k] for a in rows]
            return dict(n=len(x),status=Counter(b["status"] for b in x),
                        mean={f:base.average([b[f] for b in x]) for f in FIELDS})
        ans[str(k+1)] = {role:group(common,role) for role in ("learned",comparison)}
    return ans


def opportunity(games):
    def result(key):
        changes = [int(g["learned"][key])-int(g["paired"][key]) for g in games]
        rooms = [sum(x for x,g in zip(changes,games,strict=True) if g["i"]==i) for i in range(N)]
        return dict(counts={role:sum(g[role][key] for g in games) for role in ROLES},
                    gains=changes.count(1),losses=changes.count(-1),rooms=rooms,
                    omit_best=sum(rooms)-max(0,max(rooms)))
    return dict(n=len(games),observed=sum(g["still"] is not None for g in games),
                own=result("relative_to_own"),still=result("relative_to_still"))


def run():
    start = process_time()
    games = []
    for i in range(N):
        group = archive.load(ROOT/f"room-{i}.json.gz")
        _,_,params,law = setup.body(i)
        for j,p in enumerate(params):
            trial = delivery.sim.Court(p,law)
            stationary = trial.advance(np.zeros((1,12,5)),dense=True)[0]
            hits = c.contacts(stationary)
            still = float(hits[0,3]) if len(hits) else None
            game = dict(i=i,j=j,still=still)
            for role in ROLES:
                row = group["rows"][group["histories"][role][j]["row"]]
                game[role] = trace(p,law,row)
                first = game[role]["first_change"]
                game[role]["relative_to_still"] = first is not None and still is not None and first/30.<still
            games.append(game)
    earlier = [r for r in games if r["paired"]["active"] and r["learned"]["start"]<r["paired"]["start"]]
    def tally(cases):
        return {role:Counter(row[role]["label"] for row in cases) for role in ROLES}
    results = dict(study="CL2046",games=games,timing=opportunity(games),all=dict(tally=tally(games),paired=summarize(games,"paired"),
                   frozen=summarize(games,"frozen")),earlier=dict(tally=tally(earlier),paired=summarize(earlier,"paired")),
                   cpu=process_time()-start)
    with (ROOT/"mechanism.json").open("x") as stream:
        json.dump(results,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    run()
