"""Account for every start, earlier memory update, opponent answer and public reward."""
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from . import tt613_online_forecast as T, tt462_streak_witness as W
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROLES = ("stock",*T.ROLES)


def study(role,p):
    bank = T.Memory(role)
    games = []
    locations = []
    lines = []
    offers = []
    events = Counter()
    updates = Counter()
    files = []
    for i in range(24):
        path = T.old.path("fresh",i,"stock") if role=="stock" else T.path(role,i)
        z = _read(path)
        files.append(_hash(path))
        assert z["complete"] and not z.get("censored")
        total = T.A.S.match.verify_stream(z,p["deck"],i)
        if role!="stock":
            if role=="reset":
                bank = T.Memory(role)
            assert z["protocol"]==_hash(T.PLAN) and z["start"]==bank.state()
            assert z["role"]==role and z["index"]==i
        count = 0
        incoming = None
        first = None
        for point in z["points"]:
            st = W.native_stats(point["events"])
            count = W.validate_record(dict(stats=st),point,count)["closing"]
            events[point["reason"]] += 1
            credit = rally_outcomes(point["events"])
            offers += credit
            if credit and incoming is None:
                incoming = T.A.receipts.pair_result(point,0)["incoming"]
                first = point["card"]["id"]
            if role!="stock":
                windows = {v["t"]:v for v in point["windows"]}
                assert [float(v["legal"]) for v in point["credit"]]==[v["reward"] for v in credit]
                for v in point["credit"]:
                    if v["onset"] is not None:
                        assert windows[v["onset"]]["memory"]==digest_json(bank.state())
                        assert v["onset"]<=v["t"]
                    if v["eligibility"] is not None:
                        updates["success" if v["legal"] else "fault"] += 1
                    else:
                        updates["unobserved"] += 1
                    bank.update(v["eligibility"],v["legal"])
            for d in point["placements"]["delivered"]:
                if d["near_bounce"]:
                    locations.append(d["near_bounce"]["location"][:2])
                if d["receive_line"]:
                    line = d["receive_line"]
                    lines.append([line["xyz"][0],line["xyz"][2],float(np.linalg.norm(line["velocity"]))])
        if role!="stock":
            assert bank.state()==z["end"]
        assert count==total and incoming is not None
        games.append(dict(index=i,assigned=p["deck"]["assessment"][i]["id"],first=first,incoming=incoming,
                          returns=total,points=len(z["points"]),cpu=sum(x["point_cpu_s"] for x in z["points"])))
    scores = [g["returns"] for g in games]
    assert sum(scores)==sum(v["legal"] for v in offers) and events["arm_fault"]==len(games)
    def span(values):
        a = np.array(values)
        return dict(n=len(values),low=a.min(0).tolist(),high=a.max(0).tolist())
    return dict(scores=scores,median=median(scores),zeros=scores.count(0),total=sum(scores),best=max(scores),
                ge5=sum(v>=5 for v in scores),ge30=sum(v>=30 for v in scores),
                answers=sum(v["powered"] for v in offers),offers=len(offers),events=events,
                cpu=sum(g["cpu"] for g in games),updates=updates,files=files,rows=games,
                bounce_xy=span(locations),receive_x_z_speed=span(lines))


def compare(a,b):
    x,y = np.array(a["scores"]),np.array(b["scores"])
    exact = [s["incoming"]==t["incoming"] for s,t in zip(a["rows"],b["rows"])]
    return dict(improved=int(sum(x>y)),shorter=int(sum(x<y)),tied=int(sum(x==y)),
                opening_saved=int(sum((x>0)&(y==0))),opening_lost=int(sum((x==0)&(y>0))),
                median_delta=float(median(x.tolist())-median(y.tolist())),
                total_delta=int(sum(x)-sum(y)),matched_first=sum(exact),
                mismatched_indices=[i for i,v in enumerate(exact) if not v])


def main():
    p = T.check()
    results = {role:study(role,p) for role in ROLES}
    for role,d in results.items():
        print(role,{k:d[k] for k in ("scores","median","zeros","total","best","answers","updates")})
    comparisons = {role:compare(results["carry"],results[role]) for role in ("stock","reset","frozen")}
    print(comparisons)
    a = results["carry"]
    gate = (a["median"]>results["stock"]["median"] and a["zeros"]<=results["stock"]["zeros"]
            and a["total"]>max(results[k]["total"] for k in ("reset","frozen")))
    out = dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),results=results,carry_vs=comparisons,advance=gate)
    _write(T.ROOT/"summary.json",out)


if __name__=="__main__":
    main()
