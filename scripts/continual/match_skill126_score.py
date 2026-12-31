"""Matched local effects, early opportunities, prior wins and movement quality."""
from collections import Counter
from pathlib import Path
from time import process_time
import numpy as np

from .match_skill126_cases import ROOT,read,write

OUT = ROOT/"summary.json"


def role(row, name):
    if name in ("rear","timed"):
        name = "new" if row["mode"]==name else "old"
    return row["options"].get(name,row["options"]["old"])


def paired(rows, name):
    chosen = [role(r,name) for r in rows]
    def comparison(n):
        events,grouped = [],Counter()
        for row,result in zip(rows,chosen,strict=True):
            def credit(r):
                return int(all(g["win"] for g in r["grades"][:n]))
            delta = credit(result)-credit(role(row,"old"))
            if delta:
                index = row["index"]
                grouped[index[0],index[2]] += delta
                events.append([index,delta,row["mode"]])
        won = sum(all(g["win"] for g in r["grades"][:n]) for r in chosen)
        return dict(won=won,gained=sum(d>0 for _,d,_ in events),lost=sum(d<0 for _,d,_ in events),
                    events=events,trimmed=sum(grouped.values())-max([0,*grouped.values()]))
    return dict(hits=sum(r["grades"][0]["hit"] for r in chosen),
                legal=comparison(1),stable=comparison(3))


def motion(rows, name):
    # Include identical earlier preparation up to altered onset only as a one-read
    # boundary condition. Count through the earlier impact/termination.
    motion = [[],[]]
    clearance, exits = [],[]
    quiet = quiet_total = 0
    for row in rows:
        result = role(row,name)
        old,new = (role(row,k) for k in ("old","new"))
        n = min(row["n"],len(old["q"]),len(new["q"]),46)
        if new["grades"][0]["hit"]:
            n = min(n,(round(new["grades"][0]["approach"][0]*480)+7)//8)
        q = np.array(result["q"][:n])
        u = np.array(result["tape"][:n-1])
        if row["mode"]=="rear":
            p = row["prefix"][name]
            k = row["lead"] + 1
            q = np.vstack([p["q"][-k:],q])
            u = np.vstack([p["u"][-k:],u])
            clearance.append(p["clear"])
        clearance.append(result["clearance"])
        changed = np.diff(q,axis=0)
        assert changed.shape==u.shape and len(u)>3
        mask = abs(u)<.001
        quiet += np.sum(abs(changed[mask]))
        quiet_total += int(mask.sum())
        for bucket,v in zip(motion,(u,changed*60.),strict=True):
            bucket.append(v)
        g = result["grades"][0]
        if g["win"]:
            x,y,z = g["exit"][2:5]
            exits.append([x,y,z,np.degrees(np.arctan2(x,y)),g["exit"][8]*1000,*g["landing"][:2]])
    def statistics(seq):
        speed = np.vstack(seq)
        jerk = 3600.*np.vstack([np.diff(v,n=2,axis=0) for v in seq])
        events = [(x[1:]*x[:-1]<0.) & (np.minimum(abs(x[1:]),abs(x[:-1]))>.001) for x in seq]
        rapid = np.sum([[sum(np.diff(np.flatnonzero(a))<=3) for a in r.T] for r in events],axis=0)
        total = np.sum([e.sum(0) for e in events],axis=0)
        def rms(x):
            return np.sqrt(np.mean(x*x))
        return dict(steps=len(speed),rms=rms(speed),jerk=rms(jerk)/rms(speed),
                    turns=total,rapid=rapid,rapid_rate=rapid.sum()*60/len(speed),
                    axis_speed=np.sqrt(np.mean(speed**2,0)),axis_jerk=np.sqrt(np.mean(jerk**2,0)/
                    np.maximum(1.e-15,np.mean(speed**2,0))))
    return dict(issued=statistics(motion[0]),measured=statistics(motion[1]),
                quiet_steps=quiet_total,quiet_mrad=1000.*quiet/max(quiet_total,1),
                exits=np.quantile(exits,[.1,.5,.9],axis=0) if exits else None,
                clearance=dict(samples=sum(c["samples"] for c in clearance),
                    negative=sum(c["negative"] for c in clearance),
                    minimum=min(c["minimum"] for c in clearance),truncated=sum(c.get("truncated",False)
                                                                                 for c in clearance)))


def panel(rows):
    uses = [r for r in rows if r["mode"]!="old"]
    out = dict(n=len(rows),active=len(uses),writes=sum(r.get("writes",0) for r in rows),
               applications=Counter(r["mode"] for r in rows))
    for k in ("old","new","control","rear","timed"):
        out[k] = paired(rows,k)
    if uses:
        for k in ("old","new"):
            out[k]["motion"] = motion(uses,k)
    return out


def compatible(rows, audit):
    expected = {tuple(r["index"]):r for r in rows if r["index"][0]=="2100" and r["mode"]!="old"}
    total = len(expected)
    events = 0
    for game in audit["games"]:
        for e in game["events"]:
            events += 1
            key = ("2100",game["role"],game["i"],*e["index"])
            if key not in expected:
                continue
            row = expected.pop(key)
            assert row["mode"]==e["mode"]
            u = row["prefix"]["new"]["u"][-row["lead"]] if e["mode"]=="rear" else row["options"]["new"]["tape"][4]
            np.testing.assert_allclose(e["command"],u,atol=1.e-8,rtol=0.)
    assert not expected,expected.keys()
    return dict(matched=total,events=events,writes=sum(g["writes"] for g in audit["games"]))


def score():
    files = {Path(__file__)}
    data = read(ROOT/"verified.json.gz",files)
    audit = read(ROOT/"adapter.json",files)
    rows = data["rows"]
    assert len({s["key"] for s in rows})==len(rows)
    review = compatible(rows,audit)
    print("wrapper",review)
    panels = {}
    for group in ("development","later"):
        full = [r for r in rows if r["group"]==group]
        samples = {"all":full,"early":[r for r in full if not r["index"][3] and r["index"][4]<=2]}
        for field in ("mode","branch"):
            for key in sorted({r[field] for r in full}):
                samples[key] = [r for r in full if r[field]==key]
        for name in sorted({r["index"][0] for r in full}):
            samples[name] = [r for r in full if r["index"][0]==name]
        for name in ("carry","frozen"):
            samples[name] = [r for r in full if r["index"][1]==name]
        for name,subset in samples.items():
            p = panels[group+"-"+name] = panel(subset)
            print(group,name,p["n"],p["active"],[(p[k]["legal"]["won"],p[k]["stable"]["won"])
                  for k in ("old","new","control")],p["new"]["legal"]["lost"],flush=True)
    sources = {path:read(ROOT/path,files)["cpu"] for path in ("acquisition.json.gz","timed.json",
        "pilot.json.gz","development.json.gz","reach.json","reach-development.json.gz",
        "advance.json.gz","lock.json","verified.json.gz","adapter.json")}
    sources["score"] = process_time()
    write(OUT,files,panels=panels,review=review,runtime=sources,cpu=sum(sources.values()))


if __name__=="__main__":
    score()
