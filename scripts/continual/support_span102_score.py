"""Score CL2102 from compact event rows. No simulator or controller imports."""
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path("artifacts/cl2102_support_span")
RUNS = (1,2,3,4,8)


def load(path):
    data = path.read_bytes()
    item = json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)
    for key,digest in item["pins"].items():
        assert sha256(Path(key).read_bytes()).hexdigest() == digest, key
    return item


def score(events, minimum):
    count = 0
    for event in events[1:]:
        if event[1] <= .05 or event[3] < minimum:
            break
        count += 1
    return count


def check(groups, roster, primary):
    for name, rows in groups.items():
        assert [(r["i"],r.get("speed",-1),r["j"]) for r in rows] == roster
        for index,(r,original) in enumerate(zip(rows,groups["original"],strict=True)):
            assert r["reads"] == 60
            events = r["events"]
            assert all(len(e)==8 and 0 < e[0] <= r["end"]/30.+1.e-9 for e in events)
            assert all(e[0] < f[0] for e,f in zip(events,events[1:]))
            assert r["score"] == score(events,.045)
            assert r["strict"] == score(events,.050)
            assert r["active"] or (r["end"]==0 and not events)
            if name == "original":
                assert r["score"] == r["fixed"]
            if r["j"] == 0 or name.endswith("frozen"):
                assert r["stance"] == [0]*3
            if name != "original" and r["j"]==0 and name.endswith("frozen"):
                assert r == groups[name.split("_")[0]][index]
            if r["j"]==0 and name==primary:
                assert r["start"] == original["start"]


def count(rows, key="score"):
    return [sum(r[key] >= n for r in rows) for n in RUNS]


def delta(rows, base, key="score", n=2):
    changes = Counter()
    gained = lost = 0
    for a,b in zip(rows,base,strict=True):
        assert (a["i"],a["j"],a.get("speed")) == (b["i"],b["j"],b.get("speed"))
        diff = (a[key]>=n)-(b[key]>=n)
        changes[a["i"]] += diff
        gained += diff>0
        lost += diff<0
    net = gained-lost
    return dict(gain=gained,lost=lost,net=net,omit_best=net-max(changes.values()))


def room_effect(rows,base):
    room = Counter()
    for x,y in zip(rows,base,strict=True):
        room[x["i"]] += (x["score"]>=2)-(y["score"]>=2)
    a = np.array(list(room.values()))
    # Cluster both contact laws and all releases within a given room.
    rng = np.random.default_rng(210211)
    changes = rng.choice(a,(20000,len(a))).sum(axis=1)/len(rows)
    return dict(net=list(room.values()),win=int((a>0).sum()),loss=int((a<0).sum()),
                descriptive_95=np.quantile(changes,[.025,.975]).tolist())


def contrast(rows,base):
    match,third = [],[]
    for a,b in zip(rows,base,strict=True):
        x,y = a["measured"][0], b["measured"][0]
        if y > .01 and .9*y<=x<=1.1*y:
            match.append([a["issued"],b["issued"],a["measured"],b["measured"]])
        if min(len(a["events"]),len(b["events"]))>=3:
            third.append([a["events"][2],b["events"][2]])
    common = {}
    if third:
        z = np.asarray(third)
        common = dict(n=len(z),medians=np.median(z,axis=0).tolist(),
                      median_difference=np.median(z[:,0]-z[:,1],axis=0).tolist(),
                      faster=int((z[:,0,1]>z[:,1,1]).sum()))
    return dict(runs=[delta(rows,base,n=n) for n in RUNS],strict=delta(rows,base,key="strict"),
                room=room_effect(rows,base),speed_match=len(match),
                third=common,
                matched_motion=np.mean(match,axis=0).tolist() if match else None,
                changed={k:sum(r[k]!=q[k] for r,q in zip(rows,base,strict=True))
                         for k in ("start","end","stance","action","trace","score")},
                changed_reference=sum((r["action"],r["stance"])!=(q["action"],q["stance"])
                                      for r,q in zip(rows,base,strict=True)))


def details(rows):
    totals = [r["score"] for r in rows]
    events = [r["events"][2] for r in rows if len(r["events"])>=3]
    openings = [r["events"] for r in rows if r["score"]>0]
    failures = dict(missing=sum(len(h)<3 for h in openings),
                    slow=sum(len(h)>2 and h[2][1]<=.05 for h in openings),
                    short=sum(len(h)>2 and h[2][1]>.05 and h[2][3]<.045 for h in openings))
    assert sum(failures.values())+count(rows)[1]==len(openings)
    return dict(n=len(rows),active=sum(r["active"] for r in rows),
                readings=sum(r["reading"] for r in rows),late=sum(r["late"] for r in rows),
                misses=dict(Counter(r["reason"] for r in rows if not r["active"])),
                runs=count(rows),strict=count(rows,"strict"),fixed=count(rows,"fixed"),
                total=sum(totals),median=float(np.median(totals)),best=max(totals),
                histogram=dict(Counter(totals)),
                by_drop=[count([r for r in rows if r["j"]==j])[:3]
                         for j in range(1+max(r["j"] for r in rows))],
                third=len(events),third_event_median=np.median(events,axis=0).tolist() if events else None,
                opening_losses=failures, motion={k:np.mean([r[k] for r in rows],axis=0).tolist()
                 for k in ("issued","measured","held_axes","coast","face_hold_mm","peak_flex_mm")})


def strata(groups, rooms):
    out = {}
    for key in ("speed","high","delayed","fast","spin","recoil","early"):
        for value in (0,1):
            def include(r):
                if key=="speed":
                    return r["speed"] == value
                if key=="recoil":
                    return r["i"]%2 == value
                if key=="early":
                    return int(r["j"]==0) == value
                return rooms[r["i"]][key] == value
            sub = {k:[r for r in rows if include(r)] for k,rows in groups.items()}
            if not sub["original"]:
                continue  # The rendered subset omits fast-lens and high-spin rooms.
            out[key+str(value)] = dict(n=len(sub["original"]),runs={k:count(rows)[:3]
                   for k,rows in sub.items()},wide=delta(sub["wide"],sub["original"]),
                   strict=delta(sub["wide"],sub["original"],"strict"))
    for speed in (0,1):
        for recoil in (0,1):
            sub = {k:[r for r in rows if r["speed"]==speed and r["i"]%2==recoil]
                   for k,rows in groups.items()}
            law = (("constant","disk"),("speed","both"))[speed][recoil]
            out[law] = dict(n=len(sub["original"]),runs={k:count(rows)[:3]
                   for k,rows in sub.items()},wide=delta(sub["wide"],sub["original"]),
                   strict=delta(sub["wide"],sub["original"],"strict"),
                   fixed={k:count(rows,"fixed")[:3] for k,rows in sub.items()})
    return out


def analyze(name,manifest):
    data = load(ROOT/(name+".json.gz"))
    groups = data["groups"]
    if name=="pilot":
        roster = [(i,-1,j) for i in range(8) for j in range(8)]
    else:
        size,n,roles = manifest["count"][name]
        assert list(groups)==roles
        roster = [(i,s,j) for i in range(size) for s in (0,1) for j in range(n)]
    check(groups,roster,"wide")
    comparisons = {k:contrast(rows,groups["original"]) for k,rows in groups.items() if k!="original"}
    if name=="proxy":
        for k in ("original","wide"):
            comparisons[k+"_learning"] = contrast(groups[k],groups[k+"_frozen"])
        comparisons["frozen_span"] = contrast(groups["wide_frozen"],groups["original_frozen"])
    report = dict(data={k:details(rows) for k,rows in groups.items()},comparisons=comparisons,
                strata=strata(groups,manifest["rooms"]) if name!="pilot" else {},
                reads=sum(r["reads"] for rows in groups.values() for r in rows),cpu=data["cpu"])
    if name=="mjpg":
        projected = load(ROOT/"proxy.json.gz")["groups"]
        report["same_projection"] = {k:details([r for r in projected[k] if r["i"]<size and r["j"]<n])
                                     for k in groups}
    return report


def overhang():
    design = load(ROOT/"overhang_manifest.json")
    data = load(ROOT/"overhang.json.gz")
    groups = data["groups"]
    assert list(groups)==design["roles"]
    roster = [(r["i"],s,j) for r in design["rooms"] for s in (0,1) for j in range(4)]
    # At a different physical location, even the initial camera cue can change.
    check(groups,roster,None)
    comparisons = {k:contrast(rows,groups["original"]) for k,rows in groups.items() if k!="original"}
    for k in ("original","short"):
        comparisons[k+"_learning"] = contrast(groups[k],groups[k+"_frozen"])
    comparisons["frozen_shift"] = contrast(groups["short_frozen"],groups["original_frozen"])
    law = {str(speed):{k:count([r for r in rows if r["speed"]==speed]) for k,rows in groups.items()}
           for speed in (0,1)}
    one,two,three = comparisons["short"]["runs"][:3]
    gates = dict(pairs=two["net"]>=.05*len(roster),omitted=two["omit_best"]>0,
                 opening=one["net"]>=0,triple=three["net"]>=0,
                 laws=all(r["short"][1]>=r["original"][1] for r in law.values()),
                 unchanged=comparisons["unchanged"]["runs"][1]["net"]>0)
    return dict(data={k:details(rows) for k,rows in groups.items()},comparisons=comparisons,
                laws=law,checks=gates,passes=all(gates.values()),
                reads=sum(r["reads"] for rows in groups.values() for r in rows),cpu=data["cpu"])


def initial(rows):
    apparent = [r["events"][0][7] for r in rows if r["events"]]
    return dict(n=len(apparent),median=float(np.median(apparent)) if apparent else None)


def diagnostics(manifest):
    rooms = manifest["rooms"]
    source = load(ROOT/"proxy.json.gz")["groups"]
    data = load(ROOT/"angle.json.gz")
    groups = {"original":source["original"],"wide":source["wide"],
              "wide_minus":source["minus"],"wide_plus":source["plus"],**data["groups"]}
    roster = [(r["i"],s,j) for r in rooms for s in (0,1) for j in range(6)]
    check(groups,roster,"wide")
    for name in ("minus","plus"):
        for a,b in zip(groups[name],groups["wide_"+name],strict=True):
            if a["j"]==0:
                assert a["start"]==b["start"]
    comparisons = {"wide":"original","minus":"original","plus":"original",
                   "wide_minus":"minus","wide_plus":"plus"}

    def subset(indices, law):
        selected = {k:[r for r in rows if r["i"] in indices and (law is None or law==r["speed"])]
                    for k,rows in groups.items()}
        return dict(n=len(selected["original"]),runs={k:count(rows) for k,rows in selected.items()},
                    strict={k:count(rows,"strict")[1] for k,rows in selected.items()},
                    apparent={k:initial(selected[k]) for k in ("original","wide")},
                    pairs={k:delta(selected[k],selected[ref]) for k,ref in comparisons.items()})
    effects = {}
    for name,select in (("all",lambda x:True),("near",lambda x:.615<=x["e"]<=.645),
                        ("lower",lambda x:x["e"]<.615),("higher",lambda x:x["e"]>.645)):
        indices = [r["i"] for r in rooms if select(r)]
        gains = [{(r["i"],r["j"]) for r,q in zip(groups["wide"],groups["original"],strict=True)
                  if r["speed"]==law and r["i"] in indices and r["score"]>=2>q["score"]}
                 for law in (0,1)]
        effects[name] = dict(rooms=indices,all=subset(indices,None),constant=subset(indices,0),
                             speed=subset(indices,1),gained_both=len(gains[0]&gains[1]))
    per_room = []
    for r in rooms:
        i = r["i"]
        item = dict(i=i,center=r["e"],disk=bool(i%2))
        for tag,law in (("constant",0),("speed",1)):
            z = subset([i],law)
            item[tag] = dict(apparent=z["apparent"],pairs={k:v[1] for k,v in z["runs"].items()})
        per_room.append(item)
    return dict(per_room=per_room,effects=effects,
                reads=sum(r["reads"] for rows in data["groups"].values() for r in rows),
                cpu=data["cpu"])


def checks(proxy,mjpg):
    wide = proxy["comparisons"]["wide"]
    opening,pair,triple = wide["runs"][:3]
    projected = dict(primary=pair["net"]>=.05*proxy["data"]["original"]["n"],
                     omit_best=pair["omit_best"]>0,opening=opening["net"]>=0,
                     triple=triple["net"]>=0,strict=wide["strict"]["net"]>0)
    robust = {key:proxy["strata"][key]["wide"]["net"]>0 for key in ("speed0","speed1")}
    for k in ("minus","plus"):
        robust[k] = proxy["comparisons"][k]["runs"][1]["net"]>0
    robust["mjpg"] = mjpg["comparisons"]["wide"]["runs"][1]["net"]>0
    return dict(projected=projected,robust=robust,promising=all(projected.values()),
                passes=all(projected.values()) and all(robust.values()))


def table(per_room):
    with (ROOT/"restitution.csv").open("x",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["room","law","disk_recoil","e_center_2_mps","near_063","offers",
                         "original_contacts","original_first_e_median","wide_contacts","wide_first_e_median",
                         "pairs_original","pairs_wide","pairs_original_minus","pairs_original_plus",
                         "pairs_wide_minus","pairs_wide_plus"])
        for item in per_room:
            for tag in ("constant","speed"):
                law = item[tag]
                a,b = (law["apparent"][k] for k in ("original","wide"))
                writer.writerow([item["i"],tag,int(item["disk"]),item["center"],
                                 int(.615<=item["center"]<=.645),6,a["n"],a["median"],b["n"],b["median"],
                                 *(law["pairs"][k] for k in
                                   ("original","wide","minus","plus","wide_minus","wide_plus"))])


def run():
    t = process_time()
    lock = ROOT/"manifest.json"
    manifest = load(lock)
    reports = {k:analyze(k,manifest) for k in ("pilot","proxy","mjpg")}
    reports["overhang"] = overhang()
    reports["angle"] = diagnostics(manifest)
    gates = checks(reports["proxy"],reports["mjpg"])
    table(reports["angle"]["per_room"])
    source = [Path(__file__),lock,ROOT/"restitution.csv",*(ROOT/(k+".json.gz") for k in reports)]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in source}
    data = dict(**reports,checks=gates,reads=sum(r["reads"] for r in reports.values()),
                cpu=sum(r["cpu"] for r in reports.values())+process_time()-t,pins=pins)
    with (ROOT/"summary.json").open("x") as f:
        json.dump(data,f,indent=1,allow_nan=False)
        f.write("\n")
    print(data["reads"],data["cpu"],gates)


if __name__=="__main__":
    run()
