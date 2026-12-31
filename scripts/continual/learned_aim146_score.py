"""Compare attempted lifts, expiry, under-reached pitch and early changes offline."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path("artifacts/cl2146_learned_aim")
OUT = ROOT/"summary.json"
LEVELS = (1,2,3,4,8)


def evidence(path,pins):
    raw = path.read_bytes()
    pins[str(path)] = sha256(raw).hexdigest()
    doc = json.loads(gzip.decompress(raw) if path.suffix==".gz" else raw)
    for k,v in doc["pins"].items():
        if k in pins:
            assert pins[k] == v
        else:
            assert sha256(Path(k).read_bytes()).hexdigest() == v
            pins[k] = v
    return doc


def results(a):
    x = np.asarray(a)
    return dict(count=[int(np.sum(x>=k)) for k in LEVELS],n=int(x.size),
                lifts=int(x.sum()),median=float(np.median(x)) if x.size else None,
                best=int(x.max(initial=0)))


def quant(x):
    return np.percentile(x,[50,90,100],axis=0).tolist() if len(x) else []


def contrast(left,right):
    x,y = map(np.asarray,(left,right))
    if x.shape!=y.shape or x.ndim!=2:
        raise ValueError("expected paired histories")
    def delta(a,b):
        win,loss = a & ~b,b & ~a
        by_room = win.sum(axis=1)-loss.sum(axis=1)
        by_drop = win.sum(axis=0)-loss.sum(axis=0)
        return dict(gained=int(win.sum()),lost=int(loss.sum()),net=int(by_room.sum()),
                    omit=int(by_room.sum()-by_room.max(initial=0)),rooms=by_room.tolist(),
                    omit_drop=int(by_drop.sum()-by_drop.max(initial=0)),drops=by_drop.tolist())
    return {str(k):delta(x>=k,y>=k) for k in LEVELS}


def opportunities(rows):
    """First shortfall at each contact among still-continuing offers."""
    v = rows[...,1]
    return [dict(eligible=int(np.sum(v>=k)),
                 missing=int(np.sum((v>=k)&(rows[...,6]<k+2))),
                 slow=int(np.sum((v>=k)&(rows[...,6]>=k+2)&(rows[...,7+2*k]<=.05))),
                 short=int(np.sum((v>=k)&(rows[...,7+2*k]>.05)&(rows[...,8+2*k]<.045))),
                 powered=int(np.sum(v>=k+1))) for k in range(3)]


def pilot(rows,aim):
    data = {}
    observed = rows[0,:,:,31].astype(bool)&rows[1,:,:,31].astype(bool)
    observed[:,0] = False
    scores = rows[:2,:,:,1]
    for key,x in zip(("carry","neutral"),rows[:2],strict=True):
        opportunities_now = opportunities(x)
        assert all(z["eligible"]==z["missing"]+z["slow"]+z["short"]+z["powered"]
                   for z in opportunities_now)
        data[key] = dict(opportunity=opportunities_now,matched_later=int(observed.sum()),
                         optical_mae=float(abs(x[...,30][observed]-aim).mean()),
                         target_count=int(np.sum((abs(x[...,24:27])>0).any(axis=2))))
    for k in (2,3):
        field = 7+2*(k-2)
        both = np.all(rows[:2,:,:,6]>=k,axis=0)
        data[f"contact{k}"] = dict(n=int(both.sum()),speed=rows[:2,:,:,field][:,both].mean(1).tolist(),
                                 clearance=rows[:2,:,:,field+1][:,both].mean(1).tolist())
    paired = np.stack([(scores>=k).astype(int) for k in (2,3)]).sum(axis=0)
    difference = (paired[0]-paired[1]).sum(axis=1)
    rng = np.random.default_rng(214646)
    samples = rng.choice(difference,size=(4000,len(difference))).sum(axis=1)
    data["bootstrap"] = np.percentile(samples,[2.5,50,97.5]).tolist()
    return data


def stats(rows,aim):
    shots = np.asarray([r["power"] for r in rows]).reshape(-1,8)
    active = [r for r in rows if r["active"]]
    poses = [r["preparation"] for r in rows]
    settings = [p for p in poses if any(p["target"])]
    flows = [r["optical"]["after"] for r in rows if r["optical"] and r["j"]]
    error = [abs(np.array(p["target"])-np.rint(p["settled"])) for p in settings]
    return dict(total=results(shots),first=results(shots[:,0]),second=results(shots[:,1]),
                later=results(shots[:,1:]),series=shots.tolist(),active=len(active),
                eligible=sum(r["eligible"] for r in rows),lessons=sum(r["lesson"] for r in rows),
                optical=len(flows),later_mae=float(abs(np.array(flows)-aim).mean()) if flows else None,
                issued_measured=np.mean([r["motion"] for r in active],axis=0).tolist() if active else [],
                by_axis=np.mean([r["axes"] for r in active],axis=0).tolist() if active else [],
                turns={k:np.sum([r[k] for r in active],axis=0).tolist() for k in ("commanded","rapid")},
                hold_mm=quant([r["hold"]["face_mm"] for r in active]),
                after_mm=quant([r["later"]["face_mm"] for r in active]),
                peak_abs_counts=quant([p["peak"] for p in poses]),
                approaches=len(settings),target_error_counts=quant(error),
                approach_time=quant([p["reads"]/30. for p in settings]),
                prep_motion=quant([p["motion"] for p in settings]),
                prep_turns=np.sum([p["reversals"] for p in poses],axis=0).tolist(),
                prep_mm=quant([p["approach_mm"] for p in settings]),
                settle_mm=quant([p["settle_mm"] for p in settings]),
                late_mm=quant([p["late_mm"] for p in settings]),
                late_counts=quant([p["late_counts"] for p in settings]),
                reads=sum(r["reads"] for r in rows),ends=Counter(r["end"] for r in rows),
                activation_ms=quant([r["start"]*1000. for r in active]),
                lead_ms=quant([r["lead"] for r in active if r["lead"] is not None]),
                weak=results([r["scores"][0] for r in rows]),
                strong=results([r["scores"][2] for r in rows]),
                cut=results([r["cut"] for r in rows]))


def summarize(d,aim):
    groups = d["groups"]
    for key,rows in groups.items():
        state = [0.]*9+[0]
        for i,r in enumerate(rows):
            assert r["j"]==i%8
            if r["j"]==0:
                state = [0.]*9+[0]
                assert not any(r["preparation"]["target"])
                if key != "frozen":
                    assert r["receipt_hash"] == groups["carry"][i]["receipt_hash"]
            assert r["before"] == state
            if not r["eligible"]:
                assert not r["lesson"] and r["after"] == state
            state = r["after"]
    a = {k:stats(rows,aim) for k,rows in groups.items()}
    diffs = {k:contrast(a["carry"]["series"],v["series"]) for k,v in a.items() if k!="carry"}
    return dict(stats=a,changes=diffs,calls=d["calls"])


def rolling(name,key):
    path = ROOT/f"{name}-{key}.json.gz"
    with gzip.open(path) as f:
        d = json.load(f)
    # Reuse a complete result only when no eligible lesson was suppressed.
    if key=="ordinary" and all(not r["eligible"] or r["optical"] is not None
                               for rows in d["groups"].values() for r in rows):
        return path
    return ROOT/"exposure"/path.name


def main():
    t = process_time()
    pins = {str(Path(__file__).relative_to(Path.cwd())):sha256(Path(__file__).read_bytes()).hexdigest()}
    cpu = {}
    for key in ("check","fit","pilot","change","switch"):
        d = evidence(ROOT/f"{key}.json",pins)
        cpu[key] = d["cpu"]
        if key == "fit":
            fits = d["results"]
    study = {}
    for name in ("old","middle"):
        aim = fits[name]["aim"]
        with np.load(ROOT/"pilot.npz",allow_pickle=False) as f:
            study[name] = pilot(f[name],aim)
        for key in ("ordinary","higher","tilt"):
            first = ROOT/f"{name}-{key}.json.gz"
            correct = rolling(name,key)
            for path in [first] if first==correct else [first,correct]:
                d = evidence(path,pins)
                cpu[str(path)] = d["cpu"]
                suffix = "" if path==correct else "-restricted"
                study[name][key+suffix] = summarize(d,aim)
                print(name,key+suffix,[(r["total"]["count"],r["lessons"])
                                  for r in study[name][key+suffix]["stats"].values()],flush=True)
    for key in ("ordinary","higher"):
        path = ROOT/f"old-{key}-pixels.json.gz"
        d = evidence(path,pins)
        cpu[str(path)] = d["cpu"]
        item = summarize(d,fits["old"]["aim"])
        rooms = sorted({r["i"] for r in d["groups"]["carry"]})
        for role in ("carry","neutral"):
            projected = np.array(study["old"][key]["stats"][role]["series"])[rooms]
            actual = np.array(item["stats"][role]["series"])
            item[role+"_matched"] = dict(rooms=rooms,projected=results(projected),
                                      against_projected=contrast(actual,projected))
        study["old"][key+"-pixels"] = item
    cpu["scoring"] = process_time()-t
    print("total CPU",sum(cpu.values()),"paths",len(pins))
    with OUT.open("x") as f:
        json.dump(dict(results=study,cpu=cpu,total=sum(cpu.values()),pins=pins),
                  f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
