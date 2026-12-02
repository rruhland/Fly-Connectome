"""Learn an observed table rebound and carry a still-current camera packet across it."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import tt302_original_stereo_replay as stereo
from .tt29_vision import Flight, VERTICAL, flight_terms
from .tt37_rebound import fit
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path("artifacts/tt342_between_frames")
SPLIT = Path("artifacts/tt339_achieved_inverse/protocol.json")
MODEL = ROOT / "optical-rebounds.json"
DT = 1 / 60


def source(case):
    return stereo.ROOT / (stereo.key(case) + ".json.gz")


def samples(record):
    """Two independent three-photo arcs around a measured height minimum."""
    seen = record["stereo_exposures"]
    for i in range(3, len(seen)-3):
        part = seen[i-3:i+4]
        if any(p["point"] is None or p["reprojection_px"] > 1 for p in part):
            continue
        t = np.asarray([p["tick"] - part[3]["tick"] for p in part]) * DT
        p = np.asarray([p["point"] for p in part])
        if (not np.allclose(np.diff(t), 2*DT) or p[3,2] >= min(p[2,2], p[4,2])
                or p[3,1] >= 0):
            continue
        a, v, acc = fit(t[:3], p[:3])
        b, w, off = fit(t[-3:], p[-3:])
        if v[2] > -.9 or w[2] < .9 or max(v[1],w[1]) > -.9:
            continue
        instant = (b[2] - a[2]) / (v[2] - w[2])
        if abs(instant) > 2*DT:
            continue
        point = a + v*instant + .5*acc*instant**2
        later = b + w*instant + .5*off*instant**2
        if np.linalg.norm(point-later) > .025:
            continue
        incoming = v + acc*instant
        outgoing = w + off*instant
        yield point, incoming, outgoing


def train():
    p = _read(SPLIT)
    by_game = {c["id"]: list(samples(_read(source(c)))) for c in p["train"]}
    values = [q for group in by_game.values() for q in group]
    common_height = np.median([q[0][2] for q in values])
    groups = {i: [q for q in rows if abs(q[0][2]-common_height)<.012] for i,rows in by_game.items()}
    z, r, horizontal, positions = [], [], [], []
    for group in groups.values():
        if not group:
            continue
        positions.extend(q[0][:2] for q in group)
        z.append(np.median([q[0][2] for q in group]))
        r.append(np.median([-q[2][2]/q[1][2] for q in group]))
        horizontal.append(np.median([q[2][1]/q[1][1] for q in group]))
    if len(z) < 4 or not set(groups).isdisjoint(c["id"] for c in p["held"]):
        raise ValueError("Insufficient independent visible rebounds")
    model = dict(height=float(np.median(z)), restitution=float(np.median(r)),
                 lateral_scale=float(np.median(horizontal)), low=np.min(positions, axis=0).tolist(),
                 high=np.max(positions, axis=0).tolist(), rebounds=len(positions),
                 per_release={k:len(v) for k,v in groups.items()}, split=_hash(SPLIT),
                 source_hashes={str(source(c)):_hash(source(c)) for c in p["train"]})
    ROOT.mkdir(exist_ok=True, parents=True)
    _write(MODEL, model)
    return model


def reflected(f, now, m):
    age = now-f.time
    if (not 0 < age <= .105 or f.velocity[1] >= -.9 or f.velocity[2] >= -.9
            or f.position[2] < m["height"]):
        return None
    p, _ = Flight.advance(f, now)
    if p[2] >= m["height"]:
        return None
    # The last unclipped optical fit and the original free-flight law locate the impact clock.
    left, right = f.time, now
    for _ in range(12):
        mid = .5*(left+right)
        if Flight.advance(f,mid)[0][2] >= m["height"]:
            left = mid
        else:
            right = mid
    pos, vel = Flight.advance(f,right)
    if any(x<lo or x>hi for x,lo,hi in zip(pos[:2],m["low"],m["high"])):
        return None
    vel = vel * [m["lateral_scale"],m["lateral_scale"],-m["restitution"]]
    tr, fall = flight_terms(now-right,f.damping)
    return pos+tr*vel+fall*VERTICAL, vel*np.exp(-f.damping*(now-right))+tr*VERTICAL


def synchronize(packet, time, material):
    """Return the current optical state only on a supported, elapsed rebound."""
    fix = reflected(packet, time, material)
    if fix is None:
        return packet
    return replace(packet, time=time, position=fix[0], velocity=fix[1], bounced=True)


def assess():
    m=train()
    p=_read(SPLIT)
    rows=[]
    eligible_measurements=defaultdict(int)
    for c in p["held"]:
        rec=_read(source(c))
        state=rec["public_estimate"]
        pics={v["tick"]:v for v in rec["stereo_exposures"]}
        raw=_read(stereo.SOURCES[c["source"]])["rows"][c["i"]]
        searches={r["tick"] for r in raw["searches"]}
        for t in range(0,len(state)-1,2):
            _,x,flag,stamp=state[t]
            _,odd,_,next_stamp=state[t+1]
            if (x is None or odd is None or stamp is None or abs(stamp-t*DT)>1e-6
                    or next_stamp!=stamp or x[4]>=-.9 or odd[4]/x[4]<=0):
                continue
            damping=max(0.,-np.log(odd[4]/x[4])/DT)
            f=Flight(np.array(x[:3]),np.array(x[3:]),stamp,damping,0,0,0,flag)
            for steps in (1,2,3,4):
                k=t+steps
                if k>=len(state):
                    continue
                current=(state[k][3]==stamp and state[k][1] is not None)
                obs=pics.get(k)
                actual=obs["point"] if obs and obs["reprojection_px"] is not None and obs["reprojection_px"]<=1 else None
                if actual is not None:
                    eligible_measurements[steps]+=1
                fix=reflected(f,k*DT,m)
                if fix is None:
                    continue
                old=Flight.advance(f,k*DT)[0]
                row=dict(id=c["id"],source_tick=t,tick=k,age=steps,in_use=current,
                         stock_search=k in searches and current, xyz_old=old.tolist(),xyz_new=fix[0].tolist())
                if actual is not None:
                    row.update(observed=actual, old_error=float(np.linalg.norm(old-actual)),
                               new_error=float(np.linalg.norm(fix[0]-actual)))
                rows.append(row)
    stats={}
    for age in (2,4):
        group=[r for r in rows if r["age"]==age and "observed" in r]
        games=defaultdict(list)
        for r in group:
            games[r["id"]].append(r)
        stats[age]=dict(measured=len(group),games=len(games),
            improved_games=sum(bool(np.mean([r["new_error"]-r["old_error"] for r in vs]) < 0) for vs in games.values()),
            release_mean_m={key:float(np.mean([np.mean([r[key] for r in vs]) for vs in games.values()]))
                            for key in ("old_error","new_error")} if games else {})
    _write(ROOT/"forecast-denominators.json",dict(stereo_measurements=dict(eligible_measurements)))
    _write(ROOT/"results.json",dict(held=[c["id"] for c in p["held"]],model=_hash(MODEL),stats=stats,
           stale_searches=sum(r["stock_search"] for r in rows),stale_clocks=sum(r["in_use"] for r in rows),
           rows=rows))
    print(m["height"],m["restitution"],m["rebounds"],stats,"searches",sum(r["stock_search"] for r in rows))


if __name__ == "__main__":
    assess()
