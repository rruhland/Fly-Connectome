"""CL1877. Cross-check public command arithmetic and measure delayed pitch response."""
from pathlib import Path
import json

import numpy as np

from . import pitch_harmonic_score as base, pitch_harmonic_damping as late, pitch_harmonic_decay as fade
from . import motion_quality as quality
from .pitch_harmonic_score import ROOT, STEP, pair, setup, films


ROLES = ("join", "harmonic", "overdue", "decay")
LOCK = "6c25e079a1d83582016ab21b2ab177bffdd16ec701406e9e76639137e9b590d0"


def measured(p, tape):
    """Diagnostic arm only. Independent numerical form of drive_loop.cpp Arm.advance."""
    origin = p[111:114]
    response = p[31:58].reshape(3,9)
    kernel = np.diff(response, axis=1, prepend=0)
    idle = origin*response[:,8]
    steps = np.pad(tape-origin, ((9,0),(0,0)))
    windows = np.lib.stride_tricks.sliding_window_view(steps,9,axis=0)[1:,:,::-1]
    current = np.sum(windows*kernel[None],axis=2)
    q = np.vstack([idle, idle+.04*current+.96*np.vstack([np.zeros(3),current[:-1]])])*STEP
    direction, start, sign = 0., -100., 0.
    phase = p[58:106].reshape(-1,4)
    for i,d in enumerate(np.diff(steps[8:,0])):
        if d*direction <= 0:
            if abs(direction)>=4 and (i+.21-start)*1000/30 >= p[102]:
                start = i+.21
                sign = np.sign(direction)*p[106]
            direction = 0.
        direction += d
        elapsed = (i+1-start)*1000/30
        if sign and 0 < elapsed < p[102]:
            q[i+1] += sign*np.array([np.interp(elapsed,phase[:,0],z) for z in phase[:,1:].T])
    return q[:-1]


def check_readout(e, slot, role, setting):
    """Independently reissue post-switch rates. Checks every pre-switch write against joined."""
    start = e["r"]["start"]
    x = e["x"]
    state = e["state"]
    coef, cov = state[:24].copy(), state[24:].reshape(24,24).copy()
    history = np.zeros((3,8))
    origin = e["origin"]
    enc = np.floor(np.asarray(slot["measured"])/STEP+.5)
    issued = np.asarray(slot["issued"])
    np.testing.assert_array_equal(issued[:start+e["switch"]],e["tape"][:start+e["switch"],1:4])
    last_up = -3
    for i,f in enumerate(e["frames"]):
        t = start+i
        delta = enc[t]-enc[t-1]
        if i:
            for a in range(3):
                input_row = np.zeros(24)
                input_row[8*a:8*a+8] = history[a]
                v = cov@input_row
                gain = v/(1+input_row@v)
                coef += gain*(delta[a]*STEP-input_row@coef)
                cov -= np.outer(gain,v)
        if any(m and m["vz"]>.25 for m in f["obs"]["samples"]):
            last_up = i
        if i >= e["switch"]:
            phase,period,_ = e["cycle"][i-e["switch"]]
            u = issued[t-1]-origin
            v = issued[t-1]-issued[t-2]
            previous = issued[t-2]-issued[t-3]
            body = coef.reshape(3,8)[:,:3].sum(axis=1)
            features = np.stack([np.ones(3), np.clip((body-.45)/.32,-1.5,1.5), u/24, v/8,
                                 (u-u.mean())/8, np.clip((issued[t-1]-enc[t])/16,-2,2),delta/8],axis=1)
            weights = x[i,2:].reshape(3,11)
            assert not np.any(weights[:,7:])
            target = (features*weights[:,:7]).sum(axis=1)+.32*v-.10*u
            if role=="harmonic":
                target = base.motor.correct(target,v,previous,phase,period,setting)
            elif role in ("overdue","decay") and phase >= base.motor.PHASE:
                kind,threshold,peak = setting
                age = 30*(f["obs"]["now"]+.5-f["effect"]["request"]["time"])
                gain = fade.weight if role=="decay" else late.motor.weight
                target = late.motor.control(target,v,gain(kind,threshold,peak,age,i-last_up<3))
            cap = 4. if x[i,1]>.120-1/30 else 8.
            def room(margin):
                return np.minimum(margin,np.floor((margin+4)/2))
            lo = np.maximum(np.maximum(v-x[i,0],-cap), -room(34+u+np.minimum(0,origin)))
            hi = np.minimum(np.minimum(v+x[i,0],cap), room(34-u-np.maximum(0,origin)))
            expected = issued[t-1]+np.clip(np.floor(target+.5),lo,hi)
            if not np.array_equal(expected, issued[t]):
                raise AssertionError((role,e["r"]["seed"],t,expected,issued[t]))
        history[:,1:] = history[:,:-1].copy()
        history[:,0] = (issued[t]-issued[t-1])*STEP
    return len(e["frames"])-e["switch"]


def stats(y):
    z = quality.score(np.arange(len(y))/30,y,quality.AXES if y.shape[1]==5 else quality.AXES[1:4])["arm"]
    return dict(z, all_turns=sum(fade.count_all(y)), rapid=pair.fit.turns(y[None])[0])


def verify(d,e,film,slots,settings):
    out = dict(seed=d["seed"], issued_checks=0, slots={})
    start, stop, n = e["r"]["start"], e["stop"], len(e["tape"])
    joined = np.asarray(slots[0]["issued"])
    valid = [a for a in slots[0]["contacts"][1:1+slots[0]["n"]]]
    for role, slot, setting in zip(ROLES,slots,settings,strict=True):
        out["issued_checks"] += check_readout(e,slot,role,setting)
        u = np.asarray(slot["issued"])
        continued = np.pad(u,((0,max(0,stop+16-n) if stop<n else 0),(0,0)),mode="edge")
        q = measured(e["p"][0],continued)
        np.testing.assert_allclose(q[:n],slot["measured"],atol=1e-8,rtol=0.)
        delta = np.flatnonzero(np.any(joined[:stop]!=u[:stop],axis=1))
        z = dict(changed_writes=len(delta), first=slot["first"], last_only=bool(len(delta) and delta[0]==stop-1),
                 before_last=bool(len(delta) and valid and delta[0]+1<valid[-1][3]*30))
        if stop<n:
            tail = q[stop:stop+16]
            travel = np.linalg.norm(np.diff(tail,axis=0),axis=1).sum()
            np.testing.assert_allclose(travel,slot["pitch_tail"],atol=1.e-8,rtol=0.)
            t = slice(start-1,stop+16)
            z.update(travel=travel, excess=travel-np.linalg.norm(tail[-1]-tail[0]),
                     extension=max(0,stop+16-n), tail=tail,
                     pitch=dict(issued=stats(continued[t]*STEP),measured=stats(q[t])))
            if stop+16<=n:
                z["arm"] = {}
                for channel, pitch in (("issued",u*STEP),("measured",q)):
                    full = np.asarray([v[channel] for v in film["trace"][16:]])
                    full[:,1:4] = pitch
                    z["arm"][channel] = stats(full[t])
        out["slots"][role] = z
    return out


def average(items,key):
    out = {}
    for arm in ("issued", "measured"):
        v = [x[key][arm] for x in items if key in x]
        out[arm] = dict(n=len(v), **{k:sum(z[k] for z in v) for k in ("all_turns","rapid","reversals")},
                        **{k:np.average([z[k] for z in v],weights=[z["seconds"] for z in v])
                           for k in ("speed","jerk","jerk_per_speed")})
    return out


def summarize(rows):
    table = {}
    for role in ROLES:
        chosen = [r["slots"][role] for r in rows]
        complete = [z for z in chosen if "travel" in z]
        diff = np.array([r["slots"][role]["travel"]-r["slots"]["join"]["travel"]
                         for r in rows if "travel" in r["slots"][role]])
        table[role] = dict(issued=sum(z["changed_writes"] for z in chosen),
                           changed=sum(z["first"] is not None for z in chosen),
                           last_only=sum(z["last_only"] for z in chosen),
                           before_last=sum(z["before_last"] for z in chosen),
                           lower=sum(diff < -1.e-8), higher=sum(diff > 1.e-8),
                           omitted=(diff.sum()-diff.min())/(len(diff)-1),
                           excess=np.mean([z["excess"] for z in complete]),
                           mean=np.mean([z["travel"] for z in complete]),
                           pitch=average(complete,"pitch"), arm=average(complete,"arm"))
    return table


def main():
    assert base.digest(ROOT/"HORIZON.md")==LOCK
    files = [Path(__file__), ROOT/"HORIZON.md", Path(quality.__file__), Path(setup.__file__), setup.BANK]
    source = iter(setup.batch())
    results = {}
    for name, paths in (("development",(base.DEV, late.DEV,fade.DEV)),
                        ("replication",(base.TEST,late.TEST,fade.TEST))):
        data = [pair.read(path) for path in paths]
        for saved in data:
            assert films.src.pins(list(map(Path,saved["pins"]))) == saved["pins"]
        files.extend(paths)
        index = [z["match"][k] for k,z in zip(("selected","observed","observed"),data,strict=True)]
        settings = [None]+[v["grid"][k] for v,k in zip(data,index,strict=True)]
        rows = []
        for records in zip(*(v["rows"] for v in data),strict=True):
            d,e,film = next(source)
            assert all(z["seed"]==d["seed"] for z in records)
            if e["switch"] is None:
                continue
            slots = [records[0]["slots"][0]]+[z["slots"][k] for z,k in zip(records,index,strict=True)]
            rows.append(verify(d,e,film,slots,settings))
        results[name] = dict(rows=rows, stats=summarize(rows))
        print(name, len(rows), sum(r["issued_checks"] for r in rows), pair.cpu(),flush=True)
    assert next(source,None) is None
    base.save(ROOT/"horizon.json.gz",dict(**results,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
