"""CL1956. Actual contacts, finite evidence and motion, separated from training."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import field_rates_train as train, field_rates as motor, field_drops as d, field_court as c
from .field_rates_train import ROOT

MOTORS = dict(quick=ROOT/"quick-195601.npz",desk=ROOT/"desk-195602.npz",broad=ROOT/"broad-195603.npz")
TYPES = ("quick","lively","soft","desk","broad")
MATCH = dict(quick="quick",lively="quick",soft="desk",desk="desk",broad="broad")


def motion(q):
    """Per attempt over the evaluation window, include idle and hold."""
    velocity = np.diff(q,axis=1)*c.STEP*30.
    jerk = np.diff(velocity,n=2,axis=1)*(30.**2)
    speed = np.sqrt(np.mean(np.sum(velocity**2,axis=2),axis=1))
    third = np.sqrt(np.mean(np.sum(jerk**2,axis=2),axis=1))
    prev = np.zeros_like(velocity[:,0])
    last = np.full_like(prev,-10)
    counts = np.zeros(len(q))
    for i,v in enumerate(velocity.transpose(1,0,2)):
        good = abs(v)>.03
        counts += np.sum(good & (prev*v<0) & (i-last<=3),axis=1)
        prev = np.where(good,v,prev)
        last = np.where(good,i,last)
    return np.column_stack((speed,third,third/np.maximum(speed,1e-12),counts*30/len(velocity[0])))


def sequence(hits, threshold=.045):
    return int(np.cumprod((hits[1:,0]>.05)&(hits[1:,1]>=threshold)).sum())


def measured(dense, commands, active, extra):
    """One record per offer including interrupted sessions. Append 15 held reads."""
    n,ticks = active.shape
    state = dense[:,:,-1,c.Q]
    q = np.concatenate((state,extra[:,:,c.Q]),axis=1)
    indices = np.arange(ticks)
    stop = np.max((indices+1)*active,axis=1)
    start = np.min(np.where(active,indices,ticks),axis=1)
    after = q[np.arange(n)[:,None],np.maximum(0,stop-1)[:,None]+np.arange(16)]
    path = np.linalg.norm(np.diff(after,axis=1),axis=2).sum(axis=1)
    x = motion(np.concatenate([np.zeros((n,1,5)),commands],axis=1))
    y = motion(np.concatenate([np.zeros((n,1,5)),state],axis=1))
    rows = []
    for i,lane in enumerate(dense):
        h = c.contacts(lane)
        valid = c.contacts(lane[:stop[i]])
        row = dict(start=int(start[i]),end=int(stop[i]),total=len(h),
                   active=bool(stop[i]),first=bool(len(valid) and valid[0,0]>.05 and valid[0,1]>=.045),
                   power=sequence(valid),strict=sequence(valid,.050),
                   all_power=sequence(h),coast=float(path[i]),issued=x[i].tolist(),measured=y[i].tolist(),
                   travel=float(np.max(abs(commands[i]))),hits=h.tolist())
        rows.append(row)
    return rows


def summary(rows):
    count = np.array([r["power"] for r in rows])
    counts = lambda key: [sum(int(r[key]>=i) for r in rows) for i in (1,2,3,4,8)]
    return dict(n=len(rows),armed=sum(r["active"] for r in rows),
                first=sum(r["first"] for r in rows),powers=int(count.sum()),
                median=float(np.median(count)),peak=int(count.max()),runs=counts("power"),
                strict=counts("strict"),through_end=counts("all_power"),
                **{k:np.mean([r[k] for r in rows],axis=0).tolist() for k in
                   ("issued","measured","coast","travel")})


def panel(drops,role,mode):
    w = np.load(MOTORS[role])["weights"]
    _,(dense,u,active,*_) = train.play(drops,w,mode=mode,trace=True)
    # One transparent held continuation from exactly the issued tape.
    world = c.Court(drops.params)
    nominal = world.advance(u)
    np.testing.assert_array_equal(dense[:,:,-1,c.Q],nominal[:,:,c.Q])
    after = world.advance(np.repeat(u[:,-1:],15,axis=1))
    return measured(dense,u,active,after)


def main():
    t = process_time()
    rows,stats = {},{}
    for i,group in enumerate(TYPES):
        rng = np.random.default_rng(195670+i)
        drops = d.draw(rng,192,60,group)
        rows[group],stats[group] = {},{}
        for name in (*MOTORS,"no_body","no_ball","stationary"):
            role = name if name in MOTORS else MATCH[group]
            mode = "normal" if name in MOTORS else name
            series = panel(drops,role,mode)
            rows[group][name] = series
            stats[group][name] = a = summary(series)
            print(group,name,a["armed"],a["first"],a["powers"],a["median"],a["peak"],a["runs"],flush=True)
    inputs = [*MOTORS.values(),ROOT/"PROTOCOL.md",ROOT/"COMPARE.md",d.OLD,d.CURVES,c.CPP,
              c.CPP.with_name("sliding_impact.inc"),c.CPP.with_name("fast_impact.cpp"),Path(__file__),
              *[Path(m.__file__) for m in (d,c,motor,train)]]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in inputs}
    out = dict(rows=rows,summary=stats,pins=pins,cpu=process_time()-t)
    with (ROOT/"results.json.gz").open("xb") as stream:
        stream.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    main()
