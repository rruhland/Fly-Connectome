"""CL1958. Responsive two-camera episodes, no hardware. Scoring only."""
from dataclasses import asdict, replace
import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time
import numpy as np

from . import field_cameras as cam, field_court as c, field_drops as d
from . import field_session as session, field_rates_score as audit
from . import field_receipts as stream, field_vision

ROOT = Path("artifacts/cl1958_field_session")
GROUPS = ("quick","desk","broad")
N = 48
SEED = 195810
STEPS = 60


def view(seed,changed,mode):
    rng = np.random.default_rng(seed)
    u = rng.uniform
    side = replace(cam.SIDE,closing=0.)
    wrist = cam.WRIST
    rig = cam.optics.Rig()
    if changed:
        bias = (u(.46,.54),u(-.085,.008),u(.14,.18))
        rig = replace(rig,table_at=bias,table_aim=(-1.,u(-.05,.05),u(-.12,-.04)),
                      table_f=u(535.,585.),wrist_aim=(u(-.05,.05),1.,u(.39,.57)),
                      wrist_f=u(225.,265.))
        side = replace(side,age_s=u(.040,.062),period_s=u(.034,.042),drop_probability=.025)
        wrist = replace(wrist,age_s=u(.035,.054),period_s=u(.033,.040),drop_probability=.04)
    return cam.Cameras(seed,side=side,wrist=wrist,rig=rig,mode=mode)


def issue(player,obs):
    # Simulation exchange only. A real owner's decision can differ.
    request = player.predict(obs)
    step = np.rint(np.array(request.change)/session.TICK)
    ref = np.asarray(obs.ref)+step*session.TICK
    writes = bool(step.any())
    receipt = stream.Receipt(tuple(ref),obs.time+.015,writes,not writes,False,False,True)
    player.accept(receipt)
    return request,receipt


def run(p,player,cameras,steps=STEPS,*,details=False):
    world = c.Court(p)
    start = world.start[0]
    data = start[None]
    home = p[:5].copy()
    u = np.zeros((1,steps,5))
    active = np.zeros((1,steps),dtype=bool)
    ref = home.copy()
    rows,blocks,compute = [],[],[]
    confirmed,rebounds = [],[]
    nframe = nball = nwrist = 0
    for k in range(steps):
        frames = cameras.step(data)
        nframe += len(frames)
        nball += sum(f.ball is not None for f in frames)
        nwrist += sum(f.wrist is not None for f in frames)
        q = home+np.rint(data[-1,c.Q])*session.TICK
        obs = stream.Observation(float(data[-1,c.TIME]),None,tuple(q),tuple(ref),
                                 tuple(home),None,cameras.blade,frames,False,False,True)
        t0 = perf_counter()
        req,receipt = issue(player,obs)
        compute.append(perf_counter()-t0)
        if details:
            rows.append((obs,req,receipt))
        if req.confirm:
            confirmed.append(k)
        if req.rebound:
            rebounds.append(k)
        ref = np.asarray(receipt.issued)
        u[0,k] = np.rint((ref-home)/session.TICK)
        active[0,k] = req.enabled
        data = world.step(u[:,k],dense=True)[0]
        blocks.append(data)
    extra = world.advance(np.repeat(u[:,-1:],15,axis=1))
    dense = np.array(blocks)[None]
    row, = audit.measured(dense,u,active,extra)
    row.update(registered=cameras.blade is not None,frames=nframe,side=nball,wrist=nwrist,
               confirm=confirmed,rebounds=rebounds,decision_ms=(np.quantile(compute,[.5,.95,1.])*1e3).tolist(),
               command=u[0].astype(int).tolist())
    return (row,rows,dense) if details else row


def protocol(group,gate,changed,mode,n=None):
    if mode=="mjpg":
        import cv2
        cv2.setNumThreads(1)
    seed = SEED+GROUPS.index(group)
    p = d.draw(np.random.default_rng(seed),N,STEPS,group).params
    weights = np.load(audit.MOTORS[group])["weights"]
    out = []
    for i,params in enumerate(p[:n]):
        camera = view(100*seed+i,changed,mode)
        player = session.Session(weights,gate)
        out.append(run(params,player,camera))
    return out


def score(rows):
    onset = [r["hits"][0][3]-r["start"]/30 for r in rows if r["active"] and r["hits"]]
    return dict(audit.summary(rows),registered=sum(r["registered"] for r in rows),
                confirmed=sum(bool(r["confirm"]) for r in rows),
                lead_ms=None if not onset else (1.e3*np.asarray(np.median(onset))).item())


def evaluate(mode):
    t0 = process_time()
    results,summary = {},{}
    for changed in ([False,True] if mode=="proxy" else [False]):
        for g in GROUPS:
            for gate in ("strict","side"):
                name = f"{'shift' if changed else 'base'}_{g}_{gate}"
                rows = protocol(g,gate,changed,mode,12 if mode=="mjpg" else N)
                results[name] = rows
                summary[name] = a = score(rows)
                print(name,a["registered"],a["armed"],a["powers"],a["runs"],a["lead_ms"],flush=True)
    inputs = [*audit.MOTORS.values(),d.OLD,d.CURVES,c.CPP,ROOT/"PROTOCOL.md",Path(__file__),
              *[Path(m.__file__) for m in (cam,c,d,session,audit,stream,field_vision,session.rates,cam.optics)]]
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in inputs}
    out = dict(summary=summary,rows=results,cpu=process_time()-t0,pins=pins)
    with (ROOT/f"{mode}.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("proxy","mjpg"))
    evaluate(parser.parse_args().mode)
