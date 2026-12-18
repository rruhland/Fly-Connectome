"""CL514. Isolate the flight before the arm can act on it."""
from pathlib import Path
import sys
import os
from time import process_time
import numpy as np
from . import shift_support as previous
from .shift_support import engine,worker,cuts,digest

ROOT = Path('artifacts/cl514_phase_cost')


def group(won,status):
    if won:
        return 'won'
    if status['common']:
        return 'common'
    return 'uncovered' if status['uncovered'] else 'separate'


def score(z):
    # Each row holds one arrival for both rates and all three starting heights.
    good = z[np.isfinite(z).all(axis=(1,2))]
    if not len(good):
        return dict(n=len(z),missing=len(z))
    change = 1000*np.max(abs(good[:,:,1:]-good[:,:,:1]),axis=2)
    return dict(n=len(z),missing=len(z)-len(good),median=np.median(change,axis=0).tolist(),
        over10=(change>10).sum(0).tolist(),maximum=change.max(0).tolist(),
        different_nominal_mm=float(1000*np.median(abs(good[:,0,0]-good[:,1,0]))))


def run():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2217_bounce_precision as ball
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    start = process_time()
    f = previous.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',f,Path(ball.H.native.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (previous,engine.access,engine.access.stand,t,long,ball,ball.H,ball.H.native))
    data = worker._read(f)
    assert all(digest(k)==v for k,v in data['pins'].items())
    status = {r['id']:r for r in data['rows']}
    a,hand,sim,stock,_ = engine.access.setup(t,core,np.zeros(3))
    rows = []
    heights = []
    try:
        flight = ball.H.native.NativeBallFlight(a)
        dt = flight.dt
        assert abs(480*dt-1)<1.e-10
        for slot in range(4):
            for s,p,tick,j,_,_ in cuts.cases(slot,files):
                assert not s['received'] and not s['latch']
                engine.access.relocate(a,s,hand,long,np.zeros(3))
                state = np.r_[a.ball,a.velocity,a.spin]
                uid = p['card']['id']
                kind = group(j<p['offers']-1,status[uid])
                z = []
                for mult in (1,8):
                    flight.model.opt.timestep = flight.dt = dt/mult
                    if mult==1:
                        target = ball.H.target(flight,dict(leg=j),p,dict(t=tick))[1]
                    z.append([ball.predict(flight,state+x*np.eye(9)[2])[1] for x in previous.OFFSETS])
                heights.append(z)
                rows.append(dict(id=uid,leg=j,group=kind,target=target))
    finally:
        a.close()
        stock.close()
    z = np.array(heights)
    assert z.shape==(93,2,3)
    error = abs(z[:,0,0]-[r['target'] for r in rows])*1000
    summary = {k:score(z[[r['group']==k for r in rows]]) for k in ('won','common','uncovered','separate')}
    print(summary,np.nanmax(error),np.isnan(error).sum(),flush=True)
    for r,item in zip(rows,z):
        r['z'] = [[float(v) if np.isfinite(v) else None for v in row] for row in item]
    x,y = summary['uncovered']['median']
    out = dict(rows=rows,summary=summary,max_error_mm=float(np.nanmax(error)),
        missing=int(np.isnan(error).sum()),sensitive=bool(x>10 and y<=x*.25),cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    worker._write(ROOT/'results.json',out)
    print(out['cpu'])


if __name__=='__main__':
    run()
