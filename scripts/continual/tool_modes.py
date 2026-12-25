"""CL1038. Identify a damped motion relative to the hand from one observation."""
import json
from pathlib import Path
from statistics import mean
from time import process_time

import numpy as np
from . import flex_effect as parent,play_clock as camera
from .camera_carry_score import load,score,sim

ROOT = Path('artifacts/cl1038_tool_modes')
GRID = [(w,w*r) for w in (5,7.5,10,15,20,30,45,60) for r in (.1,.25,.5,1.)]
METHODS = ('mode','short','table','rigid')


def signal(ticks,z,times,w,d,speed=False):
    # The measured height is interpolated linearly. A change in its
    # velocity excites an equal and opposite relative motion.
    v = np.diff(z)/np.diff(ticks)
    delta = np.diff(v,prepend=0.)
    age = np.asarray(times)[:,None]-ticks[None,:-1]
    t = np.maximum(age,0)
    s = np.sin(w*t)/w
    kernel = np.exp(-d*t)*(np.cos(w*t)-d*s if speed else s)
    return -np.where(age>=0,kernel,0.)@delta


def identify(obs,anchor):
    ticks,z,frames = obs
    if len(frames)<12 or np.ptp(z)<5:
        return dict(w=0.,d=0.,gain=0.)
    stamp,y,_ = camera.signals(*obs)
    t = stamp-.001*anchor
    base = camera.centered(np.interp(t,ticks,z))
    candidates = []
    for w,d in GRID:
        bend = camera.centered(signal(ticks,z,t,w,d))
        a = np.column_stack([base,bend])
        reg = np.diag([100.,9.])
        u = np.linalg.solve(a.T@a+reg,a.T@(y-base))
        scale = np.clip(1+u[0],.75,1.25)
        gain = np.clip(u[1]/scale,0.,1.)
        error = y-scale*(base+gain*bend)
        loss = error@error+100*(scale-1)**2+9*(scale*gain)**2
        candidates.append((loss,w,d,gain))
    _,w,d,gain = min(candidates)
    return dict(w=w,d=d,gain=float(gain))


def reconstruct(ticks,z,time,params,taps,table):
    n = np.searchsorted(ticks,time,side='left')+1
    ticks,z = ticks[:n],z[:n]
    assert ticks[-1]>=time
    dz = np.diff(z,prepend=z[0])
    def fir(v):
        return float(np.diff(np.convolve(dz,v)[:n])[-1]*30)
    w,d,gain = (params[k] for k in ('w','d','gain'))
    v = gain*signal(ticks,z,[time],w,d,True)[0] if gain else 0.
    return dict(mode=float(v),short=fir(taps),table=fir(table),rigid=0.)


def session(m,k,g,truth,table):
    rows = [r for r in sim.play.read(m.path(g)) if r['role']==k]
    ref = rows[0]
    obs = camera.observe(ref['trace'],0,2.,0.)
    age = ref.get('delay_ms',50.)
    fit = identify(obs,age)
    taps = camera.learn(obs,age)
    data = []
    for r in rows[1:-1]:
        t,z,_ = camera.observe(r['trace'],0,2.,0.)
        actual = truth[r['seed']]
        entries = []
        for j,h in enumerate(r['contacts'][:3]):
            if not j or h['time']>t[-1]:
                continue
            pred = reconstruct(t,z,h['time'],fit,taps,table)
            direct = actual['direct'][j] if actual['original'] else 0.
            entries.append(dict(order=j+1,value=direct,**pred))
        data.append(dict(seed=r['seed'],g=g,flex=r['flex'],level=r['level'],started=actual['started'],entries=entries))
    return dict(g=g,seed=ref['seed'],age=age,taps=taps.tolist(),fit=fit,data=data)


def summary(rows):
    rows = [r for r in rows if r['entries']]
    def loss(k):
        return mean(mean(abs(x[k]-x['value']) for x in r['entries']) for r in rows) if rows else None
    return dict(n=len(rows),contacts=sum(len(r['entries']) for r in rows),**{k:loss(k) for k in METHODS})


def grade(panel):
    rows = sum([r['data'] for r in panel],[])
    parts = {name:summary([r for r in rows if pick(r)]) for name,pick in (
        ('all',lambda r:True),('flex',lambda r:r['flex']),('rigid',lambda r:not r['flex']),
        ('low',lambda r:r['level']==.74),('high',lambda r:r['level']==.83),
        ('quiet',lambda r:not r['started']),('active',lambda r:r['started']))}
    a = parts['all']
    checks = dict(others=all(a['mode']<a[k] for k in METHODS[1:]),rigid=parts['rigid']['mode']<=20,
                  flex=parts['flex']['mode']<55)
    return dict(parts=parts,checks=checks,groups=[summary(r['data']) for r in panel])


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',camera.lever.PRIOR,Path(parent.__file__),Path(camera.__file__)}
    old = load(parent.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    table = np.mean(json.loads(camera.lever.PRIOR.read_text()),axis=0)
    panels = {}
    for m,k in ((parent.run.source,'nearest'),(parent.run,'adapt')):
        truth = {v['seed']:v for v in old['data'][m.ROOT.name]}
        panel = [session(m,k,g,truth,table) for g in range(4)]
        panels[m.ROOT.name] = dict(data=panel,**grade(panel))
        print(k,[r['fit'] for r in panel],grade(panel)['parts'],grade(panel)['checks'])
    result = dict(panels=panels,cpu=process_time()-start,pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
