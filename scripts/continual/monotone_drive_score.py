"""CL1600. Evaluate a locked actor in paired simulations with fixed observations."""
import json
import gzip
from pathlib import Path

import numpy as np

from . import monotone_drive as fit, position_motor_score as old, matched_opening as height
from .monotone_drive import law, fork, ROOT, MODES, SIGNS


def trial(sim,e,record):
    fit.fit.check(sim,e)
    r,start,stop = e['r'],e['r']['start'],e['stop']
    acts = [e['tape']]
    for m in MODES:
        w = np.array(record['models'][m]['w'])
        acts.append(fit.issue(e,w[None],m=='rise')[0])
    acts = np.array(acts)
    assert abs(acts).max()<=34 and abs(acts[:,:,1:4]-e['origin']).max()<=34
    assert abs(np.diff(acts,axis=1)).max()<=8
    if start is None:
        assert (acts==acts[0]).all()
    else:
        assert (acts[:,:start]==acts[0,:start]).all()
        assert (acts[:,stop:,1:4]==acts[:,stop-1:stop,1:4]).all()
        assert (abs(np.diff(acts[1:,start-2:stop,1:4],n=2,axis=1))<=e['limit'][:,None]).all()
        assert (np.diff(acts[1,start-1:stop,1:4],axis=0)[e['limit']==7]<=0).all()
    ys = fit.stress(sim,e,acts)
    nominal = SIGNS.index(r['params'][106])
    out = {}
    for name,a,y in zip(('original',*MODES),acts,ys):
        hits = fit.prev.count(y,e['deadline'])
        h = y[nominal]
        active = (h[:,3]>0)&(h[:,3]<e['deadline'])
        motion = lift = early = None
        if start is not None:
            p = np.array(r['params'])
            motion = old.audit.motion(p,a,start,stop)
            q = old.audit.archive.measured(p,a)
            lift = float((q[start+6,1:4]-q[start,1:4])@height.LEV)
            early = float(fit.ref.STEP*(a[start,1:4]-e['origin'])@height.LEV)
        out[name] = dict(hits=int(hits[nominal]),signs=hits.tolist(),floor=int(hits.min()),
                 lift=lift,early=early,motion=motion,contacts=h[active,:5].tolist(),
                 thresholds=[int(fit.prev.count(h[None],e['deadline'],k)[0]) for k in (35,40,45,50,55)],
                 commands=a[:,1:4].astype(int).tolist())
    assert out['original']['hits']==e['base']
    return dict(seed=r['seed'],offer=r['offer'],group=r['group'],panel=e['panel'],start=start,stop=stop,
                level=r['params'][109],table=out)


def stats(rows,name):
    ref = np.array([r['table']['original']['hits'] for r in rows])
    arms = [r['table'][name] for r in rows]
    n = np.array([a['hits'] for a in arms])
    motion = {}
    for side in ('issued','measured'):
        data = [a['motion'][side] for a in arms if a['motion']]
        motion[side] = dict(rapid=sum(x['rapid'] for x in data),turns=sum(x['reversals'] for x in data),
            jerk=float(np.median([x['jerk_per_speed'] for x in data])),
            speed=float(np.median([x['speed'] for x in data])))
    identify = lambda test:[[r['panel'],r['seed']] for r,b in zip(rows,test) if b]
    lift = np.array([a['lift'] for a in arms if a['motion']])
    return dict(hits=int(n.sum()),signs=np.sum([a['signs'] for a in arms],axis=0).tolist(),
        floor=sum(a['floor'] for a in arms),reached=[int(sum(n>=i)) for i in (1,2,3,4,8)],
        median=float(np.median(n)),opens=[int(m) for r,m in zip(rows,n) if r['offer']==0],
        active=len(lift),rising=int(sum(lift>0)),median_lift=float(np.median(lift)),
        matches=int(sum(abs(lift-21.82239575421091)<=5)),
        gained=identify(n>ref),lost=identify(n<ref),pairs_lost=identify((ref>=2)&(n<2)),
        motion=motion,thresholds=np.sum([a['thresholds'] for a in arms],axis=0).tolist(),
        tail=max(a['motion']['hold_deg'] for a in arms if a['motion']))


def main():
    f = ROOT/'fit.json'
    model = json.loads(f.read_bytes())
    files = [Path(k) for k in model['pins']]
    assert fit.src.pins(files)==model['pins']
    files += [f,Path(__file__),Path('artifacts/cl1596_early_reserve/results.json')]
    files += [Path(m.__file__) for m in (old,height,height.desk_energy,old.audit,old.audit.archive,old.audit.archive.motion)]
    with law.runtime(fork) as sim:
        rows = [trial(sim,e,model) for screen in (False,True) for e in fit.dataset(files,screen)]
    assert len(rows)==104
    summary = {}
    for panel in ('practice','constant','both'):
        part = [r for r in rows if (r['panel'].startswith('CL') if panel=='practice' else r['panel']==panel)]
        summary[panel] = {k:stats(part,k) for k in ('original',*MODES)}
        for k,s in summary[panel].items():
            print(panel,k,s['hits'],s['floor'],s['reached'],s['motion']['measured']['rapid'],
                  s['median_lift'],s['matches'],flush=True)
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(rows=rows,summary=summary,pins=fit.src.pins(files),
                cpu=fit.ref.job.cpu()),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
