"""CL1568. Compare bounded public inputs on the recorded optical histories."""
import json
from pathlib import Path

import numpy as np

from . import paired_lift as audit, rise_motor as fit
from .rise_motor import ROOT, MODES, src, ref


def trial(sim, ex, w):
    r = ex['r']
    stop, cut, start = r['stop'], ex['cut'], r['start']
    policies = np.tile(w,(len(MODES),1))
    policies[0] = 0
    u = fit.commands(ex,policies,np.arange(len(MODES)))
    np.testing.assert_array_equal(u[0],ex['tape'])
    assert (u[:,:cut]==u[0,:cut]).all() and (u[:,:,::4]==u[0,:,::4]).all()
    assert (u[:,stop:] == u[:,stop-1:stop]).all()
    active = u[:,:,:]
    assert np.max(abs(active))<=34 and np.max(abs(active[:,:,1:4]-ex['origin']))<=34
    assert np.max(abs(np.diff(active,axis=1)))<=8
    if ex['screen'] and ex['steps']:
        delta = abs(np.diff(u[:,cut-2:stop,1:4],n=2,axis=1))
        assert (delta <= np.array([v[0][-1] for v in ex['steps']])[None,:,None]).all()
    flights = [fit.evaluate(sim,ex,u,spin) for spin in (0,-1,1)]
    for h in flights:
        assert (h[:,0,:] == h[:1,0,:]).all()
    runs = np.stack([fit.count(h,ex['deadline']) for h in flights])
    table = {}
    for i, mode in enumerate(MODES):
        movement = audit.motion(np.array(r['params']),u[i],start,stop) if start is not None else None
        h = flights[0][i]
        hits = h[(h[:,3]>0)&(h[:,3]<ex['deadline'])]
        table[mode] = dict(runs=runs[:,i].tolist(),motion=movement,
            changed=bool((u[i]!=u[0]).any()), contacts=hits[:5].tolist(),
            thresholds=[int(fit.count(h[None],ex['deadline'],mm)[0]) for mm in (35,40,45,50,55)],
            updates=u[i,cut:stop,1:4].astype(int).tolist())
    return dict(seed=r['seed'],panel=ex['panel'],group=r['group'],offer=r['offer'],cut=cut,
                available=bool(ex['steps']),start=start,stop=stop,locations=ex['loc'].tolist(),table=table)


def summary(rows, mode):
    signals = [r['table'][mode] for r in rows]
    ref = np.array([r['table']['original']['runs'][0] for r in rows])
    n = np.array([b['runs'] for b in signals])
    delta = n[:,0]-ref
    diff = [sum(int(z) for r,z in zip(rows,delta) if r['group']==k) for k in range(4)]
    movement = [s['motion'] for s in signals if s['motion']]
    motions = {}
    for label in ('measured','issued'):
        data = [r[label] for r in movement]
        motions[label] = dict(rapid=sum(v['rapid'] for v in data),
            turns=sum(v['reversals'] for v in data),
            speed=float(np.median([v['speed'] for v in data])),
            jerk=float(np.median([v['jerk_per_speed'] for v in data])))
    return dict(hits=n.sum(0).tolist(),robust=int(n.min(1).sum()),
        counts=[int(sum(n[:,0]>=i)) for i in (1,2,3,4,8)],
        offers=[sum(int(z) for z,r in zip(n[:,0],rows) if r['offer']==k)
            for k in sorted({r['offer'] for r in rows})],
        median=float(np.median(n[:,0])), held=sum(s['motion'] is None for s in signals),
        changed=sum(s['changed'] for s in signals),group_delta=diff,without_best=sum(diff)-max(diff),
        gained=[r['seed'] for r,d in zip(rows,delta) if d>0],
        lost=[r['seed'] for r,d in zip(rows,delta) if d<0],
        thresholds=np.sum([b['thresholds'] for b in signals],0).tolist(),motion=motions,
        tail=max(s['hold_deg'] for s in movement))


def main():
    path = ROOT/'fit.json'
    record = json.loads(path.read_bytes())
    files = [Path(x) for x in record['pins']]
    assert src.pins(files)==record['pins']
    files.extend([path,Path(audit.__file__),Path(audit.archive.__file__),
                  Path(audit.archive.motion.__file__),Path(__file__)])
    w = np.array(record['w'])
    with fit.law.runtime(fit.fork) as sim:
        examples = list(fit.examples(files))+list(fit.examples(files,True))
        assert len(examples)==104
        for ex in examples:
            fit.check(sim,ex)
        rows = [trial(sim,ex,w) for ex in examples]
    stats = {}
    for name in ('practice','constant','both'):
        batch = [r for r in rows if (r['panel'].startswith('CL') if name=='practice' else r['panel']==name)]
        stats[name] = {m:summary(batch,m) for m in MODES}
        for m,s in stats[name].items():
            print(name,m,s['hits'],s['counts'][:3],s['motion']['measured']['rapid'],s['gained'],s['lost'])
    with (ROOT/'results.json.gz').open('xb') as f:
        import gzip
        data = dict(rows=rows,stats=stats,pins=src.pins(files),cpu=ref.job.cpu())
        f.write(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
