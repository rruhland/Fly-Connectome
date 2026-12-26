"""CL1619. Intervene on a common timing input without changing the optical forecast."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import shared_lag as study, transfer_filter as trial
from .shared_lag import ROOT,train,run,law,fork,ref,src

MODES = ('carry','base','common','local','reverse','recent','reset','fixed','constant')
ARMS = ('usual','exchange',*trial.ARMS)


def history(play,sim,items,g,preset,model,checks):
    base = run.start(len(MODES))
    states = base.copy()
    prior = study.integrated(base[:1])
    w = np.asarray(preset['w'])[None]
    before = np.zeros((1,3))
    seen = False
    rows = []
    for e in items:
        r = e['r']
        if g<2:
            p = e['p'][g]
        else:
            p = trial.response(e['p'][0],model,ARMS[g])
        states[MODES.index('reset')] = base[0]
        d = study.design(e,w)
        f = study.change(states,prior)
        f[MODES.index('recent')] = before[0]
        f[MODES.index('base')] = 0.
        f[MODES.index('constant')] = preset['average'] if seen else 0.
        x = np.concatenate([study.inputs(e,d,one[None],key) for key,one in zip(MODES,f,strict=True)])
        u,q = play(p,e,x,states)
        j = MODES.index('fixed')
        states[j] = base[j]
        a,b = play(p,e,x[j:j+1],states[j:j+1],learning='fixed')
        u[j],q[j] = a[0],b[0]
        np.testing.assert_array_equal(states[j],base[j])
        lo = r['start']
        if lo is not None:
            if not seen:
                for k in range(len(MODES)):
                    if MODES[k]!='fixed':
                        np.testing.assert_array_equal(u[k],u[0])
            seen = True
            j = MODES.index('recent')
            readings = run.STEP*np.floor(q[j,lo:]/run.STEP+.5)
            cmd = np.diff(u[j,lo-1:,1:4],axis=0)*run.STEP
            posterior,_ = trial.observe(base[j],readings,cmd)
            before = study.change(posterior[None],prior)
            for tape,points in zip(u,q,strict=True):
                np.testing.assert_allclose(points,run.audit.archive.measured(p,tape)[:-1,1:4],atol=1.e-9,rtol=0)
                assert np.max(abs(np.diff(tape[:,1:4],axis=0)))<=8
                assert np.max(abs(tape[e['stop']-1,1:4]-tape[e['stop']-2,1:4]))<=4
        scores = run.fit.prev.count(sim(p,u,e['setup']),e['deadline'])
        i = MODES.index('base')
        reference = checks[ARMS[g],e['panel'],r['seed']]
        assert reference==(u[i,:,1:4].astype(int).tolist(),scores[i])
        motion = [None if lo is None else run.audit.motion(p,t,lo,e['stop']) for t in u]
        rows.append(dict(arm=ARMS[g],group=r['group'],panel=e['panel'],offer=r['offer'],seed=r['seed'],
           start=lo,change=f.tolist(),scores=scores.tolist(),tape=u[:,:,1:4].astype(int).tolist(),motion=motion))
    return rows


def summary(rows):
    scores = np.array([r['scores'] for r in rows])
    groups = np.array([r['group'] for r in rows])
    first = np.array([r['offer']==0 for r in rows])
    stats = {}
    for j,mode in enumerate(MODES):
        active = [r['motion'][j] for r in rows if r['start'] is not None]
        n = scores[:,j]
        delta = n-scores[:,MODES.index('base')]
        stats[mode] = dict(hits=int(n.sum()),groups=[int(n[groups==k].sum()) for k in range(4)],
             first=int(n[first].sum()),reached=[int((n>=i).sum()) for i in (1,2,3,4)],
             gained=int(delta.clip(min=0).sum()),lost=int(-delta.clip(max=0).sum()),
             rapid=sum(a['measured']['rapid'] for a in active),
             peak=max(a['hold_deg'] for a in active),median=float(np.median([a['hold_deg'] for a in active])),
             speed=float(np.median([a['measured']['speed'] for a in active])),
             jerk=float(np.median([a['measured']['jerk_per_speed'] for a in active])))
    return stats


def main():
    fit = ROOT/'fit.json'
    preset = json.loads(fit.read_bytes())
    files = [Path(p) for p in preset['pins']]
    assert src.pins(files)==preset['pins']
    old = train.ROOT/'results.json.gz'
    transfers = trial.ROOT/'results.json.gz'
    files += [Path(__file__),fit,old,transfers,Path(trial.__file__),Path(trial.shape.__file__)]
    checks = {}
    for r in json.loads(gzip.decompress(old.read_bytes()))['rows']:
        a = r['table']['cap']
        checks[r['arm'],r['panel'],r['seed']] = ([t[1:4] for t in a['commands']],a['hits'][0])
    for r in json.loads(gzip.decompress(transfers.read_bytes()))['rows']:
        if r['player']=='capped':
            for rec in r['events']:
                checks[r['arm'],r['panel'],rec['seed']] = (rec['tape'][0],rec['scores'][0])
    files.append(trial.shape.ROOT/'results.json')
    model = np.array(json.loads(files[-1].read_bytes())['fits']['shape'])
    assert len(checks)==240
    rows = []
    with run.runtime() as play,law.runtime(fork) as sim:
        for items in train.histories(files,True):
            for g in range(len(ARMS)):
                rows.extend(history(play,sim,items,g,preset,model,checks))
            print(len(rows),ref.job.cpu(),flush=True)
    stats = {}
    for key in (*ARMS,'all'):
        table = summary([r for r in rows if key=='all' or r['arm']==key])
        stats[key] = table
        print(key,[(v['hits'],v['reached'][1]) for v in table.values()])
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(pins=src.pins(files),rows=rows,stats=stats,
                        cpu=ref.job.cpu()),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
