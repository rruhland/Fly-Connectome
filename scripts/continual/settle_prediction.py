"""CL1054. Evaluate the residual at the time a learned indicator would go quiet."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch

import numpy as np

from . import blade_sessions_score as novel,changing_clock_score as standard,empty_response as predictor
from .empty_response import hold,fit,sim,load,score
from .session_play_score import prior as audit

ROOT = Path('artifacts/cl1054_settle_prediction')
LIMIT = 12
LAGS = 8


def impulses(warm):
    u = np.diff([t['issued'][1:4] for t in warm],axis=0)
    dq = np.diff([t['encoder'][1:4] for t in warm],axis=0)
    x = np.lib.stride_tricks.sliding_window_view(u,LAGS,axis=0)[:,:,::-1]
    return np.stack([np.linalg.solve(a.T@a+.01*np.eye(LAGS),a.T@b)
                     for a,b in zip(x.transpose(1,0,2),dq[LAGS-1:].T,strict=True)])


def risk(q,cmd,taps,model):
    # The newest encoder precedes the write. Forecast holding the last reference.
    assert len(q)==len(cmd)+1
    diff = np.diff(cmd,axis=0)[-LAGS+1:]
    history = np.pad(diff,((0,3),(0,0)))
    future = np.array([np.sum(taps*history[i:i+LAGS][::-1].T,axis=1) for i in range(3)])
    z = np.vstack((q,q[-1]+np.cumsum(future,axis=0)))@hold.rates.LEVER
    ticks = (np.arange(len(z))-len(q)+1)/30
    t = np.linspace(0,.1,31)
    path = np.interp(t,ticks,z)
    if model:
        path += model['gain']*fit.signal(ticks,z,t,model['w'],model['d'])
    distance = abs(np.diff(path))
    return float(max(distance.sum(),distance.max()*300/50))


def windows(w):
    # Dense motion and blade pose are evaluator-only.
    times = np.asarray(w.times)
    sel = times[(times>=-.5-1e-10)&(times<=1.e-10)]
    centers = [w.rig.face(w.sample(t)) for t in sel]
    segment = 1000*np.linalg.norm(np.diff(centers,axis=0),axis=1)
    out = []
    for i in range(LIMIT+1):
        m = (sel[:-1]>=-.5+i/30-1e-10)&(sel[1:]<=-.4+i/30+1e-10)
        assert abs(np.diff(sel)[m].sum()-.1)<1.e-9
        d = segment[m]
        s = d/np.diff(sel)[m]
        out.append(dict(path=float(d.sum()),speed=float(max(s)),flag=bool(d.sum()>1 or max(s)>50)))
    return out


def session(arg):
    which,g,models,paths = arg
    start = process_time()
    suite,k = (novel,'nearest') if which else (standard,'startup')
    run = suite.run
    rows = [r for r in sim.play.read(run.path(g)) if r['role']==k]
    taps = impulses(rows[0]['warm'])
    read = sim.play.read
    def subset(path):
        return rows if Path(path)==run.path(g) else read(path)
    actual = []
    original = audit.blade
    def capture(w):
        actual.append(windows(w))
        return original(w)
    forecast = novel.parent.forecast if which else standard.forecast
    with (run.study(),patch.object(sim.play,'read',subset),patch.object(audit,'blade',capture)):
        standard.replay.verify(g,(k,),forecast)
    out = []
    for r,v in zip(rows,actual,strict=True):
        assert abs(v[0]['path']-paths[r['seed']])<1.e-7
        prep = r['prefix']['prep']
        cmd = [t['issued'][1:4] for t in prep]
        enc = [t['encoder'][1:4] for t in prep]
        values = {s:[] for s in ('own','rotated','joint')}
        for i,t in enumerate(r['trace'][:LIMIT+1]):
            assert t['i']==-15+i and t['issued']==prep[-1]['issued']
            enc.append(t['encoder'])
            for s,params in zip(values,(models[g],models[(g+2)%4],None),strict=True):
                values[s].append(risk(np.asarray(enc),cmd,taps,params))
            cmd.append(t['issued'][1:4])
        out.append(dict(seed=r['seed'],g=g,actual=v,values=values))
    return out,process_time()-start


def delay(r,k):
    if k in ('now','fixed'):
        return 0 if k=='now' else 2
    return next((i for i,a in enumerate(r['values'][k]) if a<=.5),None)


def grade(rows):
    out = {}
    for k in ('now','fixed','joint','rotated','own'):
        selected = [delay(r,k) for r in rows]
        waits = [i if i is not None else LIMIT for i in selected]
        measured = [r['actual'][i] for r,i in zip(rows,waits,strict=True)]
        flags = [r['seed'] for r,a in zip(rows,measured,strict=True) if a['flag']]
        random = sum(mean(r['actual'][i]['flag'] for i in waits) for r in rows)
        details = dict(flags=flags,wait=mean(waits),longest=max(waits),refused=selected.count(None),
                       path=mean(m['path'] for m in measured),random=random)
        if k in rows[0]['values']:
            def values(flag):
                return [r['values'][k][0] for r in rows if r['actual'][0]['flag']==flag]
            details['auc'] = mean((a>b)+.5*(a==b) for a in values(True) for b in values(False))
        out[k] = details
    a = out['own']
    out['passed'] = not a['flags'] and not a['refused'] and a['wait']<2 and a['random']>0
    return out


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(novel.__file__),Path(standard.__file__),
             Path(hold.rates.__file__),Path(audit.__file__),Path(predictor.__file__)}
    parts = {}
    cpu = 0.
    for which,run in enumerate((standard.run,novel.run)):
        ref = load(run.ROOT/'results.json',files)
        files.update(map(Path,ref['pins']))
        k = 'nearest' if which else 'startup'
        models = [predictor.lesson(next(r for r in sim.play.read(run.path(g)) if r['role']==k)) for g in range(4)]
        paths = {r['seed']:r['recovery']['blade']['path'] for j in ('groups','waits') for r in ref[j][k]}
        with ProcessPoolExecutor(4) as pool:
            groups,times = zip(*pool.map(session,[(which,g,models,paths) for g in range(4)]))
        rows = sum(groups,[])
        cpu += sum(times)
        parts[k] = dict(models=models,rows=rows,metrics=grade(rows))
        print(k,parts[k]['metrics'],flush=True)
    data = dict(parts=parts,cpu=cpu+process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):
                score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(data['cpu'])


if __name__=='__main__':
    main()
