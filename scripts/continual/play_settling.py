"""CL1055. Learn a common vibration spectrum while camera timing can change."""
import json
from pathlib import Path
from statistics import mean
from time import process_time
import numpy as np

from . import settle_prediction as test
from .settle_prediction import fit,load,score,sim,novel,standard

ROOT = Path('artifacts/cl1055_play_settling')
ROLES = ('accumulate','initial','first','recent','other')
GAINS = np.linspace(0.,1.,11)


def evidence(trace,anchor):
    obs = fit.camera.observe(trace,0.,trace[-1]['obs']['now'],0.)
    ticks,z,frames = obs
    if len(frames)<12 or np.ptp(z)<5:
        return None
    stamp,y,_ = fit.camera.signals(*obs)
    # Each clip has its own timing and magnification. Remove both when
    # evaluating the same response across all previous strokes.
    t = stamp[None,:]-(anchor+np.arange(-20,21,5)[:,None])*.001
    base = fit.camera.centered(np.interp(t,ticks,z))
    modes = np.stack([fit.camera.centered(fit.signal(ticks,z,t.ravel(),w,d).reshape(t.shape))
                      for w,d in fit.GRID])
    possible = base[None,None]+GAINS[None,:,None,None]*modes[:,None]
    a = (possible*y).sum(axis=-1)+100.
    b = (possible**2).sum(axis=-1)+100.
    scale = np.clip(a/b,.75,1.25)
    sse = ((y-possible*scale[...,None])**2).sum(axis=-1)+100.*(scale-1.)**2
    return np.min(sse,axis=-1)


def identify(loss):
    m,j = np.unravel_index(np.argmin(loss),loss.shape)
    w,d = fit.GRID[m]
    return dict(w=w,d=d,gain=float(GAINS[j]))


def history(rows,initial):
    out = []
    aggregate = None
    first = recent = initial
    for r in rows:
        out.append(dict(initial=initial,first=first,recent=recent,
                        accumulate=initial if aggregate is None else identify(aggregate)))
        val = evidence(r['trace'],r['delay_ms'])
        if val is not None:
            recent = identify(val)
            if aggregate is None:
                first = recent
                aggregate = val
            else:
                aggregate = aggregate+val
    return out


def assess(rows,own,other,records):
    taps = test.impulses(rows[0]['warm'])
    out = []
    for r,params,alternate in zip(rows,own,other,strict=True):
        old = records[r['seed']]
        models = dict(params,other=alternate['accumulate'])
        if not r['offer']:
            models['other'] = params['initial']
        prep = r['prefix']['prep']
        commands = [t['issued'][1:4] for t in prep]
        q = [t['encoder'][1:4] for t in prep]
        predictions = {k:[] for k in models}
        for t in r['trace'][:test.LIMIT+1]:
            q.append(t['encoder'])
            for name,model in models.items():
                predictions[name].append(test.risk(np.array(q),commands,taps,model))
            commands.append(t['issued'][1:4])
        assert predictions['initial']==old['values']['own']
        out.append(dict(seed=r['seed'],models=models,values=predictions,actual=old['actual']))
    return out


def grade(data):
    result = {}
    for k in ROLES:
        errors = [[abs(max(a['path'],a['speed']/50)-p)
                   for a,p in zip(r['actual'],r['values'][k],strict=True)] for r in data]
        wait = [test.delay(r,k) for r in data]
        chosen = [test.LIMIT if i is None else i for i in wait]
        bad = [r['seed'] for r,i in zip(data,chosen,strict=True) if r['actual'][i]['flag']]
        result[k] = dict(mae=mean(map(mean,errors)),initial=mean(v[0] for v in errors),wait=mean(chosen),
                         refused=[r['seed'] for r,i in zip(data,wait,strict=True) if i is None],flags=bad)
    a = result['accumulate']
    result['passed'] = not a['flags'] and not a['refused'] and a['wait']<2 and all(
        a['mae']<result[k]['mae'] for k in ROLES[1:])
    return result


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(test.__file__),Path(fit.__file__),Path(fit.camera.__file__)}
    ref = load(test.ROOT/'results.json',files)
    files.update(map(Path,ref['pins']))
    parts = {}
    for k,run in (('startup',standard.run),('nearest',novel.run)):
        src = ref['parts'][k]
        records = {r['seed']:r for r in src['rows']}
        groups = [[r for r in sim.play.read(run.path(g)) if r['role']==k] for g in range(4)]
        models = [history(v,m) for v,m in zip(groups,src['models'],strict=True)]
        data = sum([assess(v,models[g],models[(g+2)%4],records) for g,v in enumerate(groups)],[])
        parts[k] = dict(rows=data,metrics=grade(data))
        print(k,parts[k]['metrics'])
    result = dict(parts=parts,cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):
                  score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
