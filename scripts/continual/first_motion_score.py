"""CL216. Blind inference from the first four movements of each new stroke."""
from pathlib import Path
from time import process_time
import numpy as np
from . import single_scale as grid, first_motion as motor, first_motion_trials as trial
from .single_scale import source, practice, learner, digest, _write
from .first_motion_trials import ROOT, _read

CONTROLS = ('original','lower','higher','peak','cap')


def decide(q,r,u,limits,models,peak):
    assert q.shape[1:]==(motor.OBSERVE+1,5) and u.shape[1:]==(motor.OBSERVE,5)
    def nearest(v):
        return np.argmin(abs(v[:,None]-learner.GAINS),axis=1)
    est = {k:grid.estimate(m,q,r,u,limits) for k,m in models.items()}
    choice = {k:nearest(v) for k,v in est.items()}
    choice.update(reverse=nearest(2.-est['diverse']),
                  peak=np.argmin(abs(learner.peak(q)[:,None]-peak/learner.GAINS),axis=1))
    return est,choice


def grade(y,choices,full,launch):
    i,g = np.indices(y.shape[:2])
    first = np.isin(i,grid.first(launch,range(len(y))))
    choices = dict(choices,original=g*0,lower=g*0+1,higher=g*0+2,informed=g,full=g)
    earned = {k:(full if k=='full' else y)[i,g,v] for k,v in choices.items()}
    def contrast(v,base,mask):
        win,ref = v[...,0],base[...,0]
        diff = mask*(win.astype(int)-ref.astype(int))
        best = max([0]+[diff[launch==j].sum() for j in set(launch)])
        return [int((mask&win&~ref).sum()),int((mask&ref&~win).sum()),int(diff.sum()-best)]
    def counts(v,mask):
        return [int((v[...,0]&mask).sum()),int((v.all(-1)&mask).sum())]
    def study(k):
        v = earned[k]
        changed = g!=0
        return dict(changed=counts(v,changed),low=counts(v,g==1),high=counts(v,g==2),
                    first=counts(v,first&changed),sham=counts(v,g==0),
                    correct=int(((choices[k]==g)&changed).sum()),actions=choices[k].tolist(),
                    vs_original=contrast(v,earned['original'],changed),
                    vs_control=contrast(earned['diverse'],v,changed))
    stats = {k:study(k) for k in choices}
    d = stats['diverse']
    passed = (d['sham'][0]>=stats['original']['sham'][0] and
              all(stats[k]['vs_control'][2]>0 and d['changed'][1]>=stats[k]['changed'][1]
                  for k in CONTROLS))
    return dict(stats=stats,n=len(y),first=int(first[:,0].sum()),passed=passed)


def report():
    start = process_time()
    a,_,_,ids,_,files = source.load()
    _,_,q,_,r,_,_,pins = practice.prior.samples()
    files.update(pins)
    files.update([ROOT/'PROTOCOL.md',Path(__file__),Path(source.__file__),Path(grid.__file__),
                  Path(trial.__file__),Path(motor.__file__)])
    y = np.zeros((116,3,3,3),bool)
    seen = []
    cpu = 0.
    for j in range(4):
        data = ROOT/f'trials-{j}.npz'
        meta = data.with_suffix('.json')
        s = _read(meta)
        assert all(digest(k)==v for k,v in s['pins'].items())
        cpu += s['cpu']
        files.update([meta,data])
        with np.load(data) as z:
            limits = z['limits']
            ix = np.searchsorted(a['index'],z['index'])
            np.testing.assert_array_equal(a['index'][ix],z['index'])
            np.testing.assert_array_equal(a['launch'][ix],z['launch'])
            seen.extend(ix)
            y[ix] = z['outcome']
    assert sorted(seen)==list(range(len(y))) and len(ids)==103
    np.testing.assert_array_equal(y[:,:,0],a['outcome'][:,:,0])
    order = np.arange(len(q))%9
    models = dict(cap=None,one=practice.practice(q,r,order,ids[:1]),
                  stock=practice.practice(q,r,order*0,ids),diverse=practice.practice(q,r,order,ids))
    n = motor.OBSERVE
    peak = float(np.quantile(learner.peak(q[ids,order[ids],:n+1]),.95))
    estimates,choices = decide(a['q'][:,:,0,:n+1].reshape(-1,n+1,5),a['ref'].reshape(-1,5),
                              a['public'][:,:,0,:n].reshape(-1,n,5),limits,models,peak)
    cases = []
    for ix in (slice(61,None),slice(61)):
        actions = {k:v.reshape(-1,3)[ix] for k,v in choices.items()}
        cases.append(grade(y[ix],actions,a['outcome'][ix],a['launch'][ix]))
    return dict(peak=peak,estimates={k:v.reshape(-1,3).tolist() for k,v in estimates.items()},
                cases=cases,passed=all(c['passed'] for c in cases),cpu=cpu+process_time()-start,
                branches=int(y[...,0].size+2*y[...,0].sum()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    s = report()
    _write(ROOT/'results.json',s)
    print(s['branches'],s['cpu'])
    for g in s['cases']:
        print(g['n'],g['first'],g['passed'])
        for k,v in g['stats'].items():
            print(k,*[p for t,p in v.items() if t!='actions'])
