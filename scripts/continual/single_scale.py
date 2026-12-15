"""CL210. Recover continuous wrist scaling from a single ordinary action."""
from pathlib import Path
from time import process_time
import numpy as np
from . import scale_memory_score as source
from .scale_memory_score import learner,practice,digest,_write

ROOT = Path('artifacts/cl210_single_scale')
GRID = np.linspace(.60,1.40,21)
SIZES = (1,8,32,103)


def estimate(model,q,r,u,limits):
    errors = np.column_stack([learner.error(model,q,r,u,limits,g) for g in GRID])
    likelihood = np.exp(np.maximum(-6.,(errors.min(1,keepdims=True)-errors)/.002))
    return likelihood@GRID/likelihood.sum(1)


def first(launch,indices):
    pick = {}
    for i in indices:
        pick.setdefault(launch[i],i)
    return np.array(list(pick.values()))


def actions(a,signals,ix,limits,models):
    q,r,u = (a['q'][ix,:,0].reshape(-1,9,5),a['ref'][ix].reshape(-1,5),a['public'][ix,:,0].reshape(-1,8,5))
    estimates = {name:estimate(model,q,r,u,limits).reshape(len(ix),3) for name,model in models.items()}
    def choose(x):
        return np.argmin(abs(x[...,None]-learner.GAINS),axis=2)
    choices = {k:choose(v) for k,v in estimates.items()}
    choices.update(none=np.zeros((len(ix),3),int),peak=signals['peak'][ix,:,0],
                   discrete=signals['varied'][ix,:,0].argmax(2),old_cap=signals['cap'][ix,:,0].argmax(2),
                   reverse=choose(2-estimates['103']),matched=np.tile(np.arange(3),(len(ix),1)))
    return estimates,choices


def contrast(y,gain,choice):
    # Broadcast one frozen action over each different destination launch.
    paid = y[None,:,0,0]
    before = y[:,gain,0].T
    after = y[:,gain,choice].T
    switched = y[:,np.zeros_like(gain),choice].T
    return dict(base=float(before.sum(1).mean()),count=float(after.sum(1).mean()),
                gain=float((after&~before).sum(1).mean()),lost=float((before&~after).sum(1).mean()),
                net=float((after.sum(1)-before.sum(1)).mean()),
                nominal=float((switched.sum(1)-paid.sum()).mean()),
                better=int((after.sum(1)>before.sum(1)).sum()),worse=int((after.sum(1)<before.sum(1)).sum()))


def evaluate(a,signals,src,dest,limits,models):
    y = a['outcome']
    estimates,choices = actions(a,signals,src,limits,models)
    gain = np.broadcast_to(np.arange(3),(len(src),3))
    def summarize(mask):
        g = gain[mask]
        if not len(g):
            return None
        def outcomes(v):
            return {k:contrast(v,g,choice[mask]) for k,choice in choices.items()}
        return dict(n=len(g),error={k:np.percentile(abs(v[mask]-learner.GAINS[g]),[50,90]).tolist()
                      for k,v in estimates.items()},
                    legal=outcomes(y[dest,...,0]),stable=outcomes(y[dest].all(-1)))
    groups = dict(nominal=summarize(gain==0),shift=summarize(gain>0))
    for name,paid in [('win',True),('fault',False)]:
        cond = y[src,:,0,0]==paid
        group = groups[name] = summarize((gain>0)&cond)
        parts = [summarize(cond&(gain==i)) for i in (1,2)]
        group['by_scale'] = parts
        if all(parts):
            group['balanced_net'] = {k:float(np.mean([p['legal'][k]['net'] for p in parts])) for k in choices}
    def check(k):
        grp = groups[k]
        v = grp['legal']
        return (v['103']['net']>max(v[role]['net'] for role in ('none','cap','old_cap'))
                and grp['stable']['103']['net']>=0)
    passed = (groups['nominal']['legal']['103']['net']>=0 and groups['shift']['error']['103'][0]<.10
              and all(check(k) for k in ('win','fault')))
    return dict(src=a['index'][src].tolist(),dest=a['index'][dest].tolist(),
                groups=groups,passed=passed,estimates={k:v.tolist() for k,v in estimates.items()},
                actions={k:v.tolist() for k,v in choices.items()})


def report():
    start = process_time()
    a,signals,peak,ids,_,files = source.load()
    _,_,q,_,r,_,_,pins = practice.prior.samples()
    files.update(pins)
    files.update([ROOT/'PROTOCOL.md',Path(__file__),Path(source.__file__)])
    with np.load(source.ROOT/'trials-0.npz') as z:
        limits = z['limits']
    assert len(ids)==103
    models = {str(n):practice.practice(q,r,np.arange(len(q))%9,ids[:n]) for n in SIZES}
    models['cap'] = None
    later,rapid = [first(a['launch'],ix) for ix in (range(61,116),range(61))]
    assert (len(later),len(rapid))==(23,33)
    rows = [evaluate(a,signals,x,y,limits,models) for x,y in ((later,rapid),(rapid,later))]
    return dict(rows=rows,passed=all(p['passed'] for p in rows),cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'])
    for s in r['rows']:
        print('errors',s['groups']['shift']['error'])
        for key,v in s['groups'].items():
            print(key,v['n'],np.round([v['legal'][k]['net'] for k in v['legal']],2),v['legal']['103'],
                  round(v['stable']['103']['net'],2))
            if 'by_scale' in v:
                print('scales',[(p['n'],p['legal']['103']['net']) if p else '-' for p in v['by_scale']])
