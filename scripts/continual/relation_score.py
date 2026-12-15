"""CL297. Matched schedule stress tests on identical physical outcomes."""
from pathlib import Path
from time import process_time
import numpy as np
from . import relation_switch as learner,associated_score as prior
from .associated_score import digest,_read,_write

ROOT = Path('artifacts/cl297_relation_switch')
SEEDS = range(2970,3002)
METRICS = ('legal','stable','saved','lost','change','revisit','after','correct','ordinary')


def draw(seed,panel,n,rate,mode,phase,opposed):
    rng = np.random.default_rng(seed+100*panel)
    signs = rng.integers(0,2,2)
    switches = (rng.random((2,n-1))<rate).astype(int)
    sequences = (np.c_[signs,switches].cumsum(1)%2)^phase
    s = sequences[0]
    b = (sequences[1] if mode=='independent' else s.copy())^opposed
    if mode=='reversed':
        b[n//2:] ^= 1
    return s+2*b


def experiment(data,panels,rate,mode):
    count = np.zeros((len(SEEDS),40,len(learner.ROLES),len(METRICS)),dtype=np.int32)
    events = np.zeros((len(SEEDS),3),dtype=np.int32)
    for z,seed in enumerate(SEEDS):
        for panel in range(3):
            ids = np.flatnonzero(panels==panel)
            for phase,opposed in ((0,0),(0,1),(1,0),(1,1)):
                sequence = draw(seed,panel,len(ids),rate,mode,phase,opposed)
                agents = [learner.new(k) for k in learner.ROLES]
                for j,(ix,s) in enumerate(zip(ids,sequence,strict=True)):
                    r = data[s][ix]
                    change = j>0 and s!=sequence[j-1]
                    revisit = change and s==0 and 0 in sequence[:j]
                    late = j>=len(ids)//2
                    events[z] += [change,revisit,late]
                    for i,m in enumerate(agents):
                        a = m.early()
                        body = r['simple' if m.role=='simple' else 'learned'][a]
                        b = m.late(body)
                        y = r['award'][a][b]
                        m.write(body,r['optical'],y[0])
                        won = y[0]
                        if not i:
                            full = won
                        count[z,ix,i] += [won,all(y),full and not won,won and not full,change and won,
                                         revisit and won,late and won,b%2==s%2,s==0 and won]
    summary = {}
    for i,k in enumerate(learner.ROLES):
        total = count[:,:,i].sum(1)
        scores = dict(zip(METRICS,total.mean(0).tolist(),strict=True))
        by_group = [float(count[:,panels==g,i,0].sum(1).mean()) for g in range(3)]
        net = (count[:,:,0,0]-count[:,:,i,0]).mean(0)
        gains = count[:,:,0,0].sum(1)-total[:,0]
        summary[k] = dict(scores,groups=by_group,margin=float(net.sum()-max(0.,net.max())),
                          better=int((gains>0).sum()),worse=int((gains<0).sum()),by_launch=net.tolist(),
                          by_draw=total[:,0].tolist())
    return dict(scores=summary,events=events.mean(0).tolist())


def report():
    start = process_time()
    path = prior.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',path,Path(learner.__file__),Path(prior.__file__)}
    assert all(digest(k)==v for k,v in _read(path)['pins'].items())
    data = prior.inputs(files)
    panels = np.array([r['panel'] for r in data[0]])
    out = {}
    for name,rate in (('fast',.5),('slow',.15)):
        out[name] = {mode:experiment(data,panels,rate,mode) for mode in prior.MODES}
    def check(k,reverse):
        groups = all(a>b for v in out.values() for a,b in zip(v['stable']['scores']['share']['groups'],
                              v['stable']['scores'][k]['groups'],strict=True))
        independent = sum(v['independent']['scores']['share']['legal']-v['independent']['scores'][k]['legal']
                          for v in out.values())
        reversal = sum(v['reversed']['scores']['share']['after']-v['reversed']['scores'][reverse]['after']
                       for v in out.values())
        return dict(groups=groups,independent=independent,reversal=reversal,
                    passed=groups and independent>=0 and reversal>0)
    return dict(checks={k:check(k,'locked' if k=='previous' else k) for k in ('previous','success','error')},
                scores=out,launch=[r['launch'] for r in data[0]],cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['checks'],d['cpu'])
    for r,series in d['scores'].items():
        for k,v in series.items():
            print(r,k,[round(s['legal'],2) for s in v['scores'].values()])
            for m in ['share','previous','locked']:
                z = v['scores'][m]
                print(m,z['groups'],[round(z[f],2) for f in ('stable','change','revisit','after','correct','margin')])
