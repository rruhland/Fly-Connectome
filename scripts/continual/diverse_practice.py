"""CL204. Learn on one practiced stroke per input, with two movements withheld."""
from pathlib import Path
from time import process_time
import numpy as np
from . import motion_steps_score as prior
from .motion_steps_score import skill,digest,_write

ROOT = Path('artifacts/cl204_diverse_practice')
STEPS = (1,8,32,103)


def schedules(y,phase):
    acts = (np.arange(len(y))+phase)%9
    ix = np.arange(len(y))
    paid = y[ix,acts]
    n = min(int(paid.sum()),int((~paid).sum()),16)
    win = ix[paid][:n]
    fault = ix[~paid][:n]
    balanced = np.column_stack((win,fault)).ravel()
    return acts,dict(wins=win,faults=fault,half=balanced[:n],both=balanced)


def practice(q,r,actions,ids,limit=None):
    player = skill.Motion()
    pick = actions[ids]
    player.update(q[ids,pick,:limit],r[ids,pick,:limit])
    if limit:
        assert player.samples==len(ids)*(limit-2)
    return player


def evaluate(model,groups,arm,shift):
    q,r,p = (np.concatenate([g[k] for g in groups]) for k in range(3))
    pred = skill.rollout(model,q[:,5],q[:,6],r[:,5:15])[:,-1]
    est = arm.pose(pred)
    est[:,:3] += shift
    panel = []
    start = 0
    for g in groups:
        sl = slice(start,start+len(g[0]))
        panel.append(prior.summary(q[sl,14],p[sl,14],pred[sl],est[sl]))
        start = sl.stop
    return dict(samples=model.samples if model else 0,panels=panel)


def report():
    d,b,q,p,r,arm,shift,files = prior.samples()
    start = process_time()
    train = np.flatnonzero(d['panel']==0)
    assert np.array_equal(train,np.arange(103))
    def group(k,sel):
        ix = (d['panel']==1)&(b['group']==k)
        return tuple(v[ix,sel].reshape(-1,33,v.shape[-1]) for v in (q,r,p))
    groups = [group(k,sel) for sel in (slice(9,11),slice(0,9)) for k in (0,1)]
    def test(model):
        return evaluate(model,groups,arm,shift)
    baseline = dict(fixed=test(None))
    for n in STEPS:
        baseline[str(n)] = test(practice(q,r,np.zeros(len(train),int),train[:n]))
    rows = []
    for offset in range(9):
        actions,ablations = schedules(b['outcome'][train,:,0],offset)
        row = {str(n):test(practice(q,r,actions,train[:n])) for n in STEPS}
        row.update({name:test(practice(q,r,actions,ids,12)) for name,ids in ablations.items()})
        rows.append(row)
    panels = []
    for j in range(4):
        def distance(s):
            return s['panels'][j]['mm'][0]
        stock = {key:distance(s) for key,s in baseline.items()}
        summaries = {key:np.median([row[key]['panels'][j]['mm']+row[key]['panels'][j]['angle']
                                    for row in rows],axis=0).tolist() for key in rows[0]}
        v = {key:a[0] for key,a in summaries.items()}
        good = v['103']<min(15.,.75*stock['103'],.75*stock['fixed'],v['8'])
        both = max(v['half'],v['both'])<min(v['wins'],v['faults'])
        panels.append(dict(stock=stock,diverse=summaries,passed=good,both=both))
    files.update([ROOT/'PROTOCOL.md',Path(__file__),Path(prior.__file__)])
    return dict(baseline=baseline,rows=rows,panels=panels,advance=all(g['passed'] for g in panels[:2]),
                complement=all(g['both'] for g in panels[:2]),cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['complement'],r['cpu'])
    for p in r['panels']:
        print(p['stock'],{k:np.round(v[:2],1).tolist() for k,v in p['diverse'].items()})
    print([v['wins']['samples'] for v in r['rows']])
