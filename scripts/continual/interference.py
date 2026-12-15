"""CL091. What changes on a different launch immediately after one update?"""
from pathlib import Path
from time import process_time
import numpy as np
from . import drive_recall_score as s
from .drive_recall import w,_read,_write,digest

ROOT = Path('artifacts/cl091_interference')
PLAN = ROOT/'PROTOCOL.md'


def history(practice,test):
    x = s.encode(test['features'])
    base = s.Learner(x.shape[-1])
    for a,y in zip(s.encode(practice['features']),practice['survived'][:,1:,4],strict=True):
        base.update(a,y)
    coef = lambda:np.linalg.solve(base.A,base.b)
    frozen = x@coef()
    keys = np.stack([w.key(f) for f in test['forecast']])
    steps,probes = [],[]
    for i,z in enumerate(x):
        old = x@coef()
        j,f = int(old[i].argmax()),int(frozen[i].argmax())
        win = bool(test['survived'][i,1+j,4])
        base.update(z[j],win)
        new = x@coef()
        steps.append(dict(choice=j+1,prior=f+1,win=win,before=float(old[i,j]),after=float(new[i,j]),
                   prior_score=float(frozen[i,j]),prior_rank=int(1+(frozen[i]>frozen[i,j]).sum()),
                   distance=float(test['dist'][i,j]),prior_distance=float(test['dist'][i,f])))
        for k in range(i+1,len(x)):
            if test['launch'][k]==test['launch'][i]:
                continue
            p,q = int(old[k].argmax()),int(new[k].argmax())
            u,v = test['survived'][k,[1+p,1+q]]
            probes.append(dict(i=i,k=k,win=win,before=p+1,after=q+1,
                        distance=float(np.linalg.norm(keys[i]-keys[k])),
                        displacement=float(test['dist'][k,q]-test['dist'][k,p]),
                        legal=int(v[4])-int(u[4]),robust=int(v.all())-int(u.all())))
    return steps,probes


def grade(rows):
    def impact(label):
        net = [sum(r[label] for r in rows if r['i']==j) for j in set(r['i'] for r in rows)]
        return dict(gained=sum(r[label]>0 for r in rows),lost=sum(r[label]<0 for r in rows),
                    sources=len(net),helpful=sum(v>0 for v in net),harmful=sum(v<0 for v in net))
    return dict(n=len(rows),changed=sum(r['before']!=r['after'] for r in rows),
                farther=sum(r['displacement']>0 for r in rows),
                delta=sum(r['displacement'] for r in rows)/len(rows) if rows else None,
                legal=impact('legal'),robust=impact('robust'))


def run():
    start = process_time()
    prev = s.ROOT/'results.json'
    source = _read(prev)
    assert s.report()==source
    files = {Path(__file__),Path(s.__file__),Path(w.__file__),PLAN,prev}
    a,b,c,d = [s.load(files,k)[0] for k in range(4)]
    test = s.combine(c,d)
    steps,probes = history(s.combine(a,b),test)
    assert [r['choice'] for r in steps]==source['choices']['online']
    assert [r['prior'] for r in steps]==source['choices']['frozen']
    split = float(np.median([r['distance'] for r in probes]))
    summary = {}
    for name,win in [('all',None),('win',True),('fault',False)]:
        rows = [r for r in probes if win is None or r['win']==win]
        summary[name] = dict(all=grade(rows),near=grade([r for r in rows if r['distance']<split]),
                             far=grade([r for r in rows if r['distance']>=split]))
    far = summary['all']['far']
    alarm = far['changed']*4>=far['n'] and far['legal']['lost']>far['legal']['gained']
    means = {}
    for group in range(2):
        rows = [r for r,k in zip(steps,test['index'],strict=True) if k[0]==group]
        means[str(group)] = {k:float(np.mean([r[k] for r in rows])) for k in
                           ('prior_rank','distance','prior_distance','before','after','prior_score')}
    _write(ROOT/'results.json',dict(interference=alarm,summary=summary,means=means,steps=steps,
                probes=probes,split=split,cpu=process_time()-start,
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))
    print(alarm,means)
    for name,g in summary.items():
        for radius,t in g.items():
            print(name,radius,t['n'],t['changed'],round(t['delta'],3),t['legal'],t['robust']['gained'],t['robust']['lost'])


if __name__=='__main__':
    run()
