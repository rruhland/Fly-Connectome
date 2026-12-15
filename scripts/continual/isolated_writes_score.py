"""CL195. Compare each counterfactual to deletion of the exact source write."""
from pathlib import Path
import numpy as np
from . import isolated_writes as job
from .isolated_writes import ROOT,DATA,PANELS,ROLES,TESTS,old,_read,_write,digest


def summarize(labels,action,select,launch):
    # scenario, probe goal, source, role, schedule, destination
    mask = select[:,None,:,:,None]
    count = 2*int(select.sum())
    total = count*labels.shape[-1]
    outcomes = {}
    for j,mode in enumerate(ROLES):
        ans = labels[:,:,:,j]
        ref = labels[:,:,:,1]
        def tally(y):
            return int((y&mask).sum())/count
        def score(a,b):
            return dict(won=tally(a),gain=tally(a&~b),loss=tally(b&~a))
        a,b = ans==1,ref==1
        delta = np.sum((a.astype(int)-b)*mask,axis=-1)
        keep = np.broadcast_to(select[:,None],delta.shape)
        net = delta.sum((0,1,3))
        active = select.any((0,2))
        outcomes[mode] = dict(hit=score(a,b),legal=score(ans!=0,ref!=0),
            changed=tally(action[:,:,:,j]!=action[:,:,:,1]),
            better=int((delta[keep]>0).sum()),worse=int((delta[keep]<0).sum()),
            positive=launch[net>0].tolist(),negative=launch[net<0].tolist(),
            flat=launch[(net==0)&active].tolist())
    a,b = outcomes['full'],outcomes['inverted']
    passed = (a['hit']['gain']>a['hit']['loss'] and a['legal']['gain']>a['legal']['loss']
              and a['hit']['won']>b['hit']['won'] and len(a['positive'])>=3)
    return dict(passed=passed,source_observations=int(select.sum()),paired_scores=total,roles=outcomes)


def audit(d,name,z):
    src = job.first(d['launch'],PANELS[name])
    dest = job.first(d['launch'],next(x for k,x in PANELS.items() if k!=name))
    labels = d['sides'][:,:,0]
    pay = z[name+'_signals'].astype(bool)
    action = z[name+'_actions']
    probe = z[name+'_probes']
    assert probe.shape==(4,5,2,23,6,32,23) and probe.min()>=0 and probe.max()<7
    sampled = []
    for k,(slot,g,tests) in enumerate(job.scenario()):
        y = labels[slot,src[:,None],action[k]]
        np.testing.assert_array_equal(y!=0,pay[k,:,:,0])
        np.testing.assert_array_equal(y==g,pay[k,:,:,1])
        target = labels[tests[:,None,None,None,None,None],dest,probe[k]]
        sampled.append(target*np.array([g,-g])[None,:,None,None,None,None])
    scores = np.stack(sampled)
    out = {}
    for j,test in enumerate(TESTS):
        out[test] = {signal:summarize(scores[:,j],probe[:,j],pay[...,0]==v,d['launch'][src])
                     for signal,v in [('win',True),('fault',False)]}
    return out


def report():
    meta = ROOT/'checks.json'
    log = _read(meta)
    assert all(digest(k)==v for k,v in log['pins'].items())
    d,_,files = old.src.load()
    files.update([Path(__file__),Path(job.__file__),meta,DATA])
    with np.load(DATA) as f:
        z = dict(f)
    panels = {k:audit(d,k,z) for k in PANELS}
    return dict(panels=panels,cpu=log['cpu'],init=log['init'],
           passed={s:all(p['opposite'][s]['passed'] for p in panels.values()) for s in ('win','fault')},
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'])
    for name,panel in r['panels'].items():
        for s,g in panel['opposite'].items():
            print(name,s,g['source_observations'],g['passed'])
            for k,v in g['roles'].items():
                print(k,np.round([*v['hit'].values(),*v['legal'].values(),v['changed']],3),
                      len(v['positive']),len(v['negative']),v['better'],v['worse'])
            print('by twist',np.round([p[s]['roles']['full']['hit']['won']-p[s]['roles']['frozen']['hit']['won']
                                      for p in panel.values()],3))
