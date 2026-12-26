"""CL1220. Check each active prediction against the selected history."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import joint_exchange as run,response_return_score as source
from .joint_exchange import ROOT,ROLES
from .response_return_score import original,linear,paired,panel,last,sim,base,study,matched_compare

continuous = original.prior.panel.continuous
REF = run.prior.ROOT/'switch'
MATCH = dict(restart='carry',between='startup')


def dense(history,arms):
    """Replay incremental regressions as full least squares in measurement space."""
    prior = continuous.study.body.prior(arms,'broad')
    gram = np.linalg.inv(prior['P'])
    rhs = gram@prior['mean']
    previous = None
    issued = np.zeros(3)
    inputs = np.zeros((3,8))
    counts = []
    for j,r in enumerate(history):
        before = r['warm']+r['idle']+r['prefix']['prep']
        count = 0
        for i,t in enumerate(before+r['trace']):
            if i==len(before):
                if not j:
                    initial = gram.copy(),rhs.copy()
                if r['role']=='restart':
                    gram,rhs = (x.copy() for x in initial)
                prepared = np.linalg.solve(gram,rhs)
            active = i>=len(before)
            sample = continuous.study.readout(t)
            u,q = map(np.asarray,(sample['u'],sample['q']))
            a = (np.eye(3)[:,:,None]*inputs[:,None,:]).reshape(3,24)
            def weights():
                return prepared if r['role']=='between' else np.linalg.solve(gram,rhs)
            if active:
                np.testing.assert_allclose(t['pred'],a@weights(),atol=1.e-9,rtol=0.)
            if previous is not None and np.any(a):
                gram += a.T@a
                rhs += a.T@(q-previous)
                count += 1
            if active and t['readout']:
                np.testing.assert_allclose(t['readout']['weights'],weights().reshape(3,8),atol=1.e-9,rtol=0.)
            inputs[:,1:] = inputs[:,:-1].copy()
            inputs[:,0] = u-issued
            previous,issued = q,u
        counts.append(count)
    return counts


def first_change(history,other):
    for a,b in zip(history,other,strict=True):
        for t,u in zip(a['trace'],b['trace'],strict=True):
            assert t['obs']==u['obs'] and t['encoder']==u['encoder']
            if t['issued']!=u['issued']:
                assert t['readout']['weights']!=u['readout']['weights']
                return dict(seed=a['seed'],step=t['i'])
    return None


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),patch.object(continuous,'dense',dense),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    rows = sim.play.read(run.path(g))
    old = sim.play.read(REF/run.path(g).name)
    for k,b in MATCH.items():
        v = [r for r in rows if r['role']==k]
        last.replay(v)
        other = [r for r in old if r['role']==b]
        assert v[0]['trace']==other[0]['trace']
        assert all(a[f]==s[f] for a,s in zip(v,other,strict=True) for f in
                   ('seed','level','angle','warm','framing','release_z'))
    return (*result[:-1],process_time()-start)


def main():
    start = process_time()
    src = REF/'results.json'
    archive = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             ROOT/'PROTOCOL.md',src,*map(Path,archive['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    histories = {}
    for k in MATCH.values():
        groups[k],waits[k] = archive['groups'][k],archive['waits'][k]
        holds.extend(r for r in archive['holds'] if r['role']==k)
    for g in range(4):
        all_rows = sim.play.read(run.path(g))+sim.play.read(REF/run.path(g).name)
        for k in groups:
            histories[k,g] = [r for r in all_rows if r['role']==k]
    traces = {(k,r['seed']):r for (k,g),rows in histories.items() for r in rows}
    with patch.object(study.panel.run,'LEVEL',(.57,.76)):
        scores = study.summarize(groups,waits,traces)
    for k,s in scores.items():
        s['phases'] = source.phases(groups[k])
        print(k,s['all'])
    contrasts = {}
    for a in ('carry',*ROLES):
        v = matched_compare(a,groups,waits,traces,scores)
        for k,c in v.items():
            c['first_changes'] = [first_change(histories[a,g],histories[k,g]) for g in range(4)]
        contrasts[a] = v
    d.update(statistics=scores,contrasts=contrasts,
             passed={a:{k:all(c['checks'].values()) for k,c in v.items()} for a,v in contrasts.items()})
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
