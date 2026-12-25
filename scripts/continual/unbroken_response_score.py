"""CL1072. Reissue full histories and independently fit the cumulative joint model."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import subprocess
import numpy as np

from . import unbroken_response as run,blade_sessions_score as earlier,camera_carry_score as base
from .unbroken_response import ROOT,ROLES,SCHEDULE,sim,study
from .camera_carry_score import replay,full


def forecast(history,r,model):
    return base.forecast(history,dict(r,role='nearest'),model)


def dense(history,arms):
    """All previous measurement rows form the normal equations for each decision."""
    role = history[0]['role']
    initial = study.body.prior(arms,'cold' if role=='generic' else 'broad')
    precision = np.linalg.inv(initial['P'])
    target = precision@initial['mean']
    eye = np.eye(3)
    last = None
    issued = np.zeros(3)
    x = np.zeros((3,8))
    w = np.array(initial['mean'])
    counts = []
    for r in history:
        if role=='original':
            precision = np.linalg.inv(initial['P'])
            target = precision@initial['mean']
            w = np.array(initial['mean'])
            issued = np.array(r['prefix']['origin'][1:4])
            x.fill(0.)
            last = None
        before = r['warm']+r['idle']+r['prefix']['prep'] if role!='original' else []
        writes = 0
        for i,t in enumerate(before+r['trace']):
            record = study.readout(t)
            u,q = map(np.asarray,(record['u'],record['q']))
            a = (eye[:,:,None]*x[:,None,:]).reshape(3,24)
            if i>=len(before):
                np.testing.assert_allclose(t['pred'],a@w,atol=1.e-9,rtol=0.)
            if last is not None and np.any(x) and (role!='startup' or not r['offer'] and i<len(before)):
                precision = precision+a.T@a
                target = target+a.T@(q-last)
                w = np.linalg.solve(precision,target)
                writes += 1
            if i>=len(before) and t['readout']:
                np.testing.assert_allclose(t['readout']['weights'],w.reshape(3,8),atol=1.e-9,rtol=0.)
            x[:,1:] = x[:,:-1].copy()
            x[:,0] = u-issued
            issued,last = u,q
        counts.append(writes)
    return counts


def verify(g):
    start = process_time()
    arms = json.loads(study.corrected.STATE.read_text())
    read = sim.play.read
    rows = read(run.path(g))
    records,updates = [],{}
    with run.setup():
        for role in ROLES:
            history = [r for r in rows if r['role']==role]
            assert len(history)==9
            updates[role] = dense(history,arms)
            # The matched controllers can already differ at the first active stroke.
            def subset(path):
                return history if path==run.path(g) else read(path)
            with patch.object(sim.play,'read',subset):
                group,_ = replay.verify(g,(role,),forecast)
            for (k,m,h),r in zip(group,history,strict=True):
                assert k==role and m['seed']==r['seed']
                j = r['offer']
                if not j:
                    _,stops = run.source.base.calibration()
                    obs = np.array([r['warm'][i-1]['measured'] for i in stops])
                    np.testing.assert_allclose(r['x']['q'],np.rint(obs/base.start.fit.STEP)*base.start.fit.STEP,
                                               atol=1.e-10)
                else:
                    assert not r['warm'] and not r['x']['q'] and r['x']['views'] is None
                if h is not None:
                    m.update(event=base.event(SCHEDULE[g],j),category=base.prior.category(SCHEDULE[g],j))
                else:
                    assert j==8
                records.append((k,m,h))
    return records,updates,process_time()-start


def compare(groups,traces,waits,holds):
    base.match(groups,traces,ROLES)
    d = base.contrast(groups,waits,holds,ROLES)
    for k,v in d['checks'].items():
        v['preparation'] = len(d['prep']['carry']['flags'])<=len(d['prep'][k]['flags'])
    d['all'] = {k:full.summary(rows) for k,rows in groups.items()}
    d['sessions'] = {k:[full.summary([r for r in rows if r['group']==g]) for g in range(4)]
                     for k,rows in groups.items()}
    d['restored'] = {k:full.summary([r for r in rows if r['offer'] in (6,7)]) for k,rows in groups.items()}
    d['by_event'] = {k:{event:full.summary([r for r in rows if r['event']==event])
                             for event in ('grip','wrist','repeat')} for k,rows in groups.items()}
    return d


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',study.corrected.STATE,run.old.ROOT/'results.json',
             study.ROOT/'results.json',*[run.path(g) for g in range(4)]}
    files.update(Path(m.__file__) for m in (run,run.old,study,earlier,base,replay,base.prior,full,
                                           base.paired,run.play,study.body,study.corrected))
    files.update(map(Path,json.loads((run.old.ROOT/'results.json').read_text())['pins']))
    files.update(map(Path,subprocess.check_output(['node','-e',
        'require("./scripts/continual/unbroken_response.cjs");console.log(Object.keys(require.cache).join("\\n"))'],
        text=True).splitlines()))
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds,traces,updates,starts,cpu = [],{},[],[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,counts,elapsed) in enumerate(pool.map(verify,range(4))):
            updates.append(counts)
            cpu += elapsed
            for k,m,h in records:
                (groups if h is not None else waits)[k].append(m)
                if h is not None:
                    holds.append(h)
            rows = sim.play.read(run.path(g))
            starts.append(earlier.startup(rows))
            traces.update({(r['role'],r['seed']):r for r in rows})
            initial = [r for r in rows if not r['offer']]
            for r in initial[1:]:
                for a,b in zip(initial[0]['trace'],r['trace']):
                    assert a['obs']==b['obs'] and a['encoder']==b['encoder']
                    if a['issued']!=b['issued']:
                        break
            print('Replayed',g,flush=True)
    assert all(len(v)==32 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    d = compare(groups,traces,waits,holds)
    d.update(updates=updates,starts=starts)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['checks'],d['cpu'])
    for c in ('cold','later'):
        print(c,[(k,a['pair'],a['triple'],a['all_active'],a['misses']) for k,a in d['parts'][c]['scores'].items()])


if __name__=='__main__':
    main()
