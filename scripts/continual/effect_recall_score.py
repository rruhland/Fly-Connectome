"""CL397. Reissue and evaluate context recall and forgetting."""
from pathlib import Path
import numpy as np
from . import effect_recall_trials as job,optical_servo_score as timing
from .effect_recall_trials import ROOT,ROLES,_read,_write,digest


def summary(rows):
    awards = np.array([r['award'] for r in rows],bool)
    assert len(awards)>0
    keys = np.array([r['id'] for r in rows])
    def stats(i):
        w = awards[:,i,0]
        def compare(k):
            a = awards[:,ROLES.index(k),0]
            return dict(saved=keys[w&~a].tolist(),lost=keys[~w&a].tolist())
        return dict(n=len(w),legal=int(w.sum()),stable=int(awards[:,i].all(1).sum()),
             hit=sum(r['hit'][i] for r in rows),current=compare('current'),empty=compare('empty'))
    return {k:stats(i) for i,k in enumerate(ROLES)}


def phases(rows):
    z = [r['setting'] for r in rows]
    return dict(ordinary=[r for r in rows if not r['setting']],changed=[r for r in rows if r['setting']],
           revisit=[r for i,r in enumerate(rows) if z[i] and z[i] in z[:i-i%2]],
           first=rows[::2],second=rows[1::2],all=rows)


def assess(panels):
    def beats(x,k):
        return all(p['revisit'][x]['legal']>p['revisit'][k]['legal'] for p in panels)
    def total(k,key='legal'):
        return sum(p['revisit'][k][key] for p in panels)
    passed = (beats('address','current') and beats('address','carry') and
        total('address','stable')>total('current','stable') and
        sum(len(p['ordinary']['address']['empty']['lost']) for p in panels)<=1)
    return dict(passed=passed,weight=passed and total('address')>max(total('uniform'),total('nearest')),
        privileged=beats('label','current'),label_delta=total('label')-total('current'))


def report():
    files = {Path(__file__),Path(timing.__file__),Path(job.__file__)}
    cpu = branches = 0
    panels,ns,ids = [],[],set()
    for slot in (0,1):
        data = job.saved.trial.load(ROOT/f'case-{slot}.json.gz',files)
        cpu += data['cpu']
        body,entries = job.source(slot,files)
        files.add(job.native.motor.BANK)
        limits = np.load(job.native.motor.BANK)['limits']
        study = job.Study(body,limits)
        rows = data['rows']
        for r,(s,key,ref,u,sign,true,expected) in zip(rows,entries,strict=True):
            assert r['id']==key and key not in ids and r['setting']==sign
            ids.add(key)
            enc = np.array(r['enc'])
            issued,maps,w,_ = study.test(ref,u,enc,sign,true)
            np.testing.assert_array_equal(issued,r['issued'])
            np.testing.assert_array_equal(maps,r['maps'])
            np.testing.assert_array_equal(w,r['weights'])
            assert r['award'][0][0]==bool(expected['side'])
            assert all(r['award'][0])==expected['stable']
            branches += r['branches']
            ns.append(r['ns'])
        panels.append({k:summary(v) for k,v in phases(rows).items()})
    assert len(ids)==43
    return dict(panels=panels,decision=assess(panels),branches=branches,cpu=cpu,
         latency=timing.latency(ns),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(ROLES)
    for p in d['panels']:
        for k,g in p.items():
            print(k,g['current']['n'],*[str(v['legal'])+'/'+str(v['stable']) for v in g.values()])
    print(d['decision'],d['cpu'],d['branches'],d['latency'])
