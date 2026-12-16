"""CL383. Regenerate practice assignments and all commands on disjoint openings."""
from pathlib import Path
import sys
import numpy as np
from . import earned_vote_trials as job
from .earned_vote_trials import ROOT,trial,FOLDERS,SEEDS,ROLES,digest,_write


def stats(rows):
    def summary(role):
        def wins(k):
            return np.asarray([bool(r['results'][k]['side']) for r in rows])
        outcome = [r['results'][role] for r in rows]
        legal = wins(role)
        def contrast(k):
            v = wins(k)
            return dict(saved=[r['id'] for r,w in zip(rows,legal&~v) if w],
                        lost=[r['id'] for r,w in zip(rows,~legal&v) if w])
        return dict(hit=sum(r['hit'] for r in outcome),legal=int(legal.sum()),
             stable=sum(r['stable'] for r in outcome),target=sum(v['side']==r['sign'] for r,v in zip(rows,outcome)),
             **{k:contrast(k) for k in ('center','median','imitation')})
    return {k:summary(k) for k in ROLES}


def assess(panels):
    def totals(role,metric):
        return sum(p[role][metric] for p in panels)
    def mean(label,metric):
        return sum(totals(label+str(s),metric) for s in SEEDS)/len(SEEDS)
    data = {k:{m:mean(k,m) for m in ('legal','stable')} for k in ('learn','reverse','wrong')}
    leaders = all(data['learn'][m]>max(totals('median',m),data['reverse'][m],data['wrong'][m])
                  for m in ('legal','stable'))
    replicated = all(sum(p['learn'+str(s)]['legal'] for s in SEEDS)>len(SEEDS)*p['median']['legal']
                     for p in panels)
    better = sum(totals('learn'+str(s),'legal')>totals('median','legal') for s in SEEDS)
    return dict(means=data,replicated=replicated,better=better,passed=leaders and replicated and better>=2)


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body,tt462_streak_witness as witness
    arm = body.Arm()
    files = {Path(__file__),Path(witness.__file__)}
    _,logs,excluded = job.fit(files)
    panels = []
    rows = []
    absent = []
    branches = cpu = 0
    for slot,folder in enumerate(FOLDERS):
        d = trial.load(ROOT/f'trial-{slot}.json.gz',files)
        cpu += d['cpu']
        panel = []
        for r in trial.load(folder/'live-0.json.gz',files)['rows']:
            if r.get('absent'):
                assert witness.update_count(0,witness.native_stats(r['events']))['no_delivery']
                absent.append(r['id'])
        for r,(i,_,src,u,info) in zip(d['rows'],job.cases(arm,slot,files),strict=True):
            branches += r['branches']
            assert (r['index'],r['id'],r['target'])==(i,src['id'],slot)
            assert r['id'] not in excluded
            np.testing.assert_array_equal(np.array(r['u'])[r['ix']],u)
            g, = r['groups']
            assert g['sources']==info[0]['sources']
            assert g['results']['imitation']==r['original']
            assert (src['hit'],src['side'])==(r['original']['hit'],r['original']['side'])
            check = {}
            for k,ix in zip(ROLES,r['ix'],strict=True):
                v = g['results'][k]
                assert check.setdefault(ix,v)==v and (not v['stable'] or v['side'])
            panel.append(dict(id=r['id'],sign=r['sign'],**g))
        panels.append(stats(panel))
        rows.extend(panel)
    assert len(rows)==len({r['id'] for r in rows})==55 and len(absent)==1
    return dict(cpu=cpu,branches=branches,absent=absent,logs=logs,panels=panels,pool=stats(rows),**assess(panels),
               pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    for k,r in d['pool'].items():
        print(k,[p[k]['legal'] for p in d['panels']],r['legal'],r['stable'],r['target'],
              len(r['median']['saved']),len(r['median']['lost']))
    print(d['means'],d['passed'],d['cpu'],d['branches'],d['absent'])
