"""CL430. Reissue every rate and compare normal timing with the previous baseline."""
from pathlib import Path
import sys
import numpy as np
from . import anticipatory_trials as trial
from .anticipatory_trials import ROOT,prior,skill,job,digest,_read,_write


def summarize(rows):
    def values(field):
        return np.array([[bool(o[field]) for o in r['outcomes']] for r in rows]).reshape(len(rows),2,-1)
    win,solid,hit = (values(k) for k in ('side','stable','hit'))
    assert not np.any(solid&~win) and not np.any(win&~hit)
    def counts(a):
        return a.sum(0).tolist()
    return dict(n=len(rows),legal=counts(win),stable=counts(solid),contact=counts(hit),
                saved=counts(win&~win[:,:,:1]),lost=counts(~win&win[:,:,:1]),
                vs_online=counts(win&~win[:,:,2:3]),online_saves=counts(~win&win[:,:,2:3]))


def run():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(trial.__file__),Path(prior.__file__)}
    m = job.motor.Motor(False)
    panels,cost,capture,branches = [],0.,0.,0
    for n in range(2):
        panel,old = {},{}
        for k in [2*n,2*n+1]:
            p = ROOT/f'case-{k}.json.gz'
            q = prior.ROOT/p.name
            cut = ROOT/f'cuts-{k}.json'
            files.update([p,q,cut])
            d = _read(p)
            assert all(digest(k)==v for k,v in d['pins'].items())
            cost += d['cpu']
            capture += _read(cut)['cpu']
            for r in d['rows']:
                panel[r['id'],r['leg']] = r
                branches += r['branches']
            for r in _read(q)['rows']:
                old[r['id'],r['leg']] = r
        rows = []
        for r,s,h,train in trial.stream(m,n,files):
            key = r['id'],r['leg']
            observed,before = panel.pop(key),old.pop(key)
            assert all(v==observed[k] for k,v in r.items())
            u = trial.actions(m,r,h,train)
            np.testing.assert_array_equal(u,observed['commands'])
            l = r['lead']
            for i,j in [(0,0),(len(skill.ROLES),8)]:
                assert not u[i,:l].any()
                np.testing.assert_array_equal(u[i,l:l+46],before['commands'][j])
                for field in ('side','hit'):
                    assert observed['outcomes'][i][field]==before['outcomes'][j][field],(key,i,field)
            if not r['leg']:
                np.testing.assert_array_equal(u[1::6],u[3::6])
            rows.append(observed)
        assert not panel and not old
        panels.append(rows)
    allrows = sum(panels,[])
    a,b,total = map(summarize,[*panels,allrows])
    def improves(j):
        return all(p['legal'][1][j]>p['legal'][1][0] for p in [a,b]) and all(
            total[k][1][j]-total[k][1][0]>=8 for k in ('legal','stable'))
    passed = [skill.ROLES[j] for j in range(1,5) if improves(j) and total['legal'][0][j]>=total['legal'][0][0]-3]
    delayed = total['legal'][1]
    writes = 'online' in passed and all(delayed[2]-delayed[j]>=4 for j in (1,3,4)) and all(
        p['legal'][1][2]>p['legal'][1][1] for p in (a,b))
    split = [summarize([r for r in allrows if bool(r['leg'])==j]) for j in (False,True)]
    return dict(A=a,B=b,total=total,split=split,passes=passed,writes=writes,reference=improves(5),
        roles=skill.ROLES,ages=skill.AGES,cpu=cost,capture=capture,branches=branches,
        lead=[r['lead'] for r in allrows],pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = run()
    _write(ROOT/'results.json',d)
    for k in ('A','B','total'):
        print(k,d[k])
    print(d['passes'],d['writes'],d['reference'],d['cpu'],d['branches'])
