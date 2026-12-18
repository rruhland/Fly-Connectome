"""CL439. Verify the query change and every issued command."""
from pathlib import Path
import sys
import numpy as np
from . import intercept_trials as trial,motion_span_score as audit
from .intercept_trials import ROOT,job,prior,skill,digest,_read,_write
from .intercept import ROLES


def assess(panels):
    def gain(p,k):
        return p['earlier'][k]-p['original'][k]
    a = panels['total']
    return dict(promote=all(gain(panels[p],k)>0 for p in ('A','B') for k in ('legal','stable'))
                         and gain(a,'legal')>=4 and a['earlier']['legal']>a['time']['legal'],
                authority=len(a['any']['rescues'])>=4)


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(trial.__file__),Path(audit.__file__)}
    m = job.motor.Motor(False)
    blocks,cost = [],0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cost += d['cpu']
        samples,train = trial.load(slot,files)
        for r,(i,j,uid,_,h,sign) in zip(d['rows'],samples,strict=True):
            assert (i,j,uid)==(r['i'],r['leg'],r['id'])
            q,u = prior.read(m.observer,train,h,sign)
            np.testing.assert_array_equal(q,r['q'])
            np.testing.assert_array_equal(skill.read(train,q,h['ref'],m.limits),r['commands'])
        blocks.append(d['rows'])
    a,b = blocks[0]+blocks[1],blocks[2]+blocks[3]
    assert (len(a),len(b))==(81,55)
    assert {r['id'] for r in a}.isdisjoint(r['id'] for r in b)
    groups = dict(any=list(range(5)))
    panels = {k:audit.evaluate(rows,ROLES,groups) for k,rows in [('A',a),('B',b),('total',a+b)]}
    return dict(panels=panels,decision=assess(panels),cpu=cost,branches=sum(r['branches'] for r in a+b),
        ms=np.percentile(np.array([r['ns'] for r in a+b])/1.e6,[50,99,100]).tolist(),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['panels']['total'].items():
        print(k,v['hit'],v['legal'],v['stable'],*[len(v[m]) for m in ('saves','displaced','rescues','large_rescues')])
    print(d['decision'],d['cpu'],d['branches'],d['ms'])
