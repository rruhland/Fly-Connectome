"""CL380. Audit matched returns and separate hindsight availability."""
from pathlib import Path
import numpy as np
from . import aim_freedom as test,local_effects_score as prior
from .aim_freedom import ROOT,ROLES,job,center,digest,_write,_read


def compare(rows,roles):
    scores = {k:prior.stats(rows,j) for j,k in enumerate(roles)}
    base = scores[roles[0]]
    for v in scores.values():
        v['passes'] = (all(a>b for a,b in zip(v['groups'],base['groups'],strict=True))
            and v['stable']>=base['stable']+3 and v['displaced']<=2)
    opportunities = []
    for r in rows:
        if r['outcomes'][0]['side']:
            continue
        stable = [k for k,v in zip(roles,r['outcomes'],strict=True) if v['stable']]
        if stable:
            opportunities.append(dict(key=[r['panel'],r['id'],r['leg']],roles=stable))
    count = [sum(r['key'][0]==i for r in opportunities) for i in (0,1)]
    return dict(scores=scores,opportunities=opportunities,count=count,learn=sum(count)>=6 and min(count)>=2)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(prior.__file__),Path(test.__file__)}
    a,arm,shift = job.motor.Motor(False),body.Arm(),job.load_shift()
    cpu = branches = 0
    rows = []
    for slot in range(4):
        def load(folder):
            path = folder/f'case-{slot}.json.gz'
            files.add(path)
            d = _read(path)
            assert all(digest(k)==v for k,v in d['pins'].items())
            return d
        d,b = load(ROOT),load(center.ROOT)
        cpu += d['cpu']
        for r,base,(s,p,t,j,req,h) in zip(d['rows'],b['rows'],job.source.cases(slot,files),strict=True):
            assert (r['id'],r['leg'],r['sign'])==(p['card']['id'],j,req['sign'])
            u = test.commands(a,h,test.requests(a,arm,shift,h,req))
            np.testing.assert_array_equal(u,r['u'])
            for idx,original in ((0,0),(1,-1)):
                np.testing.assert_array_equal(u[idx],base['u'][original])
                assert r['outcomes'][idx]==base['outcomes'][original]
            k = ROLES.index(str(r['sign']*.32))
            np.testing.assert_array_equal(u[1],u[k])
            assert r['outcomes'][1]==r['outcomes'][k]
            branches += r['branches']
            # Use center for all comparisons. Retain the pre-center replay in the raw file.
            rows.append(dict(id=r['id'],leg=j,sign=r['sign'],panel=slot//2,
                             outcomes=r['outcomes'][1:],short=False))
    assert len(rows)==70
    # This panel does not label short shots. Omit that field from the legacy comparison.
    output = compare(rows,ROLES[1:])
    for v in output['scores'].values():
        del v['short']
    return dict(**output,cpu=cpu,branches=branches,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['scores'].items():
        print(k,v['hit'],v['legal'],v['groups'],v['stable'],v['target'],v['saved'],v['displaced'],v['passes'])
    print(d['count'],d['learn'],d['branches'],d['cpu'])
