"""CL382. Evaluate support of alternative demonstrations and direct aggregation."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from . import motor_neighborhood as test,local_effects_score as prior
from .motor_neighborhood import ROOT,ROLES,center,job,_read,_write,digest


def compare(rows):
    scores = {k:prior.stats(rows,j) for j,k in enumerate(ROLES)}
    base = scores['center']
    faults = []
    seen = defaultdict(set)
    for r in rows:
        for src in r['sources']:
            seen[src].add(r['id'])
        if not r['outcomes'][0]['side']:
            faults.append(dict(key=[r['panel'],r['id'],r['leg']],miss=not r['outcomes'][0]['hit'],
                      legal=[i for i,v in enumerate(r['outcomes'][:5]) if v['side']],
                      stable=[i for i,v in enumerate(r['outcomes'][:5]) if v['stable']]))
    for j,v in enumerate(scores.values()):
        del v['short']
        v['passes'] = (v['stable']>=base['stable']+3 and v['displaced']<=2 and
                       all(x>y for x,y in zip(v['groups'],base['groups'],strict=True)))
        for name,opening in [('opening',True),('later',False)]:
            part = [r for r in rows if (r['leg']==0)==opening]
            gain = [([bool(x['side']) for x in r['outcomes']],r['outcomes'][j]['stable']) for r in part]
            v[name] = dict(n=len(part),legal=sum(b[j] for b,s in gain),stable=sum(s for b,s in gain),
                displaced=sum(b[0] and not b[j] for b,s in gain),saved=sum(b[j] and not b[0] for b,s in gain),
                stable_saved=sum(s and not b[0] for b,s in gain))
    counts = [sum(bool(r['stable']) and r['key'][0]==i for r in faults) for i in range(2)]
    repeat = sum(len(v)>1 for v in seen.values())
    return dict(scores=scores,faults=faults,stable=counts,used=len(seen),repeated=repeat,
                learn=sum(counts)>=8 and min(counts)>=2 and repeat>0)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(test.__file__),Path(prior.__file__)}
    player,arm,shift = job.motor.Motor(False),body.Arm(),job.load_shift()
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
            ids,goals = test.requests(player,arm,shift,h,req)
            u = test.commands(player,h,(ids,goals))
            np.testing.assert_array_equal(u,r['u'])
            np.testing.assert_array_equal(u[0],base['u'][-1])
            assert r['outcomes'][0]==base['outcomes'][-1]
            assert r['outcomes'][-1]==r['outcomes'][test.representative(goals)]
            sources = player.params['source'][ids].tolist()
            assert len(set(sources))==5
            branches += r['branches']
            rows.append(dict(id=r['id'],leg=j,sign=r['sign'],panel=slot//2,ids=ids,sources=sources,
                            representative=test.representative(goals),outcomes=r['outcomes'],short=False))
    assert len(rows)==70
    return dict(**compare(rows),rows=rows,cpu=cpu,branches=branches,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    for k,v in d['scores'].items():
        print(k,v['hit'],v['legal'],v['groups'],v['stable'],v['saved'],v['displaced'],v['passes'])
    print(d['learn'],d['stable'],d['used'],d['repeated'],d['cpu'],d['branches'])
