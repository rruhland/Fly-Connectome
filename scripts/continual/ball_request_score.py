"""CL419. Verify training, actions, paired direction and original request credit."""
from pathlib import Path
import sys
import numpy as np
from . import ball_request_trials as trial
from .ball_request_trials import ROOT,job,skill,digest,_read,_write
from .ball_request import ROLES,SIDES


def score(rows):
    def array(k):
        return np.array([[v[k] for v in r['outcomes']] for r in rows]).reshape(len(rows),len(ROLES),2)
    side,hit,stable = map(array,['side','hit','stable'])
    legal = side!=0
    assert not (stable&~legal).any() and not (legal&~hit).any()
    assert np.array_equal(side[:,1,0],side[:,1,1])
    correct = side==SIDES
    first = np.array([SIDES.index(r['sign']) for r in rows])
    single = correct[np.arange(len(rows)),:,first]
    result = {}
    for i,role in enumerate(ROLES):
        count = lambda a:int(a[:,i].sum())
        result[role] = dict(n=len(rows),hit=count(hit),legal=count(legal),stable=count(stable),
            desired=count(correct),both=count(correct.all(2)),single=count(single),
            saves=count(single&~single[:,1,None]),losses=count(~single&single[:,1,None]),
            by_side=correct[:,i].sum(0).tolist(),stable_desired=count(correct&stable))
    return result


def assess(panels):
    allrows = panels['total']
    def gap(p,k):
        return panels[p]['observed']['desired']-panels[p][k]['desired']
    return (allrows['observed']['both']*10>=allrows['observed']['n'] and gap('total','wins')>=0 and
            all(gap('total',k)>=4 and min(gap(p,k) for p in ('first','second'))>0 for k in ('ignore','shuffled')))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    m = job.motor.Motor(False)
    files = {Path(__file__),Path(trial.__file__)}
    train = trial.train(files,m,body.Arm())
    banks = trial.learn(train)
    blocks,cost = [],0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        assert train==d['training']
        cost += d['cpu']
        _,samples = trial.old.inputs(slot,files)
        for r,(i,j,uid,_,h,sign) in zip(d['rows'],samples,strict=True):
            assert (i,j,uid,sign)==(r['i'],r['leg'],r['id'],r['sign'])
            f = trial.forecast(m,h['x'])
            np.testing.assert_array_equal(f,r['f'])
            u = [skill.command(banks[k],k,f,z,h['ref'],m.limits) for k in ROLES for z in SIDES]
            np.testing.assert_array_equal(u,r['commands'])
            np.testing.assert_array_equal(u[2],u[3])
        blocks.append(d['rows'])
    a,b = blocks[0]+blocks[1],blocks[2]+blocks[3]
    assert (len(a),len(b))==(81,55)
    assert {r['id'] for r in a}.isdisjoint(r['id'] for r in b)
    panels = dict(first=score(a),second=score(b),total=score(a+b))
    return dict(panels=panels,advance=assess(panels),cpu=cost,branches=sum(r['branches'] for r in a+b),
        training={k:len(v[0]) for k,v in banks.items()},
        ms=np.percentile(np.array([r['ns'] for r in a+b])/1.e6,[50,99,100]).tolist(),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k!='pins'})
