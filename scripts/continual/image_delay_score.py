"""CL425. Pricing information about sensor delay, without estimating it."""
from pathlib import Path
import sys
import numpy as np
from . import image_delay_trials as trial,motion_tempo_trials as original
from .image_delay_trials import ROOT,job,prior,skill,digest,_read,_write
from .image_delay import AGES,ROLES


def score(rows):
    def matrix(k):
        return np.array([[v[k] for v in r['outcomes']] for r in rows]).reshape(-1,3,3)
    hit,legal,stable = matrix('hit'),matrix('side')!=0,matrix('stable')
    assert not (stable&~legal).any() and not (legal&~hit).any()
    result = {}
    for k,a in [('hit',hit),('legal',legal),('stable',stable)]:
        grid = a.sum(0)
        result[k] = dict(grid=grid.tolist(),known=int(grid.trace()),best=int(grid.sum(0).max()),
                         margin=int(grid.trace()-grid.sum(0).max()))
    saves = np.diagonal(legal,axis1=1,axis2=2)&~legal[:,:,0]
    losses = ~np.diagonal(legal,axis1=1,axis2=2)&legal[:,:,0]
    return dict(**result,saves=saves.sum(0).tolist(),losses=losses.sum(0).tolist())


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(trial.__file__),Path(original.__file__)}
    m = job.motor.Motor(False)
    blocks,cost = [],0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        orig = original.ROOT/path.name
        files.update([path,orig])
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cost += d['cpu']
        samples,train = trial.load(slot,files)
        for r,(i,j,uid,_,h,sign),ref in zip(d['rows'],samples,_read(orig)['rows'],strict=True):
            assert (i,j,uid)==(r['i'],r['leg'],r['id'])==(ref['i'],ref['leg'],ref['id'])
            q,u = prior.read(m.observer,train,h,sign)
            a = skill.commands(q,u,h['ref'],m.limits)
            np.testing.assert_array_equal(q,r['q'])
            np.testing.assert_array_equal(a,r['commands'])
            np.testing.assert_array_equal(a[0],ref['commands'][0])
            assert r['outcomes'][0]==ref['outcomes'][0]
            for n,delay in enumerate(AGES):
                v = a[n*3:n*3+3]
                assert not np.any(v[:,:delay])
                np.testing.assert_array_equal(v[:,delay:],a[:3,:len(u)-delay])
        blocks.append(d['rows'])
    a,b = blocks[0]+blocks[1],blocks[2]+blocks[3]
    assert (len(a),len(b))==(81,55)
    panels = dict(A=score(a),B=score(b),total=score(a+b))
    passed = all(panels['total'][k]['margin']>=10 for k in ('legal','stable')) and all(
        sum(p['saves'])>sum(p['losses']) for p in (panels['A'],panels['B']))
    return dict(panels=panels,advance=passed,cpu=cost,branches=sum(r['branches'] for r in a+b),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k!='pins'})
