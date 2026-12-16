"""CL374. Regenerate actions and compare with identical native recipients."""
from pathlib import Path
import sys
import numpy as np
from . import tool_control as test,lesson_repeat_score as prior
from .tool_control import trial,ROOT,ROLES,_write,digest


def passes(stats,role):
    return (all(stats['new'][role][k]>max(stats['new'][b][k] for b in ('frozen','scalar'))
                for k in ('legal','stable')) and all(stats[str(i)][role]['net']>=-1 for i in range(4))
            and len(stats['4'][role]['lost'])<=1)


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    files = {Path(__file__),Path(prior.__file__)}
    cpu = branches = 0
    groups = dict(new=[],roll=[])
    for i in range(7):
        group = groups[str(i)] = []
        d = trial.load(ROOT/f'trial-{i}.json.gz',files)
        cpu += d['cpu']
        for r,(idx,s,shot,u,meta) in zip(d['rows'],test.cases(arm,i,files),strict=True):
            assert (r['index'],r['id'],r['target'])==(idx,shot['id'],test.location(i)[1])
            assert (shot['hit'],shot['side'])==(r['original']['hit'],r['original']['side'])
            np.testing.assert_array_equal(np.asarray(r['u'])[r['ix']],u)
            branches += r['branches']
            lookup = {}
            for g,m in zip(r['groups'],meta,strict=True):
                assert all(g[k]==v for k,v in m.items())
                assert g['results']['frozen']==r['original']
                for ix,k in zip(r['ix'],ROLES,strict=True):
                    v = g['results'][k]
                    assert lookup.setdefault(ix,v)==v
                    assert not v['stable'] or v['side']
                    if not g['seen'] and k!='truth':
                        assert v==r['original']
                group.append((r,g))
        assert len(group)==len(set(r['id'] for r,_ in group))==15
        if i!=4:
            groups['new' if i<4 else 'roll'].extend(group)
    stats = {name:{k:prior.compare(rows,k) for k in ROLES} for name,rows in groups.items()}
    return dict(cpu=cpu,branches=branches,stats=stats,passed=passes(stats,'frame'),
                oracle=passes(stats,'truth'),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    for name,s in d['stats'].items():
        print(name,*[(k,v['legal'],v['stable'],len(v['saved']),len(v['lost'])) for k,v in s.items()])
    print(d['cpu'],d['branches'],d['passed'],d['oracle'])
