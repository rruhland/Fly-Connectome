"""CL390. Reissue every public action, recover baseline outcomes, score each setting."""
from pathlib import Path
import numpy as np
from . import motor_dictionary_trials as trials
from .motor_dictionary_trials import ROOT,ROLES,job,fit,digest,_read,_write


def compare(rows,ref):
    launch = np.array([r['launch'] for r in rows])
    group = np.array([r['panel'] for r in rows])
    y = np.array([r['award'] for r in rows],bool)
    baseline = np.array([r['award'][job.learner.ROLES.index('carry')] for r in ref],bool)
    measures = dict(zip(ROLES,y.transpose(1,0,2),strict=True),carry=baseline)
    legal = measures['primary'][:,0]
    return {k:dict(legal=int(v[:,0].sum()),stable=int(v.all(1).sum()),
                   by_panel=[int(v[group==p,0].sum()) for p in range(3)],
                   saved=launch[legal&~v[:,0]].tolist(),lost=launch[~legal&v[:,0]].tolist())
              for k,v in measures.items()}


def assess(groups):
    return not groups[0]['frozen']['lost'] and all(g['primary']['legal']>=20 and
          g['primary']['legal']>max(g[k]['legal'] for k in ('static','carry')) for g in groups[1:]) and all(
          sum(g['primary']['stable']-g[k]['stable'] for g in groups[1:])>0 for k in ('static','carry'))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    player = job.motor.Motor(False)
    files = {Path(__file__),ROOT/'fit.json.gz'}
    groups = []
    cpu = branches = 0
    for slot,sign in enumerate((0,1,-1)):
        def read(path):
            files.add(path)
            d = _read(path)
            assert all(digest(k)==v for k,v in d['pins'].items())
            return d
        data,ref = [read(root/f'case-{slot}.json.gz') for root in (ROOT,job.ROOT)]
        assert tuple(data['roles'])==ROLES and data['sign']==ref['sign']==sign
        cpu += data['cpu']
        maps = dict(trials.matrices(slot),supplied=job.interface(sign))
        for r,v in zip(data['rows'],ref['rows'],strict=True):
            assert all(r[k]==v[k] for k in ('h','launch','panel','n'))
            h = r['h']
            target = job.learner.target(player,arm,h,(-1,1)[r['n']%2])
            for i,name in enumerate(ROLES):
                np.testing.assert_array_equal(r['maps'][i],maps[name])
                u = job.learner.issue(player.limits,np.asarray(h['ref'][:5]),target,maps[name])
                np.testing.assert_array_equal(r['issued'][i],u)
                if name in ('frozen','supplied'):
                    j = job.learner.ROLES.index(name)
                    assert all(r[k][i]==v[k][j] for k in ('issued','award','hit','enc'))
            branches += r['branches']
        groups.append(compare(data['rows'],ref['rows']))
    return dict(groups=groups,cpu=cpu,branches=branches,passed=assess(groups),
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    for k in (*ROLES,'carry'):
        print(k,[(g[k]['legal'],g[k]['stable'],len(g[k]['saved']),len(g[k]['lost'])) for g in r['groups']])
    print(r['cpu'],r['branches'],r['passed'])
