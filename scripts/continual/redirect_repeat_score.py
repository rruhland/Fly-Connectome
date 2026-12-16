"""CL306. Reconstruct all movements then test the prospectively selected teacher."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import redirect_repeat as job,steering_time_score as pilot
from .redirect_repeat import ROOT,ROLES,ACTIVE,base,policy,drop,m,digest,_read,_write


def gates(total,panels):
    ref = total['original']
    passes = [k for k,v in total.items() if v['legal']>=.90*ref['legal'] and
              v['target']>=ref['target']+19 and v['stable']>=ref['stable']+14 and
              all(g[k]['target']>g['original']['target'] for g in panels)]
    early,learned = [],[]
    for goal in (*policy.GOALS,'twist'):
        a,b = [total[t+'_'+goal] for t in ('early','late')]
        if a['legal']>=b['legal'] and a['target']>=b['target']+14:
            early.append(goal)
    for t in ('early','late'):
        a,b = t+'_learned',t+'_gravity'
        diff = [p[a]['target']-p[b]['target'] for p in panels]
        if min(diff)>=0 and sum(v>0 for v in diff)>=2 and sum(diff)>=10 and total[a]['legal']>=total[b]['legal']:
            learned.append(t)
    return dict(primary='late_gravity' in passes,passed=passes,earlier=early,learning=learned)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    model = ROOT/'model.json'
    files = {model,Path(__file__),Path(pilot.__file__)}
    param = _read(model)
    assert all(digest(k)==v for k,v in param['pins'].items())
    coef = np.array(param['coef'])
    cpu = param['cpu']
    player,arm = base.motor.Motor(False),body.Arm()
    rows = []
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        data = _read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        archive = _read(m.ROOT/f'case-{slot}.json.gz')
        exclude = set(r['launch'] for r in archive['rows'])
        new = {r['launch'] for r in data['rows']}
        assert len(new)==len(data['rows'])==28 and new==set(param['excluded'])-exclude
        offset = drop.learn(arm,slot)[0]['all']
        for r in data['rows']:
            moves,start = job.moves(arm,player,r['h'],offset,coef)
            assert start==r['start']
            for trial,(_,k,s),u in zip(r['trials'],ACTIVE,moves,strict=True):
                assert (trial['key'],trial['sign'])==(k,s)
                np.testing.assert_array_equal(trial['u'],u)
            rows.append(r)
    with patch.object(policy,'ROLES',ROLES):
        total = pilot.summary(rows)
        panels = [pilot.summary([r for r in rows if r['panel']==p]) for p in range(3)]
    by_side = {k:[sum(t['sides'][0]==s for r in rows for t in r['trials'] if t['key']==k and t['sign']==s)
                 for s in (-1,1)] for k in ROLES}
    return dict(stats=total,panels=panels,criteria=gates(total,panels),cpu=cpu,sides=by_side,
         branches=sum(r['branches'] for r in rows),
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['branches'],r['criteria'])
    for k,v in r['stats'].items():
        print(k,*v.values(),[p[k]['target'] for p in r['panels']],r['sides'][k])
