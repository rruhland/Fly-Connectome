"""CL411. Compare learned action effects to zero, unrelated, reversed and constant."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import observed_effect_trials as run,random_credit_score as prior
from .observed_effect_trials import ROOT,ROLES,digest,trial,_read,_write


def assess(groups):
    v = groups['all']
    return (v['learn']['legal']>=v['zero']['legal']+3 and v['learn']['stable']>v['zero']['stable']
        and v['learn']['legal']>max(v[k]['legal'] for k in ('broken','reverse'))
        and all(groups[k]['learn']['legal']>groups[k]['zero']['legal'] for k in ('later_A','later_B')))


def report():
    path = ROOT/'held.json.gz'
    files = {Path(__file__),path,Path(run.__file__),Path(prior.__file__)}
    weights = run.fit(files)
    data = _read(path)
    assert all(digest(k)==v for k,v in data['pins'].items())
    keys,values = (v[::16] for v in trial.fit.load(files)[1:])
    observer = trial.job.motor.Motor(False).observer
    rows = data['rows']
    for r,(i,j,uid,s,h,sign) in zip(rows,trial.inputs(1,files),strict=True):
        assert (r['i'],r['leg'],r['id'])==(i,j,uid)
        query,u = trial.read(observer,(keys,values),h,sign)
        np.testing.assert_array_equal(query,r['query'])
        np.testing.assert_array_equal(run.actions(weights,query,u),r['commands'])
    with patch.object(prior,'ROLES',ROLES):
        groups = dict(all=prior.stats(rows),opening=prior.stats([r for r in rows if not r['leg']]),
            later_A=prior.stats([r for r in rows if r['leg'] and r['i']<8]),
            later_B=prior.stats([r for r in rows if r['leg'] and r['i']>=8]))
    return dict(cpu=data['cpu'],branches=sum(r['branches'] for r in rows),groups=groups,passed=assess(groups),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'held_results.json',d)
    print(d['cpu'],d['branches'],d['passed'],ROLES)
    for k,v in d['groups'].items():
        print(k,[(x['legal'],x['stable'],x['hit'],len(x['saved']),len(x['lost'])) for x in v.values()])
