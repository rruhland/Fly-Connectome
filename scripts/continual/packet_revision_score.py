"""CL424. Recompute the historical revision stream, then check physical results."""
from pathlib import Path
import sys
import numpy as np
from . import packet_revision_trials as trial,motion_span_score as audit
from .packet_revision_trials import ROOT,job,prior,skill,digest,_read,_write
from .packet_revision import ROLES


def metrics(rows):
    d = audit.evaluate(rows,ROLES,{})
    for i,k in enumerate(ROLES):
        d[k]['short'] = sum(bool(r['outcomes'][i]['side']) for r in rows if r['n']<=4)
        d[k]['late'] = sum(bool(r['outcomes'][i]['side']) for r in rows if r['f'][2]-r['later'][2]>.09)
    return d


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
        samples,train,log,fixed = trial.load(slot,files)
        assert d['fixed']==fixed
        for r,(i,j,uid,_,h,sign) in zip(d['rows'],samples,strict=True):
            q,u = prior.prior.read(m.observer,train,h,sign)
            data = log[uid,j]
            assert all(r[k]==v for k,v in data.items())
            actions = skill.commands(train,q,u,data,h['ref'],m.limits)
            np.testing.assert_array_equal(actions,r['commands'])
            assert np.all(actions[:,:4]==actions[0,:4])
        blocks.append(d['rows'])
    a,b = blocks[0]+blocks[1],blocks[2]+blocks[3]
    assert (len(a),len(b))==(81,55)
    panels = dict(A=metrics(a),B=metrics(b),total=metrics(a+b))
    v = panels['total']
    def revision(k):
        return (v[k]['legal']>=v['original']['legal']+4 and v[k]['stable']>=v['original']['stable']+3 and
                all(g[k]['legal']>=g['original']['legal'] for g in panels.values()))
    within = {k:revision(k) for k in ROLES}
    passed = within['online'] and v['online']['legal']>v['frozen']['legal'] and all(
        v['online'][m]>v[k][m] for k in ('fixed','fresh','last') for m in ('legal','stable'))
    return dict(panels=panels,within=within,advance=passed,cpu=cost,branches=sum(r['branches'] for r in a+b),
        short=sum(r['n']<=4 for r in a+b),late=sum(r['f'][2]-r['later'][2]>.09 for r in a+b),
        ms=np.percentile(np.array([r['ns'] for r in a+b])/1.e6,[50,99,100]).tolist(),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['panels']['total'].items():
        print(k,v['hit'],v['legal'],v['stable'],v['short'],v['late'],len(v['saves']),len(v['displaced']))
    print({k:v for k,v in d.items() if k not in ('panels','pins')})
