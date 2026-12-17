"""CL404. Verify disjointness, causal queries and every direct joint command."""
from pathlib import Path
import numpy as np
from . import motion_attention_trials as run
from .motion_attention_trials import ROOT,ROLES,fit,trial,cuts,job,digest,_read,_write


def stats(rows,stride):
    out = {}
    for i,k in enumerate(ROLES):
        a = [r['outcomes'][i] for r in rows]
        errors = []
        saved,lost = [],[]
        for r,v in zip(rows,a,strict=True):
            b = r['outcomes'][0]
            if bool(b['side'])!=bool(v['side']):
                (saved if v['side'] else lost).append([r['id'],r['leg']])
            if b['hit']:
                t = int(np.ceil(b['tick']))
                du = np.subtract(r['u'][i][:t],r['u'][0][:t])
                errors.append(abs(stride*du.sum(axis=0)).max())
        out[k] = dict(n=len(a),legal=sum(bool(v['side']) for v in a),stable=sum(v['stable'] for v in a),
            hit=sum(v['hit'] for v in a),saved=saved,lost=lost,median=float(np.median(errors)))
    return out


def assess(groups):
    def test(v):
        count = v['affine']['legal']
        return 2*count>=v['teacher']['legal'] and count>max(v[k]['legal'] for k in ('nearest','broken'))
    return all(test(g['later']) for g in groups)


def report():
    files = {Path(__file__),Path(run.__file__)}
    train = fit.load(files)
    m = job.motor.Motor(False)
    groups,times = [],[]
    train_cpu = cpu = branches = 0
    for panel in (0,1):
        rows = []
        for slot in (2*panel,2*panel+1):
            train_cpu += _read(ROOT/f'train-{slot}.json')['cpu']
            path = ROOT/f'case-{slot}.json.gz'
            files.add(path)
            d = _read(path)
            assert all(digest(k)==v for k,v in d['pins'].items())
            cpu += d['cpu']
            for r,(_,p,t,j,req,h) in zip(d['rows'],cuts.cases(slot,files),strict=True):
                assert (r['id'],r['leg'])==(p['card']['id'],j)
                assert r['id'] not in train[0][:,0]
                k = np.r_[trial.forecast(m,h,req),req['sign']]
                np.testing.assert_array_equal(k,r['query'])
                u,_ = run.issue(train,k)
                np.testing.assert_array_equal(u,r['u'][1:])
                job.check(p,j,r['outcomes'][0])
                times.append(r['ns'])
                branches += r['branches']
                rows.append(r)
        assert len(rows)==(81,70)[panel]
        groups.append({k:stats(v,m.limits[0,:5]) for k,v in
           [('opening',[r for r in rows if not r['leg']]),('later',[r for r in rows if r['leg']]),('all',rows)]})
    return dict(groups=groups,passed=assess(groups),train_cpu=train_cpu,cpu=cpu,branches=branches,
         ns=np.percentile(times,[50,99,100]).tolist(),
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(ROLES)
    for g in d.pop('groups'):
        for k,v in g.items():
            print(k,[(r['legal'],r['stable'],r['hit'],round(r['median'],3)) for r in v.values()])
    d.pop('pins')
    print(d)
