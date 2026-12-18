"""CL504. Check held triangulations and native transfers."""
from pathlib import Path
import json
import numpy as np
from . import unfiltered_field as audit, fall_memory_score as base
from .unfiltered_field import ROOT,trial,field


def forecast_error(records,a):
    # For uniformly spaced observations, linear extrapolation from times
    # -4,-3,-2,-1 to 0 uses weights [-.5,0,.5,1].
    t,z = records[:,0],records[:,3]
    z5 = np.lib.stride_tricks.sliding_window_view(z,5)
    t5 = np.lib.stride_tricks.sliding_window_view(t,5)
    valid = np.isfinite(z5).all(1) & (abs(np.diff(t5)-1/30)<1.e-6).all(1)
    windows = z5[valid]
    coef = np.array([-.5,0.,.5,1.])
    corrected = windows[:,:4]-.5*a*(np.arange(-4,0)/30)**2
    e = np.abs(windows[:,4]-corrected@coef)
    return dict(n=len(e),mm=float(e.mean()*1000),median_mm=float(np.median(e)*1000))


def main():
    files = {Path(m.__file__) for m in (audit,trial,field,base,base.check,base.check.audit)}
    files.update([audit.SOURCE,audit.HELD])
    records = audit.positions(audit.HELD)
    prior = audit.fit()
    tests = {}
    for name,pair in [('raw',prior),('filtered',audit.fit(True))]:
        tests[name] = dict(samples=pair[0].n,parameters=pair[0].parameters.tolist(),
            pooled=pair[1].acceleration,forecast=forecast_error(records,pair[0].acceleration))
    print(tests)
    rows = []
    cpu = 0.
    stride = trial.study.snapshot.restore().stride
    for i in range(4):
        group = {}
        ref = trial.motor.ROOT/f'online-{i}.json.gz' if i<2 else trial.changes.ROOT/f'raw-{i-2}.json.gz'
        for role in ('supplied','cold',*audit.ROLES):
            path = ref if role=='supplied' else (field.ROOT if role=='cold' else ROOT)/f'{role}-{i}.json.gz'
            files.add(path)
            d,score = base.check.audit.load(path)
            if role=='supplied':
                first = d
                step = trial.motor.Deferred(trial.study.build('online',None,None)).step
            else:
                assert role==d['role']
                step,m = field.player(role,prior)
                if role!='cold':
                    cpu += d['cpu']
            assert all(first[k]==d[k] for k in ('case','condition','release','profile_sha256','rig'))
            t = base.check.audit.inputs(first,d)
            r = d['record']
            for (x,q,*_),u in zip(r['history'],r['tape']['actions'],strict=True):
                np.testing.assert_array_equal(step(x,np.asarray(q)),u[:5])
            stats = base.check.inspect(d,score,stride)
            stats['first_change'] = t if t<min(len(r['history']),len(first['record']['history'])) else None
            if role!='supplied':
                stats['final'] = m.acceleration
            group[role] = stats
        print(i,[(k,s['flights'],s['first_change']) for k,s in group.items()])
        rows.append(group)
    comparisons = {b:base.result(rows,'online',b) for b in ('supplied','cold','frozen')}
    print(comparisons,cpu)
    data = dict(tests=tests,rows=rows,contrasts=comparisons,cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):trial.learn.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
