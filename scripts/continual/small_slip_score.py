"""CL485. Reconstruct each write and score small slips without retuning CL479."""
import json
from pathlib import Path
import numpy as np
from .small_slip import ROOT, MOUNTS, job
from . import six_seconds_score as check


def contrast(rows, role):
    pairs = [(r['conditional']['flights'], r[role]['flights']) for r in rows]
    d = [v-u for v,u in pairs]
    guard = all(v>=3 or u<3 for v,u in pairs)
    return dict(gain=sum(d), without_best=sum(d)-max(0,max(d)), guarded=guard)


def report():
    files = {Path(__file__), Path(check.__file__), Path(check.audit.__file__)}
    stride = job.test.snapshot.restore().stride
    rows = []
    cpu = 0.
    for slot, mount in enumerate(MOUNTS):
        last = job.trial.donor(slot//2+1, files)
        row = {}
        for role in job.ROLES:
            path = ROOT/f'{role}-{slot}.json.gz'
            files.add(path)
            d, score = check.audit.load(path)
            cpu += d['cpu']
            assert d['role']==role and d['twist']==np.rad2deg(mount)
            if role=='conditional':
                ref = d
                if slot%2:
                    assert all(d[k]==prev[k] for k in ('release','condition','case','rig','profile_sha256'))
                else:
                    prev = d
                s = d['survey']
                assert s['last']==last
                assert job.combine(last,s['visual'])==(s['pooled'],s['probability'])
                row.update(angle=d['twist'], survey=s,
                           errors={k:abs(s[k]-d['twist']) for k in ('pooled','last','visual')})
            assert all(d[k]==ref[k] for k in ('release','condition','case','rig','survey','profile_sha256'))
            r = d['record']
            step = job.build(role, last, s['visual'])
            for (x,q,*_), u in zip(r['history'], r['tape']['actions'], strict=True):
                issued = step(None if x is None else np.array(x), np.array(q))
                np.testing.assert_array_equal(issued, u[:5])
            first = check.audit.inputs(ref, d)
            row[role] = check.inspect(d, score, stride)
            row[role]['first_changed'] = first if first<min(len(r['history']),len(ref['record']['history'])) else None
        rows.append(row)
        print(slot, [row[k]['flights'] for k in job.ROLES], row['errors'], row['conditional']['peak'])
    gain = {k:contrast(rows,k) for k in job.ROLES[1:]}
    error = {k:sum(r['errors'][k] for r in rows) for k in rows[0]['errors']}
    passed = all(gain[k]['gain']>0 for k in ('carry','visual')) and gain['visual']['guarded']
    result = dict(rows=rows, gain=gain, absolute_error=error, passed=passed,
                  precise=error['pooled']<error['visual'], cpu=cpu,
                  pins={str(f.resolve().relative_to(Path.cwd())):job.test.snapshot.digest(f) for f in files})
    print(gain,error,passed,cpu)
    (ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__=='__main__':
    report()
