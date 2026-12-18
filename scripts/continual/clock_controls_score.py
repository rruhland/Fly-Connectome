"""CL521. Reissue all five arms, verify the two release classes separately."""
import json
from pathlib import Path
import numpy as np
from . import scatter_score as compare,clock_controls as job
from .clock_controls import ROOT,ROLES
from .scatter_score import study,check,delayed


def report():
    from . import achieved_drop as base
    files = {Path(__file__)}
    files.update(Path(m.__file__) for m in (compare,job,check,check.audit,base,study,delayed))
    stride = study.snapshot.restore().stride
    with np.load(base.optical.DATA) as z:
        factor,_ = base.response.learn(z)
    cpu = 0.
    rows = []
    for slot in (0,4,3,7):
        row = {}
        for role in ROLES:
            path = ROOT/f'{role}-{slot}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert d['role']==role and [d['release'],d['condition']]==json.loads(json.dumps(job.condition(slot)))
            cpu += d['cpu']
            if role=='online':
                ref = d
                source = job.scatter.delayed.ROOT if slot%4==0 else job.scatter.ROOT
                f = source/f'online-{slot//4 if slot%4==0 else slot}.json.gz'
                files.add(f)
                prior = check.audit.load(f)[0]
                assert all(prior[k]==d[k] for k in ('rig','condition','profile_sha256','release'))
                check.audit.inputs(prior,d)
            step = delayed.Deferred(job.transform(role,study.build,base,factor)).step
            row[role] = compare.grade(d,score,ref,step,stride)
        rows.append(row)
        print(slot,[(r,v['flights'],v['censored'],v['collider']) for r,v in row.items()])
    passed = all(r['online']['before_contact'] and r['online']['flights']>=3 and
                 r['online']['flights']>r['hold']['flights'] for r in rows[:2])
    print(passed,cpu)
    out = dict(rows=rows,center=passed,cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
