"""CL517. Check all movements, exposure times and paired advantages."""
import json
from pathlib import Path
import numpy as np
from . import scatter_score as compare, clock_transfer as job
from .clock_transfer import ROOT,ROLES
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
    for i,slot in enumerate((0,1,4,5)):
        row = {}
        for role in ROLES:
            path = ROOT/f'{role}-{slot}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert d['role']==role and [d['release'],d['condition']]==json.loads(json.dumps(job.condition(i)))
            cpu += d['cpu']
            if role=='online':
                ref = d
            step = delayed.Deferred(job.transform(role,study.build,base,factor)).step
            row[role] = compare.grade(d,score,ref,step,stride)
        rows.append(row)
        print(i,[(r,v['flights'],v['divergence'],v['motion'],v['censored']) for r,v in row.items()])
    contrasts = {}
    for k in ROLES[1:]:
        d = compare.contrast(rows,'online',k)
        d['halves'] = [sum(d['deltas'][:2]),sum(d['deltas'][2:])]
        d['pass'] = min(d['halves'])>0 and d['without_best']>0
        contrasts[k] = d
    passed = all(r['online']['before_contact'] and r['online']['flights']>=3 for r in rows) and all(
        contrasts[k]['pass'] for k in ('internal','hold'))
    print(contrasts,passed,cpu)
    out = dict(rows=rows,contrasts=contrasts,advance=passed,cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
