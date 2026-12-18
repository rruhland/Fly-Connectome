"""CL527. Verify conditional choices on delayed and nominal histories."""
from pathlib import Path
import json
import numpy as np
from . import conditional_drive as job,scatter_score as compare
from .conditional_drive import prior,ROOT,ROLES
from .scatter_score import study,check,delayed


def before_gap(record,n):
    return next((e['step'] for e in record['tape']['events'] if e['kind']=='contact' and e['index']==n+1),
                record['stats']['ticks'])


def build(role):
    return delayed.Deferred(job.transform(role,study.build,None,None))


def report():
    files = {Path(__file__),job.response.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (job,compare,check,check.audit,study,delayed))
    stride = study.snapshot.restore().stride
    rows = []
    cpu = 0.
    for i in range(2):
        old = prior.ROOT/f'frozen-{i}.json.gz'
        files.add(old)
        normal,score = check.audit.load(old)
        model = build('conditional')
        first = None
        for t,((x,q,*_),u) in enumerate(zip(normal['record']['history'],normal['record']['tape']['actions'],strict=True)):
            if not np.array_equal(model.step(x,np.asarray(q)),u[:5]):
                first = t
                break
        row = dict(nominal_change=first,nominal_flights=score[0])
        for role in ('frozen','online','always','conditional'):
            f = ROOT/f'{role}-{i}.json.gz'
            files.add(f)
            data,score = check.audit.load(f)
            assert data['role']==role and [data['release'],data['condition']]==json.loads(json.dumps(job.condition(i)))
            assert all(data[k]==normal[k] for k in ('release','case','rig','profile_sha256'))
            assert dict(normal['condition'][0],delay_steps=3)==data['condition'][0]
            cpu += data['cpu']
            if role=='frozen':
                ref = data
            model = build(role)
            stats = compare.grade(data,score,ref,model.step,stride)
            stats['gap'] = before_gap(data['record'],score[0])
            if role in ('always','conditional'):
                observations = model.motor.__self__.observations
                stats['activation'] = next((t for t,s in observations if s),None)
                stats['n_active'] = sum(bool(s) for _,s in observations)
                r = data['record']
                gate = job.response.trace(np.asarray([v[1] for v in r['history']]),
                    np.asarray(r['tape']['actions']),stride)
                stats["detector"] = gate
                assert gate['first']==stats['activation'] and gate['active']==stats['n_active']
            row[role] = stats
            print(i,role,stats['flights'],stats['gap'],stats['divergence'],stats.get('activation'))
        rows.append(row)
    passed = all(r['nominal_change'] is None and r['conditional']['divergence'] is not None and
        r['conditional']['divergence']<min(r['frozen']['gap'],r['conditional']['gap']) and
        all(r['conditional']['flights']>r[k]['flights'] for k in ROLES[1:]) for r in rows)
    out = dict(rows=rows,passed=passed,cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(passed,cpu)
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
