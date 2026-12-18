"""CL543. Reissue controls, compare qualified flights, distinguish write and motion."""
import json
from pathlib import Path
import numpy as np
from . import split_transfer as run, table_reflex_score as grader, motion_margin as margin
from .split_transfer import ROOT, ROLES, job, split, prior
from .table_reflex_score import check, study, compare


def readings(data):
    # Only t=0 and the subsequent wrist captures enter the controller.
    unit = study.interface.pulses.PERIOD
    return [dict(ns=job.clock(t), counts=(np.rint(np.asarray(r[1])/unit).astype(int)%4096).tolist())
            for t, r in enumerate(data['record']['history']) if t == 0 or t%2]


def report():
    from . import achieved_drop as base
    files = {Path(m.__file__) for m in (run, grader, margin, job, split, prior, check,
                check.audit, study, compare, base, grader.verify, study.interface)}
    files.update([Path(__file__), split.DATA])
    with np.load(split.DATA) as z:
        factor, _ = base.response.learn(z)
    rows, cpu = [], 0.
    for i, slot in enumerate((0,1,4,5)):
        fixed = prior.ROOT/f'hold-{slot}.json.gz'
        files.add(fixed)
        still, stationary = check.audit.load(fixed)
        row = dict(stationary=dict(flights=stationary[0]))
        for role in ('split','online',*ROLES):
            module = {'split':split, 'online':job}.get(role,run)
            path = module.ROOT/f'{role}-{slot}.json.gz'
            files.add(path)
            data, score = check.audit.load(path)
            assert data['role'] == role
            assert all(data[k] == still[k] for k in ('release','condition','rig','profile_sha256','case'))
            assert [data['release'],data['condition']] == json.loads(json.dumps(prior.condition(i)))
            if role == 'split':
                ref = data
            check.audit.inputs(ref, data)
            if module is run:
                cpu += data['cpu']
            def transform(k, make, *_):
                return (prior if module is job else module).transform(k, make, base, factor)
            details = grader.diagnostic(data, score, role, transform)
            details.update(grader.verify.contrast(data,ref))
            a, b = readings(data), readings(still)
            n = min(len(a), len(b))
            details['timing'] = margin.timing(a[:n],b[:n],job.clock(details['motion']),
                                               int(details['first_contact_s']*1e9))
            row[role] = details
        print(i, [(k, v['flights'], v.get('timing', {}).get('lead_ns'),v.get('action')) for k,v in row.items()])
        rows.append(row)
    timely = all(r['split']['timing']['detected'] for r in rows)
    contrasts = {}
    for role in ('online','stationary',*ROLES):
        d = compare.contrast(rows, 'split', role)
        d['halves'] = [sum(d['deltas'][:2]), sum(d['deltas'][2:])]
        d['passed'] = bool(timely and min(d['halves']) > 0 and d['without_best'] > 0)
        contrasts[role] = d
    print(cpu, contrasts)
    out = dict(rows=rows, contrasts=contrasts, timely=timely, cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(out, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    report()
