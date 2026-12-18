"""Verify direct table response and surface separation on masked encoder streams."""
from pathlib import Path
import json
import sys
import numpy as np
from . import table_reflex as reflex, surface_loss as split, wrist_exchange_score as verify
from .wrist_exchange_score import check, study, job, prior, compare


def diagnostic(data, score, role, transform):
    result = verify.reissue(data, score, role, transform)
    r = data['record']
    u = np.array(r['tape']['actions'])[::2, :5]*study.snapshot.restore().stride
    limit = study.interface.STEPS*study.interface.pulses.PERIOD
    counts = np.sum(abs(u) > limit-1e-9, axis=1)
    contacts = [v for v in r['tape']['events'] if v['kind'] == 'contact']
    rise = next((e['rise'] for e in r['tape']['events'] if e['kind'] == 'bounce'), None)
    drift = (1000*np.linalg.norm(np.subtract(contacts[1]['ball'][:2], r['tape']['events'][0]['ball'][:2]))
             if len(contacts) >= 2 else 250.)
    result.update(second_mm=float(drift), first_rise=rise, count_cap=int(counts.sum()),
                  first_writes=counts[5:7].tolist(), seconds=r['stats']['ticks']/60)
    return result


def audit_fit(module):
    with np.load(reflex.DATA) as z:
        models = {k:module.fit(z, k).ravel().tolist() for k in module.ROLES}
        groups = {}
        for group in range(5):
            _, _, x, n, d = reflex.rows(z, [group], True)
            a, b = split.relative(z, [group])
            groups[group] = dict(n=len(x), raw=reflex.fit(z, 'wins', [group]).ravel().tolist(),
                response=split.loss(a, b), errors={k:float(np.mean(abs(n-beta*x)))
                for k, (_, beta) in models.items()}, zero=float(np.mean(abs(n))))
    return dict(models=models, groups=groups)


def report(module, cases=reflex.PILOT):
    root = module.ROOT
    key = module.ROLES[0]
    files = {Path(__file__), reflex.DATA}
    files.update(Path(m.__file__) for m in (reflex, split, verify, job, check, check.audit,
                 prior, compare, study, study.snapshot, study.interface))
    rows = []
    cpu = 0.
    for i in cases:
        slot = i//2*4+i%2
        path = job.ROOT/f'online-{slot}.json.gz'
        hold = prior.ROOT/f'hold-{slot}.json.gz'
        files.update((path, hold))
        ref, recorded = check.audit.load(path)
        fixed, stationary = check.audit.load(hold)
        row = dict(slot=i, stationary=stationary[0], reciprocal=recorded[0])
        for role in module.ROLES:
            path = root/f'{role}-{slot}.json.gz'
            files.add(path)
            data, score = check.audit.load(path)
            assert data['role'] == role
            assert all(ref[k] == data[k] == fixed[k] for k in ('release','condition','rig','profile_sha256','case'))
            assert [data['release'],data['condition']] == json.loads(json.dumps(prior.condition(i)))
            check.audit.inputs(ref, data)
            cpu += data['cpu']
            result = diagnostic(data, score, role, module.transform)
            result.update(verify.contrast(data,ref))
            row[role] = result
            print(i, role, *(result[k] for k in ('flights','second_mm','seconds','peak','count_cap','first_writes')))
        rows.append(row)
    panel = [r for r in rows if r['slot'] in reflex.PILOT]
    score = sum(r[key]['flights'] for r in panel)
    passed = all(r[key]['flights'] > r['stationary'] for r in panel) and (
              score >= .75*sum(r['reciprocal'] for r in panel))
    if module is reflex:
        passed &= (score > sum(r['shuffle']['flights'] for r in panel) and
                   sum(r[key]['second_mm']-r['shuffle']['second_mm'] for r in panel) < 0)
    contrasts = {k:compare.contrast(rows, key, k) for k in module.ROLES[1:]}
    for d in contrasts.values():
        d["rigs"] = [sum(v for v,r in zip(d["deltas"], rows) if r["slot"]//2 == i) for i in (0,1)]
        del d["halves"]
    out = dict(cpu=cpu, rows=rows, contrasts=contrasts, screen=passed, fit=audit_fit(module),
        pins={str(p.resolve().relative_to(Path.cwd())):study.snapshot.digest(p) for p in files})
    (root/'results.json').write_text(json.dumps(out, allow_nan=False, indent=2)+'\n')
    print('models', out['fit']['models'], 'screen', passed, 'cpu', cpu)


if __name__ == '__main__':
    report(split if '--split' in sys.argv else reflex, range(4) if '--full' in sys.argv else reflex.PILOT)
