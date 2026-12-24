"""CL959. Independent bounds and regression audit plus command and collision replay."""
import json
from math import isclose, radians
from pathlib import Path
from time import process_time

import numpy as np

from . import attainable_credit as run
from .attainable_credit import ROOT, ROLES, study, trial, job, prior
from .shaft_transfer_score import compare, score


def verify(g):
    with run.experiment():
        return score.verify(g)


def check_history(data, old, role):
    xx, xy = study.archive()
    reports = []
    changed = False
    for r, base in zip(data, old, strict=True):
        assert r['seed'] == base['seed'] and r['prefix'] == base['prefix']
        first = score.audit.comparison.match(r, base)
        tr = r['trace']
        clipped, updates, labels = 0, 0, 0
        for i, t in enumerate(tr):
            term = t['steering']
            c = xy/xx
            assert isclose(term['coefficient'], c, abs_tol=1.e-10)
            if t['i'] == first:
                assert changed
            m = term['lesson']
            if not m:
                continue
            labels += 1
            src = tr[m['source']]
            v = src['obs']['shaft']
            assert m['source']+1 < i and m['position'] == v['y']
            assert m['previous'] == src['steering']['coefficient']
            x = v['y']
            rise = next(s['effect']['cue']['rise'] for s in tr[m['source']+1:i] if
                        s['effect']['cue'] and s['effect']['n']==m['flight'])
            target = m['previous']*x+m['residual']*trial.G/(2*rise*m['gain'])
            assert isclose(target, m['raw'], abs_tol=1.e-10)
            requested = (v['vy']+target)/run.JUMP
            limit = radians(4)
            boundary = float(np.clip(requested, -limit, limit))*run.JUMP-v['vy']
            hit = abs(requested)>limit
            predicted = (v['vy']+c*x)/run.JUMP
            satisfied = hit and np.sign(requested)*predicted >= limit
            use = role == 'broad' or not satisfied
            assert isclose(m['target'], boundary, abs_tol=1.e-10)
            assert m['clipped'] == hit and m['used'] == use
            clipped += hit
            changed |= hit
            if use:
                xx += x*x
                xy += boundary*x
                updates += 1
            assert isclose(xy/xx, m['coefficient'], abs_tol=1.e-10)
        reports.append(dict(seed=r['seed'], first=first, labels=labels, clipped=clipped,
                            updates=updates, initial=tr[0]['steering']['coefficient'], last=xy/xx))
    return reports


def grade(groups, waits, holds):
    result = score.audit.comparison.grade(groups, waits, holds, target='broad')
    s = result['scores']
    contrasts, passed = {}, {}
    for k in ROLES:
        effects = {ref:compare(groups, s, result['motion'], waits, k, ref) for ref in ('carry', 'reset')}
        contrasts[k] = effects
        passed[k] = all(e['passed'] for e in effects.values()) and s[k]['all_active'] >= s['locked']['all_active']
    subsets = {}
    for k, rows in groups.items():
        subsets[k] = dict(selected=sum(next(r['active'] for r in rows if r['seed']==95714)),
                          low=sum(sum(r['active']) for r in rows if r['level']==.74),
                          rooms=[sum(sum(r['active']) for r in rows if r['group']==g) for g in range(4)])
    result.update(contrasts=contrasts, passed=passed, subsets=subsets)
    return result


def main():
    start = process_time()
    digest = score.base.digest
    archive = study.ROOT/'results.json'
    files = {Path(__file__), Path(run.__file__), Path(trial.__file__), Path(study.__file__),
             Path(job.__file__), Path(score.__file__), ROOT/'PROTOCOL.md', archive, study.CAL, prior.STATE,
             Path('scripts/continual/shaft_transfer_score.py'), Path('scripts/continual/flight_error.py')}
    old = json.loads(archive.read_text())
    assert all(digest(p)==v for p, v in old['pins'].items())
    reports = {k: [] for k in ROLES}
    for g in range(4):
        a, b = [p/f'part-{g}.json.gz' for p in (study.ROOT, ROOT)]
        files.update([a, b])
        before = [r for r in job.sim.play.read(a) if r['role'] == 'broad']
        batch = job.sim.play.read(b)
        for k in ROLES:
            reports[k].extend(check_history([r for r in batch if r['role']==k], before, k))
    groups, waits, holds, cpu = score.base.collect(ROLES, verify, job.room.ROOMS)
    for k in study.ROLES:
        name = 'carry' if k=='broad' else k
        for d, field in ((groups,'groups'), (waits,'waits')):
            d[name] = [dict(r, role=name) for r in old[field][k]]
        holds.extend(dict(r, role=name) for r in old['holds'] if r['role']==k)
    result = grade(groups, waits, holds)
    result.update(groups=groups, waits=waits, holds=holds, reports=reports, cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')
    print(result['passed'], result['cpu'])
    for k, s in result['scores'].items():
        print(k, s['all_active'], s['target_hits'], s['pair'], s['triple'], s['median_run'], result['subsets'][k])


if __name__ == '__main__':
    main()
