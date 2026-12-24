"""CL956. Reconstruct the policy fit and verify actual movement and flights."""
import json
from math import isclose, radians
from pathlib import Path
from time import process_time

import numpy as np

from . import shaft_learning as trial
from .shaft_learning import ROOT, ROLES, prior, job, G, FLIGHT
from .body_recheck import score


def validate(r, reference):
    change = score.audit.comparison.match(r, reference)
    tr, role = r['trace'], r['role']
    steps, xx, xy = [], [], []
    static = role == 'center'
    q = np.array([sum(t['encoder'])-sum(r['prefix']['origin'][1:4]) for t in tr])
    for j, t in enumerate(tr):
        c = 1/(2*FLIGHT) if static else sum(xy)/(.038**2+sum(xx))
        assert isclose(t['steering']['coefficient'], c, abs_tol=1.e-10)
        label = t['steering']['lesson']
        if label is None:
            continue
        assert not static
        n, i = label['flight'], label['source']
        assert i+1 < j and t['effect']['n'] == n+1
        def samples(f):
            return [s['obs']['shaft']['vy'] for s in tr[:j+1] if s['effect']['n'] == f and
                    s['started'] and not s['stopped'] and s['obs']['shaft'] and not s['effect']['cue']]
        assert len(samples(n+1)) == 3
        rise = next(s['effect']['cue']['rise'] for s in tr[i+1:j] if
                    s['effect']['n'] == n and s['effect']['cue'])
        read = tr[i]['readout']
        pitch = float(np.interp(i+read['h'], np.arange(len(tr)), q))
        assert 0 < read['h'] <= 1 and isclose(pitch, label['measured'], abs_tol=1.e-10)
        dv = 2*rise*radians(read['aim'] if role == 'requested' else pitch)
        target = np.mean(samples(n+1))-np.mean(samples(n))
        steps.append((j, dv, target))
        _, a, b = np.array(steps).T
        gain = 1. if role == 'unit' else np.clip((a@b+.0025)/(a@a+.0025), .5, 2.)
        assert isclose(label['gain'], gain, abs_tol=1.e-10)
        x = tr[i]['obs']['shaft']['y']
        goal = tr[i]['steering']['coefficient']*x+(x*G/(2*rise)+np.mean(samples(n+1)))/gain
        assert isclose(label['target'], goal, abs_tol=1.e-10)
        xx.append(x*x)
        xy.append(x*goal)
    if not static and change is not None:
        assert steps and tr[steps[0][0]]['i'] < change
    return dict(seed=r['seed'], labels=len(steps), change=change, last=tr[-1]['steering']['coefficient'])


def verify(g):
    with trial.experiment():
        return score.verify(g)


def grade(groups, waits, holds):
    result = score.audit.comparison.grade(groups, waits, holds, target='broad')
    metrics, motion = result['scores'], result['motion']
    old, center = metrics['original'], metrics['center']
    checks = {}
    for role in ('broad', 'requested', 'unit'):
        s, m = metrics[role], motion[role]
        changes = [sum(r['active'])-sum(ref['active']) for r, ref in zip(
            groups[role], groups['original'], strict=True)]
        checks[role] = dict(gain=sum(changes)-max(changes)>0,
            early=all(s[k] >= old[k] for k in ('pair', 'triple')),
            center=all(s[k] >= center[k] for k in ('all_active', 'target_hits')),
            motion=score.audit.prior.audit.audit.movement(m, motion['original']),
            permission=s['misses'] <= old['misses'] and not m['early'] and
                not any(t['allowed'] or t['wrote'] for t in waits[role]))
    result.update(checks=checks, advance=[r for r in checks if all(checks[r].values())],
                  delivery=all(metrics['broad']['all_active']>metrics[k]['all_active'] for k in ('requested','unit')))
    return result


def main():
    start = process_time()
    digest = score.base.digest
    archive = prior.ROOT/'results.json'
    files = {Path(__file__), Path(trial.__file__), ROOT/'PROTOCOL.md', prior.STATE, archive,
             Path(job.__file__), Path(score.__file__), Path(job.room.__file__), job.room.CAL,
             Path('scripts/continual/flight_error.py'), Path('artifacts/cl666_motion_frame/results.json')}
    old = json.loads(archive.read_text())
    assert all(digest(f) == h for f, h in old['hashes'].items())
    records = {k: [] for k in ROLES}
    for g in range(4):
        baseline, path = [p/f'part-{g}.json.gz' for p in (prior.ROOT, ROOT)]
        files.update([baseline, path])
        refs = {r['seed']: r for r in job.sim.play.read(baseline) if r['role']=='broad'}
        for r in job.sim.play.read(path):
            records[r['role']].append(validate(r, refs[r['seed']]))
    groups, waits, holds, cpu = score.base.collect(ROLES, verify, job.room.ROOMS)
    for d, name in ((groups, 'groups'), (waits, 'waits')):
        d['original'] = [dict(r, role='original') for r in old[name]['broad']]
    holds.extend(dict(r, role='original') for r in old['holds'] if r['role']=='broad')
    result = grade(groups, waits, holds)
    result.update(groups=groups, waits=waits, holds=holds, records=records, cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')
    print(result['scores'], result['checks'], result['delivery'], result['cpu'])


if __name__ == '__main__':
    main()
