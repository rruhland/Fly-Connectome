"""CL924. Reissue each command and independently recover the delay weights."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import delay_play as run
from .delay_play import ROOT, ROLES, fit, job, base, audit, study
from .ready_response import prior, verify


def inspect_fit(view, role, table):
    model = fit.Response(np.array(table) if role == 'table' else fit.GENERIC)
    count = 0
    for t in view['trace']:
        if not t['started'] or t['stopped']:
            continue
        if role != 'locked':
            model.observe(np.round(np.array(t['measured'][1:4])/verify.TICK)*verify.TICK)
        if t.get('readout'):
            w = np.einsum('da,dai->ai', model.posterior(), model.weights)
            np.testing.assert_allclose(t['readout']['weights'], w, rtol=0, atol=1e-9)
            count += 1
        model.issue(np.array(t['issued'][1:4]))
    return count


def group(g, files, table):
    data = audit.load(run.path(g), files)
    rows = iter(data['rows'])
    batch = list(run.cases(g, files))
    results = []
    with base.setup(g):
        for role in ROLES:
            with run.player(g, role, table) as engine:
                for key, level, angle, j, old in batch:
                    r = next(rows)
                    assert old['prefix'] == r['prefix']
                    with patch.object(study.ready, 'prepared', lambda *args: job.prepared(*args, key['sign'])):
                        v, info = prior.verify(r, key, level, angle, j, role, old['estimate'], engine)
                    n = inspect_fit(v, role, table)
                    if level is None:
                        m = dict(seed=v['seed'], allowed=any(t['started'] for t in v['trace']),
                                 wrote=any(any(t['issued']) for t in v['trace']))
                    else:
                        m = verify.panel_score.metrics(v)
                        m['motion'] = prior.measured_motion(v)
                    results.append((role, level, dict(m, group=g, offer=j, readouts=n, **info)))
    assert next(rows, None) is None
    return results, data['cpu']


def grade(groups, waits):
    scores = {r: verify.panel_score.summary(v) for r, v in groups.items()}
    timing = {}
    for lag in (0, 1):
        timing[str(lag)] = {}
        for k, rows in groups.items():
            panel = [r for r in rows if r['group']%2 == lag]
            timing[str(lag)][k] = dict(pair=sum(r['active'][1:3] == [True]*2 for r in panel),
                triple=sum(r['triple'] for r in panel), active=sum(sum(r['active']) for r in panel),
                misses=sum(r['gate'] is None for r in panel))
    effects, checks = {}, {}
    for role, controls in [('generic', ('cold','locked')), ('table', ('cold','locked','generic'))]:
        checks[role] = dict(motion=verify.audit.movement(scores[role], scores['cold']),
                            holds=not any(x['allowed'] or x['wrote'] for x in waits[role]))
        effects[role] = {}
        for k in controls:
            assert [x['seed'] for x in groups[role]] == [x['seed'] for x in groups[k]]
            e = effects[role][k] = verify.comparison(groups[role], groups[k])
            checks[role][k] = (min(e['net'], e['triple']) >= 0 and max(e['net'], e['triple']) > 0
                and e['pair_losses'] <= 1 and scores[role]['all_active'] >= scores[k]['all_active'])
    return dict(scores=scores, effects=effects, timing=timing, checks=checks,
                passed={k: all(v.values()) for k, v in checks.items()})


def main():
    import cv2
    cv2.setNumThreads(1)
    files = {Path(m.__file__) for m in (run, fit, verify, prior, verify.panel_score, verify.audit)}
    files.add(Path(__file__))
    start = process_time()
    table = audit.load(fit.ROOT/'results.json.gz', files)['prior']
    cold = audit.load(base.ROOT/'results.json', files)
    groups, waits = ({k: [] for k in ROLES} for _ in range(2))
    groups['cold'], waits['cold'] = cold['groups']['cold'], cold['waits']['cold']
    cpu = 0.
    for g in range(4):
        rows, cost = group(g, files, table)
        cpu += cost
        for role, level, row in rows:
            (groups if level is not None else waits)[role].append(row)
    data = grade(groups, waits)
    for role, s in data['scores'].items():
        print(role, s['active'], s['pair'], s['triple'], s['all_active'], s['target_hits'], s['misses'],
              s['ends'], s['reversals_per_s'], s['motion']['actual']['jerk_per_speed'])
    print(data['timing'], data['checks'])
    data.update(groups=groups, waits=waits, cpu=cpu+process_time()-start,
                pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(data, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
