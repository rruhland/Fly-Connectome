"""CL898. Verify empty motion, optical evidence, servo writes and simulated flights."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import numpy as np

from . import active_ready_trials as trials
from .active_ready_trials import job, ROOT, ROLES, sim, panel, study, audit

prior = panel.fixed.prior
verify = prior.audit


def group(g, files):
    records = audit.load(trials.path(g), files)
    calibration = audit.load(ROOT/'observations.json', files)
    models = audit.load(job.score.ROOT/'results.json', files)['both']['models']
    baseline = audit.load(job.job.ROOT/'results.json', files)
    rows = []
    with patch.object(sim.motor.long_offer, 'LAST', 59), sim.play.engine('active_ready') as engine, job.view(g):
        for r, case in zip(records['rows'], trials.offers(g, files), strict=True):
            key, level, angle, j, role, estimate = case
            sign = key['sign']
            if role == 'broad':
                stored = calibration['records'][4*g+j]
                observed = job.capture(key, angle, level)
                assert observed == stored['observed']
                predicted = job.infer(observed, models, baseline)
                for name in ROLES:
                    np.testing.assert_allclose(predicted[name], stored['prediction'][name], atol=1.e-10, rtol=0.)
                base = r
                movement = job.movement(sign)
                u = np.array([x['issued'] for x in movement['trace']])
                assert np.max(abs(u)) <= 3 and np.max(abs(np.diff(u, axis=0))) <= 8*verify.TICK
                assert not any(u[-1]) and not any(movement['sensors'][-1]['q'])
            elif role == 'frozen':
                assert base['prefix'] == r['prefix']
            with patch.object(study.ready, 'prepared', lambda *args:job.prepared(*args, sign)):
                v, info = prior.verify(r, *case, panel.policy(engine, role))
            if level is None:
                m = dict(seed=v['seed'], allowed=any(x['started'] for x in v['trace']),
                         wrote=any(any(x['issued']) for x in v['trace']))
            else:
                m = verify.panel_score.metrics(v)
                m['motion'] = prior.measured_motion(v)
            rows.append((role, level, dict(m, group=g, offer=j, **info)))
    return rows, records['cpu']


def grade(groups, waits):
    scores = {k:verify.panel_score.summary(rows) for k, rows in groups.items()}
    effects = {k:verify.comparison(groups['broad'], groups[k]) for k in ROLES[1:]}
    zero, frozen = effects['zero'], effects['frozen']
    a, b = scores['broad'], scores['zero']
    checks = dict(benefit=zero['net'] >= 2 and zero['triple'] >= 1,
                  protected=zero['pair_losses'] <= 1,
                  comparative=all(min(effects[k]['net'], effects[k]['triple']) >= 0 for k in ('narrow', 'direct')),
                  updating=max(frozen['net'], frozen['triple']) > 0,
                  permission=not zero['new_misses'] and not a['early'] and
                  not any(r['allowed'] or r['wrote'] for r in waits['broad']),
                  motion=verify.audit.movement(a, b), edges=a['ends'].get('edge', 0) <= b['ends'].get('edge', 0))
    return dict(scores=scores, effects=effects, checks=checks, passed=all(checks.values()))


def report():
    import cv2
    cv2.setNumThreads(1)
    files = {Path(m.__file__) for m in (trials, job, prior, verify, verify.panel_score, verify.audit)}
    start = process_time()
    cpu = audit.load(ROOT/'observations.json', files)['cpu']
    groups, waits = ({k:[] for k in ROLES} for _ in range(2))
    for g in range(4):
        rows, cost = group(g, files)
        cpu += cost
        for role, level, r in rows:
            (waits if level is None else groups)[role].append(r)
    result = grade(groups, waits)
    for k, s in result['scores'].items():
        print(k, s['active'], s['pair'], s['triple'], s['all_active'], s['target_hits'], s['misses'], s['ends'])
    result.update(groups=groups, waits=waits, cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):audit.digest(f) for f in files})
    print(result['checks'], result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')


if __name__ == '__main__':
    report()
