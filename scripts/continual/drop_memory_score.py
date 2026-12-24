"""CL941. Verify commands and sequential fits independently of the Node controller."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import sys

import numpy as np

from . import drop_memory as run
from .drop_memory import ROOT, ROLES, prior, job, base, audit, study
from .ready_response import prior as check, verify


def predict(history, q, u, role):
    past = history[-1:] if role == 'last' else history
    weights = np.array([run.INITIAL.tolist(), *past])
    logits = np.zeros((len(weights), 3))
    if past:
        logits[1:] -= np.log(len(past))
    if not len(q):
        return
    features = run.features(u)
    A = np.tile(.25*np.eye(8), (3, 1, 1))
    b = .25*run.INITIAL
    for i, x in enumerate(features):
        p = np.exp(logits-logits.max(0))
        p /= p.sum(0)
        combined = np.einsum('ma,mai->ai', p, weights)
        yield combined, p
        if i+1 == len(q):
            return
        delta = q[i+1]-q[i]
        if role == 'recall':
            errors = delta-np.einsum('mai,ai->ma', weights, x)
            logits -= .5*(errors/.20)**2
        A += x[:, :, None]*x[:, None, :]
        b += delta[:, None]*x
        weights[0] = np.linalg.solve(A, b[:, :, None])[:, :, 0]


def inspect(r, memory, role):
    q, u = run.public(r)
    frames = [s for s in r['trace'] if s['started'] and not s['stopped']]
    posteriors = []
    for t, (w, p) in zip(frames, predict(memory, q, u, role), strict=True):
        if t.get('readout'):
            np.testing.assert_allclose(t['readout']['weights'], w, rtol=0., atol=1.e-9)
            posteriors.append(p.mean(1).tolist())
    run.remember(memory, q, u)
    return posteriors


def validate(role):
    start = process_time()
    files = {Path(__file__), Path(run.__file__), run.SCRIPT, Path(verify.__file__),
             Path(check.__file__), Path(verify.panel_score.__file__), Path(verify.audit.__file__)}
    groups, waits, memory = [], [], []
    cpu = 0.
    for g in range(4):
        data = audit.load(run.path(role, g), files)
        cpu += data['cpu']
        with base.setup(g):
            for r, case in zip(data['rows'], prior.cases(g, files), strict=True):
                key, level, angle, j, old = case
                assert old['prefix'] == r['prefix'] and r['remembered'] == len(memory)
                with run.player(g, role, memory) as engine, patch.object(study.ready, 'prepared',
                        lambda *args: job.prepared(*args, key['sign'])):
                    v, info = check.verify(r, key, level, angle, j, role, old['estimate'], engine)
                post = inspect(r, memory, role)
                if level is None:
                    m = dict(seed=v['seed'], allowed=any(t['started'] for t in v['trace']),
                             wrote=any(any(t['issued']) for t in v['trace']))
                else:
                    m = verify.panel_score.metrics(v)
                    m['motion'] = check.measured_motion(v)
                (waits if level is None else groups).append(dict(m, group=g, offer=j,
                    readouts=len(post), posterior=post, **info))
        assert memory == data['fits']
    run.sim.play.save(ROOT/f'{role}.json.gz', dict(groups=groups, waits=waits, cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files}))


def grade(groups, waits):
    scores = {k: verify.panel_score.summary(rows) for k, rows in groups.items()}
    player = groups['recall']
    effects = {}
    for k, rows in groups.items():
        assert [x['seed'] for x in rows] == [x['seed'] for x in player]
        if k != 'recall':
            effects[k] = verify.comparison(player, rows)
    a, b = scores['recall'], scores['cold']
    def better(k):
        e = effects[k]
        return (min(e['net'], e['triple']) >= 0 and max(e['net'], e['triple']) > 0 and
                e['pair_losses'] <= 1 and a['all_active'] >= scores[k]['all_active'])
    good = dict(active=a['all_active'] >= b['all_active']+2, consecutive=better('cold'),
                motion=verify.audit.movement(a, b), release=not a['early'] and
                not effects['cold']['new_misses'] and not any(t['allowed'] or t['wrote'] for t in waits['recall']))
    return dict(scores=scores, effects=effects, checks=good, passed=all(good.values()),
                recall=better('uniform') and better('last'), delay=better('generic'))


def main():
    files = {Path(__file__), Path(run.__file__)}
    history = audit.load(prior.ROOT/'results.json', files)
    groups, waits = [{k: history[field][k] for k in ('cold', 'generic')} for field in ('groups', 'waits')]
    cpu = 0.
    for role in ROLES:
        data = audit.load(ROOT/f'{role}.json.gz', files)
        groups[role], waits[role] = data['groups'], data['waits']
        cpu += data['cpu']
    result = grade(groups, waits)
    for k, v in result['scores'].items():
        print(k, v['active'], v['pair'], v['triple'], v['all_active'], v['best'], v['target_hits'],
              v['misses'], v['reversals_per_s'], v['motion']['actual']['jerk_per_speed'])
    print(result['checks'], result['recall'], result['delay'])
    result.update(cpu=cpu, pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')


if __name__ == '__main__':
    validate(sys.argv[1]) if len(sys.argv) > 1 else main()
