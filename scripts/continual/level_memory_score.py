"""CL947. Reconstruct the pre-play posterior and audit the complete issued stream."""
from pathlib import Path
from unittest.mock import patch
import json
import sys

import numpy as np

from . import drop_memory_score as check, level_memory as run
from .drop_memory_score import audit, verify

base = run.base


def prepared(prep, memory, role):
    assert len(prep) == 30 and role in run.ROLES
    unit = 360/4096
    q = np.rint(np.array([t['measured'][1:4] for t in prep])/unit)*unit
    u = np.array([t['issued'][1:4] for t in prep])
    x, delta = base.features(u)[:-1], np.diff(q, axis=0)
    past = [] if role == 'local' else memory
    bank = np.array([base.INITIAL.tolist(), *past])
    logits = np.zeros(len(bank))
    if past:
        logits[1:] -= np.log(len(past))
    if role == 'recall':
        error = delta[None]-np.einsum('tai,mai->mta', x, bank)
        logits -= .5*((error/unit)**2).sum((1, 2))
    p = np.exp(logits-logits.max())
    p /= p.sum()
    gram = np.einsum('tai,taj->aij', x, x)+.25*np.eye(8)
    rhs = np.einsum('tai,ta->ai', x, delta)+.25*np.einsum('m,mai->ai', p, bank)
    return gram, rhs, p


def inspect(r, memory, role):
    gram, rhs, p = prepared(r['prefix']['prep'], memory, role)
    q, u = base.public(r)
    frames = [s for s in r['trace'] if s['started'] and not s['stopped']]
    post = []
    for i, t in enumerate(frames):
        if t.get('readout'):
            w = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
            np.testing.assert_allclose(t['readout']['weights'], w, rtol=0., atol=1.e-9)
            post.append(p.tolist())
        if i+1 < len(q):
            if i == 0:
                features = base.features(u)
            x = features[i]
            gram += x[:, :, None]*x[:, None, :]
            rhs += x*(q[i+1]-q[i])[:, None]
    base.remember(memory, q, u)
    return post


def validate(role):
    with run.experiment(), patch.multiple(check, ROOT=run.ROOT, ROLES=run.ROLES, inspect=inspect):
        check.validate(role)


def decision(a, b, effect):
    return (a['all_active'] >= b['all_active']+2 and min(effect['net'], effect['triple']) >= 0
            and max(effect['net'], effect['triple']) > 0 and effect['pair_losses'] <= 1
            and not effect['new_misses'] and verify.audit.movement(a, b))


def compare_commands(files, groups):
    history, stats = [], []
    for g in range(4):
        a, b = (audit.load(run.ROOT/f'{k}-{g}.json.gz', files)['rows'] for k in ('recall', 'local'))
        for r, ref in zip(a, b, strict=True):
            assert r['seed'] == ref['seed'] and r['prefix'] == ref['prefix']
            if r['level'] is None:
                continue
            m = groups['recall'][3*g+r['offer']]
            assert m['seed'] == r['seed'] and len(history) == r['remembered']
            if m['posterior'] and g >= 2:
                p = np.asarray(m['posterior'][0])
                matches = np.array(history) == g%2
                deadline = min(v['contacts'][1]['time'] for v in (r, ref))
                diffs = []
                for x, y in zip(r['trace'], ref['trace']):
                    assert x['i'] == y['i']
                    if x['i']/30 >= deadline:
                        break
                    if x.get('readout'):
                        diffs.append(x['issued'] != y['issued'])
                stats.append(dict(seed=r['seed'], generic=float(p[0]), prior=float(matches.mean()),
                                  conditional=float(p[1:][matches].sum()/p[1:].sum()),
                                  first=diffs[0], changed=sum(diffs), opportunities=len(diffs)))
            if len(base.public(r)[0]) >= 2:
                history.append(g%2)
    return stats


def main():
    files = {Path(__file__), Path(run.__file__)}
    groups, waits = {}, {}
    cpu = 0.
    for role in run.ROLES:
        data = audit.load(run.ROOT/f'{role}.json.gz', files)
        groups[role], waits[role] = data['groups'], data['waits']
        cpu += data['cpu']
    groups['play'] = audit.load(base.ROOT/'recall.json.gz', files)['groups']
    groups['cold'] = audit.load(base.prior.ROOT/'results.json', files)['groups']['cold']
    scores = {k: verify.panel_score.summary(rows) for k, rows in groups.items()}
    effects = {k: verify.comparison(groups['recall'], rows) for k, rows in groups.items() if k != 'recall'}
    a = scores['recall']
    checks = {k: decision(a, scores[k], effects[k]) for k in ('local', 'cold')}
    checks.update({k: a['all_active'] > scores[k]['all_active'] for k in ('pooled', 'play')})
    checks['release'] = not a['early'] and not any(x['allowed'] or x['wrote'] for x in waits['recall'])
    result = dict(scores=scores, effects=effects, checks=checks, passed=all(checks.values()),
                  early=compare_commands(files, groups), cpu=cpu)
    result['pins'] = {str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files}
    (run.ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')
    for k, s in scores.items():
        print(k, s['active'], s['pair'], s['triple'], s['all_active'], s['target_hits'], s['ends'])
    print(result['checks'], result['early'], cpu)


if __name__ == '__main__':
    validate(sys.argv[1]) if len(sys.argv) > 1 else main()
