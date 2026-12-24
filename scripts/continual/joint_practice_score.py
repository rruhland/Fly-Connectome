"""CL881. Leave six launches out and check actual outcomes and movement."""
from pathlib import Path
from time import process_time

import numpy as np

from . import joint_practice as job, motion_quality as motion
from .racket_drive_score import audit

ROOT = job.ROOT


def decide(a, cost):
    y = a[:, :, 0]
    rng = np.random.default_rng(881)
    sham = np.stack([rng.permutation(row) for row in y])
    scores = {}
    for k, labels in [('practice', y), ('shuffled', sham), ('original', y)]:
        choices = []
        for fold in range(4):
            mask = np.arange(24)//6 != fold
            choices.extend([job.practice(labels[mask], cost[mask]) if k != 'original' else 0]*6)
        selected = a[np.arange(24), choices]
        paid = selected[:, 0]
        scores[k] = dict(choices=choices, legal=int(paid.sum()), stable=int(selected.all(1).sum()),
                         halves=paid.reshape(2, 12).sum(1).tolist(), saves=int((paid & ~y[:, 0]).sum()),
                         losses=int((~paid & y[:, 0]).sum()))
    base, fitted = scores['original'], scores['practice']
    chance = float(y[:, 1:].sum(0).mean())
    passed = (fitted['legal']-base['legal'] >= 4 and fitted['stable']-base['stable'] >= 3
              and min(np.subtract(fitted['halves'], base['halves']).tolist()) > 0
              and fitted['legal'] > max(scores['shuffled']['legal'], chance))
    return dict(scores=scores, random_expected=chance, passed=passed, available=int(y.any(1).sum()),
                robust=int(a.all(2).any(1).sum()))


def report():
    start = process_time()
    files = {Path(__file__), Path(job.__file__), Path(audit.__file__), Path(motion.__file__), ROOT/'PROTOCOL.md'}
    rows, cpu = [], 0.
    for slot in range(4):
        run = audit.load(ROOT/f'case-{slot}.json.gz', files)
        stock = audit.load(job.source.ROOT/f'case-{slot}.json.gz', files)
        cpu += run['cpu']
        for r, s in zip(run['rows'], [s for s in stock['rows'] if s['leg']==0], strict=True):
            assert (r['id'], r['key'], r['tape']) == (s['id'], s['key'], s['commands'][0])
            assert r['awards'][0] == s['medium']['awards'][0]
            np.testing.assert_array_equal(r['q'][0], s['medium']['q'][0])
            assert min(r['steps']) >= 31
            rows.append(r)
    rows.sort(key=lambda r: r['game'])
    assert [r['game'] for r in rows] == list(range(24)) and len({r['id'] for r in rows}) == 24
    variants = job.variants()
    costs = []
    for r in rows:
        u = np.array(r['tape'])
        candidates = np.stack([job.adapt(u, 60*r['key'][2], v) for v in variants])
        assert np.all(candidates[:, :4] == u[:4])
        costs.append(np.abs(candidates[:, :, 1:4]-u[:, 1:4]).mean((1, 2)))
    result = decide(np.array([r['awards'] for r in rows]), np.asarray(costs))
    for k, v in result['scores'].items():
        arms = [motion.score(np.arange(31)/60, np.degrees(r['q'][i][:31]), motion.AXES)['arm']
                for r, i in zip(rows, v['choices'], strict=True)]
        v['motion'] = dict(speed=float(np.median([a['speed'] for a in arms])),
                           turns=sum(a['reversals'] for a in arms),
                           jerk=float(np.median([a['jerk_per_speed'] for a in arms])))
    print(result)
    result.update(costs=np.asarray(costs).tolist(), variants=variants.tolist(),
                  awards=[r['awards'] for r in rows], ids=[r['id'] for r in rows],
                  cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files})
    job.job.worker._write(ROOT/'results.json', result)


if __name__ == '__main__':
    report()
