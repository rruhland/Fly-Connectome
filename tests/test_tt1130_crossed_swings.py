"""Audit archived practice without loading a court or issuing any new commands."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.experimental import tt1132_practice_axes as axes


def test_provenance_and_trial_counts():
    root = axes.TRIALS.parent
    plan = root / 'protocol.json'
    summary = axes.read(root / 'summary.json')
    assert sha256(plan.read_bytes()).hexdigest() == summary['protocol']
    assert sha256(axes.TRIALS.read_bytes()).hexdigest() == summary['trials']
    for record in [plan, Path('artifacts/tt1131_practice_recurrence/summary.json'), axes.ROOT/'summary.json']:
        for name, digest in axes.read(record)['pins'].items():
            assert sha256(Path(name).read_bytes()).hexdigest() == digest
    rows = axes.read(axes.TRIALS)
    assert summary['original_agreement'] == 45 + sum(map(len, rows.values()))
    assert summary['labels'] == 175 + 3 * sum(len(r['pairs']) for g in rows.values() for r in g)


def test_cohort_exclusion_and_paired_awards():
    stats = axes.read(axes.TRIALS.parent / 'summary.json')['stats']
    allowed = {'TT957+6'}
    for cohort, rows in axes.read(axes.TRIALS).items():
        assert all(r['reproduced'] == r['paid'] and len(r['pairs']) == 4 for r in rows)
        for r in rows:
            assert all(p['donor'].split('/')[0] in allowed and r['launch'] != p['launch']
                       for p in r['pairs'])
            distances = [p['distance'] for p in r['pairs']]
            assert sorted(distances) == distances
        paid = np.array([r['paid'] for r in rows])
        matrix = np.array([[p['legal'] for p in r['pairs']] for r in rows])
        covered = matrix[~paid].any(1)
        s = stats[cohort]
        assert covered.sum(0).tolist() == s['any_saved']
        assert covered.any(1).sum() == s['all_saved']
        assert (covered[:, 2] & ~covered[:, 0]).sum() == s['added_by_body']
        assert matrix[~paid, 0].sum(0).tolist() == s['nearest_saved']
        assert (~matrix[paid, 0]).sum(0).tolist() == s['nearest_spoiled']
        allowed.add(cohort)


def test_recurrence_partitions_and_radius():
    follow = axes.read(Path('artifacts/tt1131_practice_recurrence/summary.json'))
    for name, trials in axes.read(axes.TRIALS).items():
        for study in follow['studies'][name].values():
            for s in study['counts'].values():
                for metric in s.values():
                    assert metric['with_win'] + metric['fault_only'] + metric['neither'] == metric['n']
                    assert metric['with_five_wins'] <= metric['with_five_if_repaired']
            near = [p['legal'] for r in trials for p in r['pairs'] if p['distance'] <= study['radius']]
            assert study['crossed']['near'] == dict(n=len(near), legal=np.sum(near, axis=0).tolist())


def test_shift_units_and_unique_flights():
    x = np.array([[0., -.93, .97, 0., -4., 1.]])
    delta = (axes.views(x, x=.045, v=.3)-axes.views(x))*axes.CUT
    np.testing.assert_allclose(delta, [[0., .045, .045, 0., 0., .3]], atol=1.e-10)
    assert [len(axes.grid(k)) for k in axes.MODES] == [1, 49, 49, 49, 343]
    single = axes.supports(x, axes.views(x), 1.26, 'xyv')
    assert single.tolist() == [[True]]
    check = axes.tally(np.ones((1, 5), bool), np.ones(5), np.array([True]))
    assert check['five'] == 1 and check['five_launches'] == 0


def test_augmentation_is_monotone_for_nested_sets():
    for s in axes.read(axes.ROOT/'summary.json')['stats'].values():
        for role in ['wins', 'all']:
            a = s['modes']
            center = np.array(a['center'][role]['counts'])
            full = np.array(a['xyv'][role]['counts'])
            for mode in ['xy', 'xv', 'yv']:
                x = np.array(a[mode][role]['counts'])
                assert np.all((center <= x) & (x <= full))
            assert np.all(full <= s['source'])
