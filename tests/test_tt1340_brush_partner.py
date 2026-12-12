"""Verify TT1340 spin signs, physical provenance and score-only controls."""
from pathlib import Path

import numpy as np

from scripts.experimental import tt1341_brush_probe as study, tt1342_brush_score as score
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_spin_frame_matches_physical_audit():
    v = np.array([[-1., -4., 1.], [.5, -3.5, -.8]])
    w = np.array([[21., -4., -31.], [-39., 7., 14.]])
    for direction, axis, sign in (('top', 0, 1), ('back', 0, -1), ('side+', 2, 1), ('side-', 2, -1)):
        reference = [sign*(study.spin.frame(x) @ y)[axis] for x, y in zip(v, w, strict=True)]
        np.testing.assert_allclose(study.brush.projected(v, w, direction), reference, atol=1.e-12)


def test_issued_paddle_motion_and_same_earned_returns():
    path = study.ROOT/'matched.json.gz'
    report = _read(study.ROOT/'summary.json')
    assert report['tape'] == _hash(path)
    assert report['script'] == _hash(Path(study.__file__))
    tape = _read(path)
    assert all(_hash(Path(f)) == h for f, h in tape['pins'].items())
    rows = tape['rows']
    assert study.contrasts(rows) == report['contrasts']
    for group in ('control', *study.brush.DIRECTIONS):
        assert len(rows[group]) == study.N
        assert study.describe(rows[group], group) == report['groups'][group]
        for ref, row in zip(rows['control'], rows[group], strict=True):
            assert row['switch'] and (row['actual_proof'] or row['contact'])
            assert all(ref[k] == row[k] for k in ('source', 'point_index', 'id', 'steps', 'prefix'))
            assert all(ref['request'][k] == row['request'][k] for k in (
                'time_s', 'target', 'carriage', 'observed_ball', 'observed_incoming', 'observed_spin'))
            assert row['far'] in row['events'] and row['table'] in row['events']
            assert row['far']['time'] < row['bounce']['time'] < row['table']['time']
            assert row['far']['kind'] == 'separation' and row['far']['collider'] == 'rival_racket'
            assert row['table']['kind'] == 'separation' and row['table']['collider'] == 'table'
            preview = row['request']['preview']
            if 'signed_component' in preview:
                assert row['request']['brush'] == group
                assert np.linalg.norm(preview['blade_velocity']) <= study.brush.plant.LINEAR_SPEED
                assert abs(study.component(row, group)-preview['signed_component']) < .1


def test_ordinary_motion_score_control():
    report = _read(score.ROOT/'summary.json')
    src = study.ROOT/'matched.json.gz'
    tape = score.ROOT/'score.json.gz'
    assert report['script'] == _hash(Path(score.__file__))
    assert report['source'] == _hash(src) and report['score'] == _hash(tape)
    base, scored = _read(src)['rows'], _read(tape)
    for direction in study.brush.DIRECTIONS:
        group = report['by_direction'][direction]
        for label, data in [('score', scored[direction]), ('brush', base[direction][:score.N]),
                            ('control', base['control'][:score.N])]:
            assert [study.component(r, direction) for r in data] == group[label]['requested_axis']
            assert [study.component(r, direction, 'table') for r in data] == group[label]['after_bounce']
            assert [r['prefix'] for r in data] == [r['prefix'] for r in scored[direction]]
            assert [r['request']['target'] for r in data] == [r['request']['target'] for r in scored[direction]]
