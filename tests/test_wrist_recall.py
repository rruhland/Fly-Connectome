import gzip
import json
from pathlib import Path

import pytest

from scripts.continual import wrist_recall_score as score
from scripts.continual.wrist_recall import Associations, Calibration
from scripts.continual.wrist_recall_delivery import alternatives, summarize

ROOT = score.ROOT


def learn(memory, bias=1., axis=.1, anchor=0.):
    memory.update(dict(anchor=anchor, blade=bias, encoder=0., command=0., vertical=axis))


@pytest.mark.parametrize('mode,expected', [('pool', 2), ('delete', 0), ('recall', 1), ('wrong', 1)])
def test_recovery_after_visual_change(mode, expected):
    memory = Calibration(Associations((2., 1.), mode))
    assert memory.read((0., 0.), 0.)['shift'] == 0.
    learn(memory)
    memory.read((3., 0.), 0.)
    learn(memory, -1.)
    cue = memory.read((0., 1.), 0.)
    assert cue['support'] == expected
    assert len(memory.vertical) == 2
    if mode == 'wrong':
        assert cue['shift'] < 0
    elif mode == 'recall':
        assert cue['shift'] > 0


def test_incomplete_evidence_does_not_erase_matching_memory():
    memory = Calibration(Associations((1.,), 'delete'))
    memory.read((0.,), 0.)
    learn(memory)
    assert memory.read(None, 0.)['shift'] == 0.
    learn(memory, bias=None, axis=None)
    assert memory.read((0.,), 0.)['support'] == 1
    with pytest.raises(ValueError):
        memory.read((0.,), 0.)
    with pytest.raises(ValueError):
        learn(memory, anchor=1.)
    learn(memory)
    with pytest.raises(ValueError):
        learn(memory)


@pytest.mark.parametrize('scales', [(0.,), (float('nan'),), (), (-1.,)])
def test_scale_must_be_positive(scales):
    with pytest.raises(ValueError):
        Associations(scales)


def test_comparing_lessons_at_a_saturated_prefix():
    old = dict(key=(0.,), command=2., encoder=2., vertical=.1, bias=-2.)
    new = dict(old, key=(3.,), bias=1.)
    menu = alternatives([old, new], (0.,), 0., .8)
    assert menu['recall']['desired'] < 0. < menu['wrong']['desired']
    assert menu['recall']['shift'] == menu['empty']['shift'] == 0.


def test_shared_channels_and_output_bounds():
    learner = Calibration(Associations((1.,), 'recall'))
    for x in (0., 0., 0., 2., 2., 2., 2.):
        previous = learner.adjustment
        v = learner.read((x,), 0.)
        assert abs(v['shift']-previous) <= .8+1.e-12 and abs(v['shift']) <= 1.5
        learner.update(dict(command=2., encoder=1., blade=8. if x == 0 else -7., anchor=0.,
                            vertical=None if x == 2 else .5))
    assert v['support'] == 3 and learner.product == 15 and learner.square == 29
    assert learner.adjustment == -1.5


def test_kept_evidence_and_held_offers():
    for g in range(3):
        block = json.loads((ROOT/f'check-{g}.json').read_bytes())
        base = json.loads(gzip.decompress((ROOT/f'prior-{g}.json.gz').read_bytes()))
        for mode in score.MODES:
            history = json.loads(gzip.decompress((ROOT/f'{mode}-{g}.json.gz').read_bytes()))
            assert history[0]['trace'] == base[0]['trace']
            assert [r['offer'] for r in history] == [0, 1, 2, 3, 4, 5, 8]
            assert not any(t['started'] for t in history[-1]['trace'])
            assert block['proof'][mode]['reissued'] == 525
        assert block['proof']['recall']['preparation'][4]['selected'] == [0, 1]
        assert not block['proof']['delete']['preparation'][4]['selected']


def test_checksums_and_reports():
    for name in ['results', 'delivery', *(f'check-{g}' for g in range(3)),
                 *(f'cost-{mode}-{g}' for mode in score.MODES for g in range(3))]:
        d = json.loads((ROOT/f'{name}.json').read_bytes())
        for path, code in d['pins'].items():
            assert score.digest(Path(path)) == code, path
    blocks = [json.loads((ROOT/f'check-{g}.json').read_bytes()) for g in range(3)]
    report = json.loads((ROOT/'results.json').read_bytes())
    assert score.compute(blocks) == {k: v for k, v in report.items() if k not in ('cpu', 'pins')}
    delivery = json.loads((ROOT/'delivery.json').read_bytes())
    for data in delivery['groups'].values():
        assert summarize(data['rows']) == data['both']
        assert summarize(data['rows'][::2]) == data['first']


def test_release_and_timing_sensitivity_matches_recorded_plays():
    margin = json.loads(gzip.decompress((ROOT/'margin.json.gz').read_bytes()))
    for path, code in margin['pins'].items():
        assert score.digest(Path(path)) == code, path
    assert tuple(margin['metrics']) == score.METRICS
    for k in score.MODES:
        rows = margin['rows'][k]
        assert len(rows) == 18 and len({x['seed'] for x in rows}) == len(rows)
        assert all(r['motion_error'] < 1.e-8 for r in rows)
        for i, r in enumerate(rows):
            assert len(r['timing']) == 13
            assert len(r['release']) == 18 and all(len(x) == 18 for x in r['release'])
            assert r['timing'][6] == r['release'][i][i]
            for n, rises, high in r['timing']:
                assert 0 <= high <= n <= rises
    # Positive and negative effects nearly cancel across the three setups.
    a, b = [margin['rows'][k] for k in ('recall', 'delete')]
    def rises(record):
        return sum(v[1] for group in record['release'] for v in group)
    assert [sum(rises(a[j])-rises(b[j]) for j in (g+4, g+5)) for g in (0, 6, 12)] == [-93, 0, 94]


def test_public_measurements_suffice_to_reconstruct_every_adjustment():
    from scripts.continual.posture_evidence import evidence
    from scripts.continual.wrist_recall_delivery import SCALE
    scales = tuple(json.loads(SCALE.read_bytes())['models'][-1]['scale'])
    for mode in ('recall', 'delete', 'pool'):
        for g in range(3):
            history = json.loads(gzip.decompress((ROOT/f'{mode}-{g}.json.gz').read_bytes()))
            memory = Calibration(Associations(scales, mode))
            for row in history:
                cue = row['cue']
                choice = memory.read(row['x']['wrist'], cue['previous'])
                assert choice == {k: cue[k] for k in choice}
                last = row['prefix']['prep'][-1]
                memory.update(evidence(row['detections'], row['leveling'], last['issued'][1:4],
                                       last['encoder'][1:4], cue['previous']))
