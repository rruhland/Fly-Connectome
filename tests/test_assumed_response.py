import json

import numpy as np

from scripts.continual import assumed_response as study


def world(flexible, swap):
    rig = study.room.old.rig_for('roll', flexible)[0]
    model = study.room.Account(rig, 73601, 'drop')
    if swap:
        model.flex.omega *= 1.27
    model.hits.append({})
    return model


def test_common_has_no_body_selection_and_flip_is_local():
    ages = np.arange(1.3, 14.)
    rigid, flex = world(False, False), world(True, False)
    assert flex.rig.blade_gain == study.FULL
    normal = study.KERNEL(ages, rigid, False)
    bent = study.KERNEL(ages, flex, False)
    expected = (np.asarray(normal) + np.asarray(bent)) / 2
    for body in (False, True):
        for swap in (False, True):
            model = world(body, swap)
            actual = study.response('common', ages, model, swap)
            np.testing.assert_allclose(actual, expected, atol=1.e-12)
    np.testing.assert_array_equal(study.response('flip_first', ages, rigid, False), bent)
    rigid.hits.append({})
    np.testing.assert_array_equal(study.response('flip_first', ages, rigid, False), normal)
    np.testing.assert_array_equal(study.response('flip', ages, rigid, False), bent)


def test_first_time_alone_changes_and_does_not_mutate_state():
    model = world(True, True)
    model.velocity[2] = 1.1
    model.ball[2] = .055
    v, b = model.velocity.copy(), model.ball.copy()
    cue = dict(time=.9, at=.7)
    changed = study.forecast('opening_time', model, cue)
    commands = np.zeros((10,5))
    args = (True, commands, 10, False)
    _, base = study.SOLVE(model, *args)
    _, altered = study.SOLVE(changed, *args)
    np.testing.assert_allclose(altered['requested'], base['requested'])
    assert abs(altered['lead'] - .2) < 1.e-10
    assert abs(base['lead'] - altered['lead']) > .01
    np.testing.assert_array_equal(model.velocity, v)
    np.testing.assert_array_equal(model.ball, b)
    model.hits.append({})
    later = study.forecast('opening_time', model, None)
    np.testing.assert_array_equal(later.velocity, v)
    np.testing.assert_array_equal(later.ball, b)


def test_original_and_switched_kernel_replay():
    rows, _ = study.audit.load()
    row = next(r for r in study.room.play.read(study.room.old.ROOT/'part-0.json.gz')
               if r['role']=='early' and not r['flex'] and not r['sign'])
    with study.room.play.engine('crossing_room') as step:
        assert study.room.trial(row, 'original', step) == rows['original'][0]
        changed = study.trial(row, 'flip', step)
        assert changed['commands'] != rows['opening'][0]['commands']
        assert study.room.trial(row, 'opening', step) == rows['opening'][0]
    assert study.room.kernels is study.KERNEL and study.room.solve is study.SOLVE


def test_report_preserves_wins_and_displacements():
    report = json.loads((study.ROOT/'results.json').read_text())
    rows, hashes = study.audit.load()
    assert report['inputs'] == hashes
    assert report['verified_original'] == report['verified_opening'] == 48
    scores = report['vs_matched']
    assert scores['early'] == study.compare(rows['original'], rows['opening'])
    for stats in scores.values():
        for k in ('second', 'pair', 'triple'):
            item = stats[k]
            assert item['count'] - scores['matched'][k]['count'] == item['wins'] - item['losses']
            assert sum(item['by_seed']) == item['wins'] - item['losses']
        assert len(stats['triple_changes']) == stats['triple']['wins'] + stats['triple']['losses']
