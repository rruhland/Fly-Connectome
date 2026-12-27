"""CL1789. Rate adaptation, restoration, clocks and evidence accounting."""
import json

import numpy as np
import pytest

from scripts.continual import joint_ceiling as model
from scripts.continual import joint_ceiling_native as run
from scripts.continual import joint_ceiling_score as score


def example():
    limits = np.array([[.08]*5, [-1.]*5, [1.]*5])
    caps = np.array([.37, .44, .8, .19, .35])
    rates = np.zeros((15, 5))
    rates[:8] = [.51, -.56, .4, .26, -.49]
    q = np.vstack((np.zeros(5), (.08*np.clip(rates, -caps, caps)).cumsum(axis=0)))
    return limits, caps, rates, q


def test_per_axis_updates_and_launch_state():
    limits, caps, rates, q = example()
    for role in model.LEARNERS:
        memory = model.Memory(role)
        valid = memory.observe(q[0], np.vstack((rates, np.full(5, .8))), q, limits)
        assert all(valid)
        np.testing.assert_array_equal(memory.capacity, caps)
        proposed = np.roll(caps, 2) if role == 'rotate' else caps
        np.testing.assert_array_equal(memory.start(False), proposed)
        np.testing.assert_array_equal(memory.start(True), .8 if role == 'reset' else proposed)


def test_missing_or_unsettled_axes_cannot_teach():
    limits, caps, rates, q = example()
    memory = model.Memory('carry')
    assert memory.observe(q[0], rates, q[:6], limits) == [False]*5
    q[-1, 3] += .02
    rates[-1, 1] = .01
    assert memory.observe(q[0], rates, q, limits) == [True, False, True, False, True]
    np.testing.assert_array_equal(memory.capacity, [caps[0], .8, .8, .8, caps[4]])
    with pytest.raises(ValueError):
        model.infer(caps, q[0], rates, q[:5], limits)


def test_suppressed_excitation_after_restoration():
    limits, caps, rates, q = example()
    strict = np.clip(rates, -caps, caps)
    assert np.allclose(model.infer(caps, q[0], strict, q, limits)[0], caps)
    spare = np.clip(rates, -caps-.03, caps+.03)
    measured = np.vstack((q[0], (.08*spare).cumsum(axis=0)))
    np.testing.assert_allclose(model.infer(caps, q[0], spare, measured, limits)[0], .8)


def test_shift_unmet_travel_only_into_available_capacity():
    caps, past = np.full(5, .4), np.zeros((2, 5))
    target = np.zeros((12, 5))
    target[6:8] = [.6, -.6, .2, .3, -.2]
    loose, strict = (model.distribute(past, target, past, 8, caps, mode) for mode in (False, True))
    np.testing.assert_allclose(np.clip(loose, -caps, caps), strict)
    np.testing.assert_array_equal(loose[:, 2:], target[:, 2:])
    np.testing.assert_allclose(strict[:8].sum(axis=0), target[:8].sum(axis=0))
    assert strict[2, 0] > strict[1, 0] > 0 and strict[2, 1] < strict[1, 1] < 0
    assert np.max(abs(strict)) <= .4 and np.max(abs(loose)) <= .43+1.e-12
    np.testing.assert_array_equal(loose[8:], target[8:])


def test_revision_obeys_current_time_and_bounds():
    rng = np.random.default_rng(1789)
    past = rng.uniform(-.5, .5, (10, 5))
    ordinary = rng.uniform(-.8, .8, (46, 5))
    revised = ordinary.copy()
    revised[4:] *= -1
    for caps in (np.full(5, .8), np.arange(.2, .7, .1)):
        no_change = model.movement(past, ordinary, 18, caps)
        change = model.movement(past, ordinary, 18, caps, (revised, 25))
        np.testing.assert_array_equal(no_change[:14], change[:14])
        assert np.max(abs(change)) <= .8
    np.testing.assert_array_equal(model.movement(past, ordinary, 18, np.full(5, .8)),
                                  np.vstack((past, ordinary)))
    with pytest.raises(ValueError):
        model.movement(past, ordinary, 18, caps, (-ordinary, 25))


def test_no_earlier_holds_or_extrapolation():
    actions = np.zeros((3, 18, 5))
    actions[0, 0] = 1
    actions[1, 11] = 1
    assert score.hold_window(actions) == slice(12, 18)
    assert score.hold_window(actions[:, :-1]) is None
    actions[2, 13] = 1
    assert score.hold_window(actions) is None


def test_units_and_rapid_turns():
    motion = np.array([.002, -.003, .002, .001, -.004])[:, None]*np.ones(5)
    data = score.aggregate([score.motion(motion)])
    assert data['turns'] == [2]*5 and data['rapid'] == [1]*5
    assert data['speed'] == pytest.approx(np.sqrt(np.mean((motion*60)**2)))
    jerk = np.diff(motion, n=2, axis=0)*60**3
    assert data['jerk'] == pytest.approx(np.sqrt(np.mean(jerk**2)))


@pytest.fixture(scope='module')
def trials():
    return score.read(run.TRIALS)


def test_pins_and_disjoint_practice(trials):
    report = json.loads(score.RESULTS.read_text())
    for bundle in (trials, report):
        assert all(run.native.digest(path) == value for path, value in bundle['pins'].items())
    practice = score.read(run.native.PRACTICE)['games']
    known = {g['points'][0]['card']['id'] for g in practice}
    assessed = {r['id'] for r in trials['rows']}
    assert (len(known), len(assessed)) == (24, 48) and assessed.isdisjoint(known)
    assert run.native.digest(model.ROOT/'PROTOCOL.md') == model.LOCK


def test_same_prefix_and_independent_delivery(trials):
    for r in trials['rows']:
        assert r['phase'] == run.schedule(r['panel'], r['game'])[0]
        lead = r['lead']
        prior = r['outcomes'][r['ids'][0]]['q'][:lead+1]
        for index in r['ids'][:-1]:
            assert r['outcomes'][index]['q'][:lead+1] == prior
        assert len(r['outcomes']) == len(set(r['delivered']))
        assert r['commands'][run.ORD] == r['commands'][-1]
        if r['phase'] != 'changed':
            assert r['ids'][run.ORD] == r['ids'][-1]


def test_scoring_from_archived_awards(trials):
    report = json.loads(score.RESULTS.read_text())
    for name, role in report['groups']['all']['roles'].items():
        index = trials['roles'].index(name)
        records = [r['outcomes'][r['ids'][index]] for r in trials['rows']]
        assert role['legal'] == sum(v['legal'] for v in records)
        assert role['stable'] == sum(v['legal'] and all(v['shifts']) for v in records)
    assert report['groups']['all']['n'] == 228 and report['result'] == score.decision(report['groups'])


def test_trigger_uses_only_completed_turns():
    from scripts.continual import joint_ceiling_challenge as trial, joint_ceiling_check as audit

    increments = np.array([[1., 1., 1., -1., -1.], [-1., 0., -1., 1., 1.], [1., 1., 0., -1., 1.]])
    q = np.vstack((np.zeros(5), increments.cumsum(axis=0)))*model.COUNT
    for evaluate in (trial.rapid, audit.mark):
        assert not any(evaluate(q[:-1]))
        assert evaluate(q).tolist() == [True, False, False, True, False]


def test_counterfactual_movements_from_one_public_prefix():
    from scripts.continual import joint_ceiling_challenge as trial

    first = np.full((2, 5), .5)
    base = np.full((46, 5), .25)
    base[9:14] = .52
    change = base.copy()
    change[7:13] = .56
    memory = trial.history()
    memory['active'][1] = memory['wrong'][1] = memory['erase'][1] = True
    rows, ids = trial.rates((first, base, 13, (change, 10)), memory, True, 72)
    bank = dict(zip(trial.ROLES, rows[ids], strict=True))
    for tape in rows:
        np.testing.assert_array_equal(tape[:2], first)
    np.testing.assert_array_equal(bank['erase'], bank['ordinary'])
    np.testing.assert_array_equal(bank['active'][:, 1], bank['fixed'][:, 1])
    np.testing.assert_array_equal(bank['active'][:, 3], bank['ordinary'][:, 3])
    np.testing.assert_array_equal(bank['wrong'][:, 3], bank['fixed'][:, 3])
    np.testing.assert_array_equal(bank['after'][:12], bank['ordinary'][:12])
    np.testing.assert_array_equal(bank['after'][12:], bank['clip'][12:])


def test_transfer_freeze_and_trigger_attribution():
    from scripts.continual import joint_ceiling_challenge as trial

    memory = trial.history()
    ids = list(range(len(trial.ROLES)))
    outcomes = [{'q': np.zeros((4, 5))} for _ in ids]
    for name in ('active', 'freeze'):
        outcomes[trial.ROLES.index(name)]['q'][:, 3] = np.array([0., 1., 0., 1.])*model.COUNT
    trial.learn(memory, ids, outcomes, True)
    assert memory['active'].tolist() == [False, False, False, True, False]
    assert not any(memory['wrong']) and not any(memory['freeze'])


def test_challenge_pins_and_terminal_state():
    from scripts.continual import joint_ceiling_challenge as trial, joint_ceiling_check as audit

    checks = json.loads(audit.OUT.read_text())
    assert checks['result'] == audit.result(checks['groups'])
    hashes = dict(checks['pins'])
    assert all(run.native.digest(path) == h for path, h in trial.LOCKS.items())
    memory = trial.history()
    for name, path in trial.PARTS.items():
        bundle = score.read(path)
        for key, digest in bundle['pins'].items():
            assert hashes.setdefault(key, digest) == digest
        assert len(bundle['rows']) == checks['groups'][name]['n']
        for row in bundle['rows']:
            audit.reconstruct(row, memory)
            trial.learn(memory, row['ids'], row['outcomes'], name == 'cue')
        assert bundle['memory'] == {k: v.tolist() for k, v in memory.items()}
    assert all(run.native.digest(path) == value for path, value in hashes.items())


def test_disjoint_actuation_on_identical_state():
    from scripts.continual import joint_ceiling_coupling as study

    for name, path in study.PARTS.items():
        part = score.read(path)
        source = score.read(study.trial.PARTS[name])
        assert all(run.native.digest(k) == v for k, v in part['pins'].items())
        for r, original in zip(part['rows'], source['rows'], strict=True):
            (a, b, flex, other), start = study.cross(original)
            np.testing.assert_array_equal(flex[:, 3], b[:, 3])
            np.testing.assert_array_equal(other[:, 3], a[:, 3])
            np.testing.assert_array_equal(np.delete(flex, 3, 1), np.delete(a, 3, 1))
            np.testing.assert_array_equal(np.delete(other, 3, 1), np.delete(b, 3, 1))
            assert start == r['after']
            for tape, index in zip((a, b, flex, other), r['ids'], strict=True):
                assert run.native.digest_array(tape) == r['outcomes'][index]['command']


def test_touch_attribution_and_hold_counts():
    from scripts.continual import joint_ceiling_audit as audit

    report = json.loads(audit.OUT.read_text())
    assert report['complete']
    assert all(run.native.digest(k) == v for k, v in report['pins'].items())
    for name, path in audit.study.PARTS.items():
        data = score.read(path)
        result = report['groups'][name]
        assert len(data['rows']) == result['n']
        common = [r for r in data['rows'] if all(a['hit'] for a in r['outcomes'])]
        assert len(common) == result['common_hits']
        assert result['after']['before'] <= result['after']['comparable']
        assert len({r['hold']['n'] for r in result['roles'].values()}) == 1


def test_preparation_controls_and_plot():
    from xml.etree import ElementTree

    from scripts.continual import joint_ceiling_compare as compare, joint_ceiling_plot as plot

    data = score.read(compare.delay.OUT)
    report = json.loads(compare.OUT.read_text())
    for bundle in (report, data):
        assert all(run.native.digest(p) == v for p, v in bundle['pins'].items())
    assert report['complete'] and report['nominal'] == 4*228
    for key, i in (('wait', 0), ('single', 2)):
        block = report['groups'][key]
        for j, role in enumerate(compare.ROLES, i):
            assert block['roles'][role]['legal'] == sum(r['outcomes'][j]['legal'] for r in data['rows'])
    assert plot.figure() == (model.ROOT/'turns.svg').read_text()
    assert ElementTree.fromstring(plot.figure()).tag.endswith('svg')
