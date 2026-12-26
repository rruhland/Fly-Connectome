"""CL1498. Check the practice objective and every issued action without native setup."""
from functools import partial
from hashlib import sha256
import json
from unittest.mock import patch

import numpy as np

from scripts.continual import impact_speed as study
from scripts.continual.impact_speed import ROOT, trials, practice, prior


def read(path):
    return json.loads(path.read_text())


def test_only_terminal_is_rescaled_and_penalty_preserved():
    class Body:
        @staticmethod
        def pose(q):
            return np.column_stack([q[:, :3], np.sin(q[:, 3]), np.cos(q[:, 3]), q[:, 4]])
    old = practice.old
    cap = np.array(read(old.LOG)['speed'])
    with np.load(practice.INTERFACE) as src:
        limits = src['limits'][:, :5]
    final = limits[0]*.8
    z = np.random.default_rng(1498).uniform(-1, 1, (18, 12))
    initial, key = np.zeros(5), np.array([0., .9, .42, .1, -3., -.2])
    args = z, initial, cap, 60*key[2]
    baseline = old.fit.endpoints(*args)
    for a, b in zip(baseline, practice.endpoints(*args,terminal=cap), strict=True):
        np.testing.assert_array_equal(a, b)
    t, q, u, v = practice.endpoints(*args,terminal=final)
    np.testing.assert_array_equal(t, baseline[0])
    np.testing.assert_array_equal(u, baseline[2])
    np.testing.assert_array_equal(v, z[:,5:10]*final)
    np.testing.assert_allclose(q-baseline[1], 4.*(v-baseline[3]), atol=1.e-12)
    with patch.object(old.fit, 'endpoints', partial(practice.endpoints, terminal=final)):
        error = old.residual(z, Body(), np.zeros(3), initial, cap, key, limits)
    np.testing.assert_array_equal(error[:, -5:], .42*(v-u)/cap)
    np.testing.assert_array_equal(error[:, -17:-5], .23*z)


def test_measured_speed_and_turns():
    delta = np.array([[.01, .01], [.01, -.01], [.01, .01]])
    out = trials.movement(delta)
    assert out['turns'] == 2
    np.testing.assert_allclose(out['speed'], .6*np.sqrt(2))
    np.testing.assert_allclose(out['jerk_speed'], 3600.*.04/np.sqrt(6.*.01**2))


def test_paired_reissue_and_caps():
    old = read(trials.baseline.OUTPUT)
    new = read(trials.OUTPUT)
    assert not new['missing'] and len(new['rows']) == 93
    limits = np.asarray(old['limits'])
    np.testing.assert_array_equal(new['terminal'], .8*limits[0])
    np.testing.assert_array_equal(new['caps'], read(practice.old.LOG)['speed'])
    keys = []
    for i in range(4):
        with np.load(ROOT.parent/f'cl908_intercept_memory/train-{i}.npz') as src:
            keys.append(src['keys'])
    keys = np.vstack(keys)
    with np.load(practice.old.COORDS) as a, np.load(practice.COORDS) as b:
        banks = [a['coordinates'], b['coordinates']]
    assert np.all(abs(banks[0][:, 5:10]) <= new['caps'])
    assert np.all(abs(banks[1][:, 5:10]) <= new['terminal'])
    for r, saved in zip(new['rows'], old['rows'], strict=True):
        assert all(r[k] == saved[k] for k in ('id', 'game', 'leg'))
        key, ref = np.array(saved['key']), np.array(saved['ref'])
        idx, weights = trials.wide.decoder.address(keys, key)
        for i, name in enumerate(study.ARMS):
            code = weights@banks[i][idx]
            np.testing.assert_array_equal(code[5:10], r['terminal'][i])
            _, tape, reason = trials.wide.widened(code, key[2]*60.-2., ref, limits)
            assert abs(tape).max() <= .8 and reason == r['fallback'][i]
            for k in ('stock','medium'):
                arm = r[k]['arms'][name]
                assert arm['legal'] == arm['wins'][0] and len(arm['wins']) == 3
                assert sha256(tape[:arm['steps']].tobytes()).hexdigest() == arm['sent']
                assert arm['issued'] == trials.movement(tape[:r[k]['common']-1]*limits[0])
                if name == 'alternative':
                    prev = saved[k]['arms'][name]
                    assert all(arm[field] == prev[field] for field in
                               ('sent','steps','legal','wins','contact','exit'))


def test_excluding_one_launch_removes_its_entire_gain():
    def row(game, leg, first, second):
        arms = {k:dict(legal=w[0], contact=True, wins=w, exit=None)
                for k, w in zip(study.ARMS,(first, second),strict=True)}
        return dict(id=10+game, game=game, leg=leg, medium=dict(arms=arms))
    good, bad = [True]*3, [False]*3
    rows = [row(0,0,bad,good),row(0,1,bad,good),row(13,0,bad,[True,False,True])]
    s = study.condition(rows, 'medium')['arms']['expanded']
    assert s['against']['alternative']['trimmed'] == 1
    assert s['stable_against']['trimmed'] == 0 and s['new_launches'] == [1,0]


def test_stored_decision_and_dependencies():
    runs = [read(p) for p in (practice.LOG,trials.OUTPUT,ROOT/'results.json')]
    assert all(prior.digest(p) == h for d in runs for p,h in d['pins'].items())
    result = study.summarize(runs[1])
    assert result == {k:v for k,v in runs[2].items() if k not in ('cpu','pins')}
    assert result['gates']['complete']
    assert result['stats']['medium']['all']['arms']['alternative']['legal'] == 24
    assert result['stats']['medium']['openings']['arms']['alternative']['stable'] == 0


def test_conflicts_and_reference_fallback():
    doc = read(trials.OUTPUT)
    clean = []
    opening = []
    for row in doc['rows']:
        excess = bool((abs(np.asarray(row['terminal'][1])) > np.asarray(doc['terminal'])+1.e-12).any())
        assert row['fallback'] == [None, 'reference' if excess else None]
        if not excess:
            clean.append(row)
        if row['leg'] == 0 and all(row['medium']['arms']['expanded']['wins']):
            opening.append((row['id'],row['medium']['arms']['alternative']['wins']))
    assert opening == [(9131,[True,False,True])]
    assert len(clean) == 86
    sub = study.condition(clean,'medium')['arms']
    assert [(sub[a]['legal'],sub[a]['stable']) for a in study.ARMS] == [(23,4),(25,4)]
