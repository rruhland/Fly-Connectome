"""Offline checks for CL1481, including public reconstruction of all sent hashes."""
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import approach_width as study


def rig():
    return np.tile([[.1], [-2.], [2.]], (1, 5))


@pytest.mark.parametrize('clock', [17., 17.33, 26.999])
def test_rate_integral_and_same_tail(clock):
    u = np.array([.03, -.02, .01, .0, .02])
    v = np.array([-.01, -.02, .02, .03, .01])
    code = np.r_[u*(clock-4.5)+4*v, v, 0.]
    x = np.zeros(5)
    a, b, reason = study.widened(code, clock, x, rig())
    assert reason is None
    assert np.max(abs(b-a)) > .01
    np.testing.assert_array_equal(a, study.decoder.decode(code, clock, x, rig()))
    np.testing.assert_array_equal(a[:4], b[:4])
    end = int(np.ceil(clock-1.))
    np.testing.assert_array_equal(a[end:], b[end:])
    np.testing.assert_allclose(a.sum(0), b.sum(0), atol=1.e-12)
    # Independently integrate the linear change of rate over integer intervals.
    def rate(t):
        return u+np.clip((t-clock+7.)/6.,0.,1.)*(v-u)
    for k in range(int(clock-7.), end):
        knots = sorted({float(k), k+1., *[t for t in (clock-7.,clock-1.) if k<t<k+1]})
        delta = sum(.5*(rate(i)+rate(j))*(j-i) for i,j in zip(knots,knots[1:]))
        np.testing.assert_allclose(b[k]*.1, delta, atol=1.e-12)


def test_no_short_clock_or_rate_limit_change_to_tail():
    for clock, speed, expected in ((9.,.02,'clock'),(22.,.12,'reference')):
        code = np.r_[np.full(5,speed*(clock-4.5)), np.zeros(6)]
        a,b,reason = study.widened(code,clock,np.zeros(5),rig())
        assert reason == expected
        np.testing.assert_array_equal(a,b)


def test_repeated_legs_are_not_independent_and_marginal_rescues_do_not_count():
    def row(game,leg,first,second):
        return dict(game=game,id=game+100,leg=leg,
                    arms={key:dict(wins=wins,legal=wins[0],contact=True)
                          for key,wins in zip(study.WIDTHS,(first,second),strict=True)})
    yes, no = [True]*3, [False]*3
    panel = [row(0,0,no,yes),row(0,1,no,yes),row(1,0,[False,False,True],yes),
             row(13,0,yes,no),row(14,0,no,yes)]
    summary = study.summarize(panel)
    assert summary['six']['halves'] == [1,1]
    assert summary['four']['halves'] == [0,1]
    assert len(summary['six']['repeatable']) == 3
    assert summary['six']['against']['four']['trimmed'] == 1


def test_direction_and_smoothness_gate():
    role = dict(halves=[1,1],measured=dict(jerk_speed=100.))
    panel = {'2':{name:deepcopy(role) for name in study.WIDTHS}}
    assert study.decision(panel,False) == 'incomplete'
    assert study.decision(panel,True) == 'test_learning'
    panel['2']['six']['measured']['jerk_speed'] += 1
    assert study.decision(panel,True) == 'stop'


def test_forks_reconstructed_from_public_tapes():
    doc = json.loads((study.ROOT/'results.json').read_text())
    assert all(study.prior.digest(p) == h for p,h in doc['pins'].items())
    _, old = study.sources()
    root = Path('artifacts')
    with gzip.open(root/'cl486_live_revision/online/live-0.json.gz') as src:
        games = json.load(src)['games']
    with np.load(root/'cl242_recall_games/motor.npz') as src:
        limits = src['limits'][:, :5]
    samples = []
    for slot in range(4):
        with np.load(root/f'cl908_intercept_memory/train-{slot}.npz') as sample:
            samples.append((sample['keys'],sample['coordinates']))
    keys, codes = map(np.vstack,zip(*samples,strict=True))
    assert not doc['missing']
    for d, rows in doc['rows'].items():
        assert len(rows) == (93 if d == '2' else 24)
        assert [(r['game'],r['leg']) for r in rows] == sorted((r['game'],r['leg']) for r in rows)
        assert study.summarize(rows) == doc['summary'][d]
        for row in rows:
            g = games[row['game']]
            p, = g['points']
            assert row['id'] == p['card']['id']
            r = g['requests'][row['leg']]
            f = np.asarray(r['choice']['f'])
            ref = np.asarray(p['obs'][r['tick']][3])
            idx,w = study.decoder.address(keys,f)
            a,b,reason = study.widened(w@codes[idx],60*f[2]-int(d),ref,limits)
            assert row['fallback'] == reason
            original = old.pop((row['id'],row['leg'],int(d)))
            assert all(original[k] == row['arms']['four'][k] for k in ('sent','contact','legal','steps'))
            for key, rates in zip(study.WIDTHS,(a,b),strict=True):
                role = row['arms'][key]
                assert role['sent'] == study.prior.sha256(rates[:role['steps']].tobytes()).hexdigest()
                assert len(role['wins']) == 3 and role['wins'][0] == role['legal']
                assert np.max(abs(rates)) <= .8
    assert not old
    assert study.decision(doc['summary'],True) == doc['decision']


def test_paired_height_and_motion_claims():
    doc = json.loads((study.ROOT/'results.json').read_text())
    for delay, lower, differences in [('2',83,[(7223,4,1,False),(15085,2,2,True)]),('3',22,[])]:
        pairs = doc['rows'][delay]
        changed = []
        smoother = 0
        for r in pairs:
            a,b = (r['arms'][name] for name in study.WIDTHS)
            assert a['legal'] == b['legal'] and a['contact'] == b['contact']
            assert a['sent'] != b['sent'] and r['fallback'] is None
            assert r['max_reference'] > 0 and r['max_encoder'] > 0
            assert a['issued']['jerk_speed'] > b['issued']['jerk_speed']
            smoother += a['measured']['jerk_speed'] > b['measured']['jerk_speed']
            for i,(one,two) in enumerate(zip(a['wins'],b['wins'],strict=True)):
                if one != two:
                    changed.append((r['id'],r['leg'],i,two))
        assert changed == differences and smoother == lower
