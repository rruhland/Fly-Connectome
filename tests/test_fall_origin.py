"""CL1635. Causal fall reconstruction, matching, and no extra authority."""
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.continual import fall_origin as obs, fall_origin_score as score
from scripts.continual import support_regression_score as prior


@pytest.mark.parametrize('speed,shift', [(0.,0.),(.15,0.),(.030/.064,0.),(0.,.030)])
def test_gravity_chord_and_three_marks(speed,shift):
    v = obs.Witness()
    for i in range(-5,0):
        t = i/30
        f = dict(t=t,mark=[75.,100.,20.])
        assert v.read(t,[f],[f])['side'] is None
    expected = shift-speed*speed/(2*obs.GRAVITY)
    for i,t in enumerate((.080,.112,.160)):
        y = shift+speed*t+.5*obs.GRAVITY*t*t
        f = dict(t=t,mark=[75.,100.+1000*y,20.])
        scores = v.read(t+.005,[f],[f])
        for k in obs.METHODS:
            if i < (2 if k == 'fit' else 1):
                assert scores[k] is None
            else:
                assert scores[k] == pytest.approx(expected, abs=1.e-10)
    assert all(x is None for x in v.read(.23,[],[]).values())


def test_order_and_missing_view():
    v = obs.Witness()
    for i in range(7):
        t = .032*i
        f = dict(t=t,mark=[75.,100.+15.*max(0,i-4),20.])
        scores = v.read(t,[f],[])
    assert scores['side'] is not None and scores['mean'] is None
    with pytest.raises(ValueError):
        v.read(t,[],[])
    with pytest.raises(ValueError):
        v.read(t+.02,[f],[])
    with pytest.raises(ValueError):
        v.read(t+.04,[dict(f,t=t+.08)],[])


def test_relock_and_later_comparisons():
    r = dict(research=.09, bilateral=.10, locks=[.08], values={.10:{'side':.016},.133:{'side':0.}})
    assert score.together(r) == .10
    assert score.timings(r,'coincident')['side'] is None
    assert score.timings(r,'later')['side'] == .133
    r['locks'].extend([.095, .122])
    assert score.together(r) is None
    assert score.timings(r,'later')['side'] is None
    assert score.together(dict(r,locks=[],research=.2)) is None


@pytest.fixture(scope='module')
def cases():
    return score.load()[0]


def test_matches_earlier_study(cases):
    previous = prior.load()[0]
    for item in previous:
        ref = item['earlier']
        if ref['seed'] < 162600:
            continue
        r = cases[ref['seed'],ref['kind']]
        assert r['bilateral'] == ref['times']['both']
        assert score.together(r) == ref['times']['coincident']
        for k in ('ready','research'):
            assert r[k] == ref['times'][k]


def test_no_clock_origin_or_future_reads(cases):
    for r in cases.values():
        moved = []
        for line in r['reads']:
            row = {'read':line['read']+17.}
            for cam in ('side','wrist'):
                row[cam] = [dict(t=f['t']+17.,mark=f['mark']) for f in line[cam]]
            moved.append(row)
        other = score.trace(moved)
        for t,estimates in r['values'].items():
            assert estimates == pytest.approx(other[t+17.],abs=1.e-9)
        end = len(moved)//2
        assert score.trace(moved[:end]) == dict(list(other.items())[:end])


def test_identical_until_motion_break(cases):
    for seed in range(162600,162608):
        fast, swap = cases[seed,'fast'], cases[seed,'swap30']
        split = score.divergence(fast,swap)
        assert split['either']['image'] > .064
        for a,b in zip(fast['reads'],swap['reads'],strict=True):
            if a['read'] < split['either']['image']:
                assert a == b
        for k in ('drop','nudge'):
            r = cases[seed,k]
            other = dict(r,release=None,deadline=None)
            assert score.divergence(r,other)['either']['image'] is None
            assert score.timings(r,'now') == score.timings(other,'now')


def test_recompute_scores(cases):
    data = json.loads((score.ROOT/'results.json').read_bytes())
    for name,h in data['pins'].items():
        assert sha256(Path(name).read_bytes()).hexdigest() == h
    assert data['pairs'] == score.comparisons(cases)
    all_rows = list(cases.values())
    assert len(all_rows) == 96
    archive = [r for r in all_rows if r['kind'] != 'fast']
    fast = [r for r in all_rows if r['kind'] == 'fast']
    exact = [dict(r,kind='clone_'+r['kind'],release=None,deadline=None) for r in all_rows
             if r['kind'] in ('drop','nudge')]
    for k,group in dict(archive=archive,fast=fast,exact=exact,combined=all_rows).items():
        for mode,saved in data['report'][k].items():
            assert score.summary(group,mode) == saved
            for m in obs.METHODS:
                assert all(pair in saved['baseline']['false'] for pair in saved[m]['false'])
