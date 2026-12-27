"""CL1687. Public learning, rate conversion, paired opportunities and reissue."""
import json

import numpy as np
import pytest

from scripts.continual import rally_transfer as fit, rally_transfer_native as run
from scripts.continual import rally_transfer_score as scoring
from scripts.continual import rally_transfer_reissue as replay
from scripts.continual import rally_transfer_heights as heights


@pytest.fixture(scope='module')
def trials():
    return run.read(run.OUT)


def test_budget_excludes_recovery_and_unobserved_future():
    limits = np.array([[.1]*5, [-2.]*5, [2.]*5])
    velocity = np.arange(1., 6.)*.01
    q = np.array([k*velocity for k in (0, 1, 2, 100, 500)])
    game = dict(points=[dict(obs=[[None,None,x] for x in q])],
                requests=[dict(tick=0,recovery=2,choice=dict(f=[0.,0.,.5]))])
    budgets, n = fit.learn([game],limits)
    assert n == 2
    np.testing.assert_allclose(budgets['learned'],velocity)
    np.testing.assert_allclose(budgets['rotated'],np.roll(velocity,2))
    game['requests'][0].update(recovery=4,choice=dict(f=[0.,0.,2/60]))
    assert fit.learn([game],limits)[1] == 2


def test_sources_and_budget(trials):
    assert all(run.digest(k)==v for k,v in trials['pins'].items())
    assert all(run.digest(k)==v for k,v in run.HASHES.items())
    games = run.read(run.PRACTICE)['games']
    limits = np.array(run.read(run.BASE)['limits'])
    budgets,n = fit.learn(games,limits)
    assert n == trials['count'] == 5198
    for k,v in budgets.items():
        np.testing.assert_array_equal(v,trials['budgets'][k])


def test_lateral_choice_is_from_model_scores():
    scores = np.arange(len(fit.meeting.SETTINGS),dtype=float)
    scores[-1] = -2.
    ids = fit.shortlist(scores)
    assert ids[0] == len(scores)-1
    assert len(set(fit.meeting.SETTINGS[ids,1])) == len(ids) == 3
    scores[0] = np.nan
    with pytest.raises(ValueError):
        fit.shortlist(scores)


def test_decode_uses_original_command_scale(trials):
    limits = np.array(run.read(run.BASE)['limits'])
    source = run.read(run.capture.ARCHIVE)['rows']
    for i,r in enumerate(trials['rows']):
        old = source[i//3]
        ref = np.array(old['ref']) + [r['offset'],0,0,0,0]
        for role in fit.ROLES:
            j = scoring.TOP[role]
            candidates = r['fits'][j-2:j-2+fit.CHOICES]
            assert candidates[0]['score'] == min(x['score'] for x in candidates)
            cap = np.array(trials['budgets'][role])
            trial = limits.copy()
            trial[0] = cap/.8
            actions = fit.meeting.decode(np.array([x['code'] for x in candidates]),
                60*(old['f'][2]+4/60),np.zeros((4,5)),ref,trial)
            u = np.array(r['rates'][j:j+3])
            np.testing.assert_allclose(u[:,:-4]*limits[0],actions[:,4:]*trial[0],atol=1.e-13)
            assert not u[:,-4:].any()
            path = ref + np.cumsum(u*limits[0],axis=1)
            assert np.all(path >= limits[1]-1.e-10) and np.all(path <= limits[2]+1.e-10)


def test_branches_and_decision(trials):
    report = json.loads(scoring.RESULTS.read_bytes())
    assert all(run.digest(k)==v for k,v in report['pins'].items())
    records,source = run.capture.archives()
    with np.load(run.STATES) as data:
        branches = scoring.detail(trials,records,source,data)
    assert branches == report['branches']
    assert len(branches) == 12 and report['graded'] == 1188
    assert not report['incomplete'] and report['advance'] == []
    assert all(v==report[k] for k,v in scoring.summary(branches).items())
    assert [(x['id'],x['offset']) for x in report['opportunities'] if x['pair']] == [(11882,-.5)]
    # Different preparations for opposite replies cannot be counted as a pair.
    for x in branches[-1]['arms'][1]:
        x['stable'] = False
    assert not any(x['pair'] for x in scoring.opportunities(branches))


def test_reissued_perturbations(trials):
    result = json.loads(replay.OUT.read_bytes())
    assert all(run.digest(k)==v for k,v in result['pins'].items())
    records,source = run.capture.archives()
    limits = np.array(source['limits'])
    for r,(i,k,where,sign) in zip(result['rows'],replay.schedule(),strict=True):
        record = records[i//3]
        trial = trials['rows'][i]
        args = record,trial,source['rows'][i//3],limits,k
        original = replay.movement(*args,'none',0)[0]
        u,_,_,j = replay.movement(*args,where,sign)
        d = (u-original)*limits[0]/replay.COUNT
        expected = np.zeros_like(u)
        if sign:
            expected[j:j+2,0] = sign*np.array([1.,-1.])
        np.testing.assert_allclose(d,expected,atol=1.e-12)
        assert (r['choice'],r['where'],r['sign']) == (k,where,sign)
        if not sign:
            assert r['legal'] == trial['tests'][0]['legal'][k]


def test_height_endpoints(trials):
    result = json.loads(heights.OUT.read_bytes())
    assert all(run.digest(k)==v for k,v in result['pins'].items())
    assert [r['um'] for r in result['rows']] == list(range(-1000,1001,50))
    for row in result['rows']:
        for t in row['trials']:
            assert t['hit'] or not t['legal']
            dz = row['um']/1.e6
            if dz in run.HEIGHTS:
                old = trials['rows'][t['i']]['tests'][run.HEIGHTS.index(dz)]
                assert t['legal'] == old['legal'][t['k']]
                assert t['hit'] == old['hit'][t['k']]


def test_grid_and_plot():
    from scripts.continual.rally_transfer_plot import plot
    rows = json.loads(heights.OUT.read_bytes())['rows']
    ordered = [(i,k) for i,choices in heights.CASES for k in choices]
    for row in rows:
        assert [(t['i'],t['k']) for t in row['trials']] == ordered
    tally = np.array([[t['legal'] for t in row['trials']] for row in rows])
    assert tally.sum(axis=0).tolist() == [0,26,34,41,23,1,41]
    assert [r['um'] for r in rows if not r['trials'][2]['legal']] == list(range(50,351,50))
    assert plot(rows) == (fit.ROOT/'heights.svg').read_text()
