"""CL1707. Check history reconstruction, next-read alignment and transfer decisions."""
import json
import numpy as np
import pytest

from scripts.continual import interleaved_pitch as model, interleaved_pitch_score as score
from scripts.continual import interleaved_pitch_handoffs as handoffs


@pytest.fixture(scope='module')
def trials():
    return score.read(score.TRIALS)


@pytest.fixture(scope='module')
def old():
    return score.read(score.OLD)['rows']


@pytest.fixture(scope='module')
def result():
    return json.loads(score.RESULTS.read_bytes())


def test_sources(trials,result):
    assert score.digest(model.ROOT/'PROTOCOL.md')==model.LOCK
    assert score.digest(handoffs.PLAN)==handoffs.LOCK
    for d in [trials,result,json.loads(handoffs.OUT.read_bytes())]:
        assert all(score.digest(p)==v for p,v in d['pins'].items())


def independent(prior,du,q):
    # One innovation at a time, same sequential update as drive_loop.cpp.
    w = prior[:24].copy()
    p = prior[24:].reshape(24,24).copy()
    x = np.zeros((3,8))
    for u,change in zip(du,np.diff(q,axis=0),strict=True):
        x[:,1:] = x[:,:-1].copy()
        x[:,0] = u
        for k in range(3):
            a = np.zeros(24)
            a[8*k:8*(k+1)] = x[k]
            b = p@a
            gain = b/(1.+a@b)
            w += gain*(change[k]-w@a)
            p -= np.outer(gain,b)
    return np.r_[w,p.ravel()]


def test_rounded_bounce_histories():
    for path in model.SOURCE:
        episodes = list(model.practice(path))
        assert len(episodes)==6
        prior = model.initial()
        for _,du,q in episodes:
            assert len(du)==len(q)-1
            np.testing.assert_array_equal(q/model.STEP,np.rint(q/model.STEP))
            ref = independent(prior,du,q)
            after = model.update(prior,du,q)
            np.testing.assert_allclose(after,ref,atol=1.e-9,rtol=0)
            prior = after


def test_paired_native_intervals_do_not_use_next_read():
    limits = np.array([[.1]*5,[-1.]*5,[1.]*5])
    ref = np.zeros(5)
    u = np.array([[0.,.2,.3,.4,0.]]*10)
    q = np.deg2rad(model.STEP*np.arange(50).reshape(10,5))
    args = 2,np.array([0.,0.,3./60.]),ref,limits
    du,enc = model.receipts(*args,u,q)
    np.testing.assert_allclose(du,np.rad2deg([[.04,.06,.08]]*2))
    np.testing.assert_array_equal(enc,np.array([[1,2,3],[11,12,13],[21,22,23]])*model.STEP)
    u[4:] = -.8
    q[5:] = .1
    a,b = model.receipts(*args,u,q)
    np.testing.assert_array_equal(du,a)
    np.testing.assert_array_equal(enc,b)
    np.testing.assert_allclose(model.update(model.initial(),du,enc),
                               independent(model.initial(),du,enc),atol=1e-9,rtol=0)
    with pytest.raises(ValueError):
        model.update(model.initial(),du,enc[:-1])


def test_multiplier_bounds_and_axes():
    states = np.repeat(model.initial()[None],6,axis=0)
    states[1:, :24] = 0.
    states[1:, 0] = 1.6
    states[1:, 8] = .4
    states[1:, 16] = -.2
    rate = np.array([.3,-.2,.1,-.1,.5])
    corrected = model.command_rate(states,rate)
    np.testing.assert_array_equal(corrected[0],rate)
    np.testing.assert_allclose(corrected[1:],np.tile([.3,-.2,.13,-.15,.5],(5,1)))


def test_history_and_replay(trials,result,old):
    rows = score.replay(trials,old)
    assert len(rows)==228
    assert rows==result['rows']
    stats,advance = score.score(rows)
    assert (stats,advance)==(result['stats'],False)
    assert [v['index'] for v in trials['exposures']]==[0,37,113,160]
    for r,v in zip(trials['rows'],old,strict=True):
        n = v['steps'][2]
        assert r['legal'][0]==v['wins'][0][2]
        assert r['hit'][0]==v['hit'][2]
        assert r['q'][0]==v['q'][2][:n]
        assert r['rates'][0][:n]==v['rates'][2][:n]
        for j,t in enumerate(r['shifts'],1):
            assert t[0]==v['wins'][j][2]


def test_nominal_changes(result):
    rows = result['rows']
    assert result['checks']==1416
    assert all(len(set(r['legal'][1:6]))==1 for r in rows)
    lost = [r for r in rows if r['legal'][0] and not r['legal'][1]]
    assert len(lost)==1 and (lost[0]['id'],lost[0]['leg'])==(3118,2)
    assert lost[0]['stable'][0] and all(s[1] for s in lost[0]['shifts'])
    assert all(r['excursion'][2]>1e-12 for r in rows)
    assert all(r['stable'] is None for r in rows if len(set(r['legal']))==1)


def test_handoffs(trials,old):
    records = handoffs.analyze(trials,old)
    assert records==json.loads(handoffs.OUT.read_bytes())['records']
    assert sum(v['test_table']['worse'] for v in records)==227
    assert sum(v['test_next_bounce']['worse'] for v in records[:-1])==18
    assert records[-1]['test_next_bounce'] is None
    assert sum(v['table']['n'] for v in records)==4435
    assert sum(v['bounce']['n'] for v in records)==1301


def test_plot():
    from xml.etree import ElementTree
    from scripts.continual import interleaved_pitch_plot as plot
    text = plot.plot(json.loads(handoffs.OUT.read_bytes())['records'])
    ElementTree.fromstring(text)
    assert text==plot.SVG.read_text()
