"""CL1751. Public timing, learning, native prefixes and independent counts."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import track_age as learner, track_age_score as score
from scripts.continual.track_age_score import run, screen, ROOT, grade


@pytest.fixture(scope='module')
def forecasts():
    return json.loads((ROOT/'screen.json').read_text())


@pytest.fixture(scope='module')
def roster():
    return screen.games()


def test_acquisition_order(forecasts, roster):
    assert all(screen.digest(p)==h for p,h in forecasts['pins'].items())
    rows = list(screen.schedule(roster))
    assert rows==forecasts['rows']
    assert forecasts['advance']
    assert screen.evaluate(rows)=={k:v for k,v in forecasts.items() if k not in ('pins','rows')}
    n = m = 0
    for r in rows:
        if 'decisions' in r:
            d = r['decisions']
            assert d['early']['n']==n and d['omit']['n']==m
            assert not r['earlier'] and r['age']<=4
        if 'credit' in r:
            n += 1
            m += int(not r['earlier'])
    assert (n,m)==(174,19)


def test_age_offset_and_later_packets(forecasts,roster):
    a = next(r for r in forecasts['rows'] if r['earlier']>5 and 'credit' in r)
    g = roster[a['i']]
    t = a['t']
    r = next(r for r in g['requests'] if r['tick']==t)
    f = np.array(r['choice']['f'])
    track = [o[1] for p in g['points'] for o in p['obs']][:t+5]
    before = deepcopy(track)
    pair,delay = learner.window(track,a['age'],f,r['revision']['gain'])
    assert track==before and delay==a['age']-4
    # Wiping the part after the synthetic fourth-plus-four observation cannot
    # change the synthetic example.
    track[-delay:] = [None]*delay
    alt,_ = learner.window(track,a['age'],f,r['revision']['gain'])
    for x,y in zip(pair,alt,strict=True):
        np.testing.assert_array_equal(x,y)
    label = r['revision']['later']
    shifted = learner.shifted(label,delay)
    assert shifted[2]-label[2]==pytest.approx(delay/60)
    assert learner.credit(pair,shifted)==a['credit']
    assert pair[-1][-1]==pytest.approx(4/12)
    track[-delay-1] = None
    assert learner.window(track,a['age'],f,r['revision']['gain'])[0] is None


def test_missing_and_empty():
    assert learner.window([],10,None,0)==(None,6)
    model = learner.Competition()
    pair = (np.ones(6),np.zeros(6),np.ones(14))
    first = model.predict(pair)
    assert first['n']==0 and first['forecast']==0 and not first['use']
    model.add(pair,np.zeros(6))
    assert model.predict(pair)['n']==1 and first['n']==0


def test_score_before_write():
    rng = np.random.default_rng(1751)
    model = learner.Competition()
    for _ in range(24):
        pair = (rng.normal(size=6),rng.normal(size=6),rng.normal(size=14))
        model.add(pair,rng.normal(size=6))
    x,y = map(np.asarray,zip(*model.samples))
    z = np.linalg.solve(9*np.eye(14)+x.T@x,pair[2])
    for rotated in (False,True):
        result = model.predict(pair,rotated)
        target = np.roll(y,12) if rotated else y
        assert result['forecast']==pytest.approx(z@x.T@target)
        assert result['cost']==pytest.approx(np.sqrt(z@pair[2]))
        assert result['use']==(result['forecast']>result['cost'])


@pytest.fixture(scope='module')
def active():
    data = run.read(run.PATH)
    result = json.loads(score.RESULT.read_text())
    for record in (data,result):
        assert all(screen.digest(p)==h for p,h in record['pins'].items())
    assert result['blocked']==data['blocked']
    return data,result


def test_reactive_prefixes_and_counts(active,roster):
    data,result = active
    n = result['n']
    assert 0<n<=24 and len(result['rows'])==n
    for row in data['rows']:
        base = roster[row['i']]
        g = base if row['source']=='ordinary' else data['branches'][row['source']]
        assert g['points'][-1]['reason']=='arm_fault'
        assert grade.compare(g,base)['first']==row['first']
        assert grade.judge(g)['awards']==g['returns']
        if row['i']<n:
            r = result['rows'][row['i']]
            assert r['scores'][row['role']]==g['returns']
            assert r['scores']['ordinary']==base['returns']


def test_aggregate_credit(active):
    _,result = active
    for role in ('ordinary','omit'):
        changes = [r['vs'][role] for r in result['rows']]
        summary = grade.summarize(changes)
        assert all(v==result['comparisons'][role][k] for k,v in summary.items())
        assert summary['total']==summary['direct_gain']-summary['direct_loss']+summary['later']
        assert summary['total']==result['scores']['early']['total']-result['scores'][role]['total']


def test_one_lesson_per_previous_track(active):
    _,result = active
    for examination in result['checks'].values():
        n = [r['n'] for r in examination['decisions']]
        assert n==sorted(n)
        assert all(i<=examination['labels'] for i in n)
        assert all(r['age']<=4 and r['leg']>=2 for r in examination['decisions'])


def test_exchange_and_chart(active):
    from scripts.continual.track_age_plot import plot
    _,result = active
    assert (ROOT/'rallies.svg').read_text()==plot(result)
    for swap in result['exchange']:
        row = result['rows'][swap['i']]
        for key,role in [('early_to_original','ordinary'),('original_to_early','early')]:
            item = swap[key]
            if item['first_mismatch'] is None:
                assert item['reproduced']==row['scores'][role]
            else:
                assert item['reproduced'] is None


def test_independent_native_replay(active):
    data,_ = active
    witness = json.loads((ROOT/'witness.json').read_text())
    assert all(screen.digest(p)==h for p,h in witness['pins'].items())
    assert {'15-early','6-early'}<=witness['proofs'].keys()
    for key,proof in witness['proofs'].items():
        trial = data['branches'][key]
        grade.judge(dict(trial,proof=proof))
        assert proof[-1]['count']['closing']==trial['returns']


def test_matched_lesson_age(active):
    _,results = active
    lesson = json.loads((ROOT/'lesson.json').read_text())
    assert all(screen.digest(p)==h for p,h in lesson['pins'].items())
    decisions = results['checks']['early']['decisions']
    assert lesson['paired']+len(decisions)==results['checks']['early']['labels']
    for row,d in zip(lesson['rows'],decisions,strict=True):
        controls = row['decisions']
        assert controls['by_age']['n']==controls['by_cue']['n']
        assert controls['by_age']==controls['early']
        assert controls['early']['use']==d['use']
        assert row['errors']==d['errors']
    assert lesson['scores']['by_cue']['selected']==[]
    assert lesson['scores']['by_age']['mae']<lesson['scores']['by_cue']['mae']
