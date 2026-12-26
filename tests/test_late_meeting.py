"""CL1634. Recompute scores, command paths and matched gates without MuJoCo."""
import json

import numpy as np
import pytest

from scripts.continual import late_meeting as model,late_meeting_drive as drive
from scripts.continual import late_meeting_score as score
from scripts.continual.late_meeting_capture import ROOT,SOURCE,history,digest


@pytest.fixture(scope='module')
def source():
    return history.load(ROOT/'trials.json.gz')


def test_joins_and_releases():
    limits = np.array([[.086]*5,[-1.7]*5,[1.7]*5])
    prefix = np.array([[.15]*5]+[[.3]*5]*3)
    codes = np.array([[.27]*5+[.01]*5+[1.]])
    ref = np.zeros(5)
    rates = model.decode(codes,28.,prefix,ref,limits)[0]
    np.testing.assert_array_equal(rates[:4],prefix)
    np.testing.assert_allclose(np.sum(rates[:29],axis=0)*limits[0],codes[0,:5],atol=1.e-12)
    np.testing.assert_allclose(rates[34:],0.,atol=1.e-12)
    high = model.decode(codes*100,28.,prefix,ref,limits)
    assert np.max(abs(high))<=.8


def test_reconstruct_first_study(source):
    archive = history.load(SOURCE)['rows']
    report = json.loads((ROOT/'results.json').read_text())
    assert all(digest(k)==v for k,v in report['pins'].items())
    actual = score.summarize(source['rows'],archive)
    assert actual=={k:report[k] for k in actual}
    assert actual['n']==12 and actual['protected']==5 and actual['misses']==6
    assert actual['diagnostic']['wins']==[] and len(actual['diagnostic']['touches'])==5
    assert actual['scores']['selected']['hit']==8
    assert actual['scores']['selected']['legal_losses']==[]
    for row in source['rows']:
        rates = np.asarray(row['rates'])
        base = rates[0]
        assert rates.shape==(73,72,5)
        assert (rates[:,:4]==base[:4]).all() and np.max(abs(rates))<=.8
        assert row['best']==np.argmin(row['scores'])+1
        assert row['selected']==(row['best'] if row['radius']>.055 else 0)
        assert row['checked_ticks']>=20
        q = np.stack([a[:5] for a in row['q']])
        assert (q==q[:1]).all()
        derived = model.decode(np.asarray(row['codes']),60*row['f'][2],base[:4],
                               np.array(row['ref']),np.asarray(source['limits']))
        np.testing.assert_array_equal(derived,rates[1:])


def test_donor_excludes_sibling():
    item = dict(id=10,hits=[[False]],wins=[[False,True]]*3,
                f=[0.]*6,scores=[0.],codes=[[1.]*11],prior_code=[0.]*11)
    assert score.trial.donor([item],dict(item)) is None
    d = score.trial.donor([item,dict(item,id=20)],item)
    assert d[:3]==(0.,20,1)


def test_drive_controls(source):
    data = history.load(ROOT/'drive.json.gz')
    np.testing.assert_array_equal(drive.GRID,data['grid'])
    assert not drive.GRID[drive.ZERO].any()
    for row,old in zip(data['rows'],source['rows'],strict=True):
        assert row['id']==old['id'] and row['offset']==old['offset']
        for mode in ('late','immediate'):
            if mode not in row:
                continue
            result = row[mode]
            ref = np.array(old['ref'])
            rates = np.array(old['rates'])
            c = np.array(old['codes'][old['best']-1])
            choices = drive.movements(rates[0],ref,c,np.array(source['limits']),60*old['f'][2],mode)
            assert choices.shape==(105,72,5) and np.max(abs(choices))<=.8
            if mode=='late':
                assert (choices[:,:4]==rates[0,:4]).all()
                np.testing.assert_array_equal(choices[drive.ZERO],rates[old['best']])
            wins = np.array(result['wins'])
            assert not (wins&~np.array(result['hit'])).any()
            stable = wins.copy()
            ids = result['indices']
            np.testing.assert_array_equal(ids,np.unique(np.r_[drive.ZERO,np.flatnonzero(wins)]))
            stable[ids] &= np.all(result['checks'],axis=0)
            assert stable.tolist()==result['stable']
            assert result['selected']==drive.choose(stable,wins)
            for case in result['cases'].values():
                np.testing.assert_array_equal(case['rates'],choices[case['index']])


def test_native_routes_and_full_reissue():
    data = history.load(ROOT/'drive.json.gz')
    routes = json.loads((ROOT/'routes.json').read_text())
    verification = json.loads((ROOT/'verification.json').read_text())
    for item in (routes,verification):
        assert all(digest(k)==v for k,v in item['pins'].items())
    assert routes['grades']==3174
    assert all(row['late']['hit']==row['immediate']['hit'] for row in data['rows'])
    misses = [row for row in data['rows'] if row['offset']==0]
    for mode in ('late','immediate'):
        assert sum(sum(row[mode]['hit']) for row in misses)==287
        assert not any(any(row[mode]['wins']) for row in misses)
    assert verification['requested']==len(verification['verified'])==2
    for shot in verification['verified']:
        assert shot['matched'] and shot['hit'] and not shot['legal']
        last = shot['events'][-1]
        assert last['reason']=='floor' and last['winner']==-1 and last['ball'][1]<0
        route, = [row for row in routes['rows'] if row['id']==shot['id'] and not row['offset']]
        departure, = [e for e in shot['events'] if e.get('collider')=='learner_racket']
        np.testing.assert_allclose(route['late']['center_velocity'],departure['velocity'],atol=1.e-8)
        assert 75.<route['late']['center_radius_mm']<76.
