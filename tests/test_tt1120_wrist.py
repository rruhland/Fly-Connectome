"""Moving single-camera flight recovery and historical pilot receipts."""
from pathlib import Path

import numpy as np

from scripts.experimental import tt1124_wrist_transfer as J
from scripts.experimental.tt18_view import CameraFit
from scripts.experimental.tt19_view_full_game import digest_json
from scripts.experimental.tt29_vision import Sighting
from scripts.experimental.tt4_transfer_trial import _hash, _read

H, P = J.P, J.P.P
R, A, C = P.R, P.A, P.C


def test_bounce_between_moving_monocular_exposures():
    arc = R.Arc()
    center = np.array([.11,-.69,arc.prior.height])
    v = np.array([.22,-4.45,-2.7])
    heights = []
    for k in range(11):
        t = k/30
        elapsed = t-.19
        x = R.advance(center,v if elapsed<0. else v*arc.prior.ratio,elapsed)
        cam = CameraFit(np.array([.12*np.sin(10*t),-1.98,1.1]),np.array(
            [[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]]),265.,384,288)
        u = cam.project(x[:3])[:2]
        distance = np.linalg.norm(x[:3]-cam.eye)
        slant = np.linalg.norm(cam.ray(u))
        radius = R.BALL_RADIUS*cam.focal*slant**1.5/distance
        uv = u + (u-cam.center)*(radius/cam.focal)**2/slant
        arc.update(t,cam,Sighting(uv,radius,False,round(np.pi*radius**2)))
        if k>=5:
            y = arc.read(t,None)
            assert y is not None
            np.testing.assert_allclose(y[:3],x[:3],atol=.003)
            np.testing.assert_allclose(y[3:],x[3:],atol=.05)
            heights.append(y[5])
    assert heights[0]<0.<heights[1]
    assert arc.read(.60,None) is None


def test_original_replay_and_optical_change():
    records = _read(A.RECORDS)
    assert records['protocol']==_hash(A.PLAN)
    assert _read(A.ROOT/'summary.json')['records']==_hash(A.RECORDS)
    old = _read(A.SOURCE)['records']
    assert [r['rgb'] for r in records['runs'][10:]]==[r['rgb'] for r in old]
    assert [r['grade'] for r in records['runs'][10:]]==[r['trace'] for r in old]
    expected = _read(P.GRADES)['results']
    for key in ('audit','live'):
        indices = _read(A.PLAN)[key]
        rows = [row for i in indices for row in P.evaluate(records['runs'][i])]
        result = C.evaluate(rows)
        assert result==expected[key]
        before,after = result['wrist'],result['rebound']
        assert before['incoming']<after['incoming']==after['n']
        assert after['velocity_mps'][1] < before['velocity_mps'][1]/10


def test_earlier_practice_only_and_odd_propagation():
    assert _read(H.PLAN)['calibration']==[0,1]
    data = _read(H.FIT)
    assert data['protocol']==_hash(H.PLAN) and data['samples']==7
    runs = _read(A.RECORDS)['runs']
    slots = 0
    rows = []
    for g in runs[2:10]:
        sensor = H.Readout()
        for row in g['grade']:
            t = row['t']
            packet = A.unpack(g['packets'][t//2]) if not t%2 else (None,None)
            old = row['estimates']['wrist']
            y = sensor.step(t,*packet,None if old is None else np.array(old))
            if t%2 and sensor.last is not None:
                np.testing.assert_array_equal(y,R.advance(previous[:3],previous[3:],1/60))
                slots += 1
            previous = y
            rows.append(dict(estimates=dict(wrist=old,phase=None if y is None else y.tolist()),
                             evaluation=row['evaluation']))
    assert slots>20
    assert C.evaluate(rows)==_read(H.GRADES)['audit']


def test_historical_live_receipts():
    H.checked()
    for module,expected in [(P,[2,2,0,2,0,2]),(H,[2]*6)]:
        data = _read(module.LIVE)
        summary = _read(module.ROOT/'summary.json')
        assert data['protocol']==summary['protocol']==_hash(module.PLAN)
        assert summary['matched']==_hash(module.GRADES)
        assert data['registration']==_read(C.START)
        assert [r['score'] for r in data['records']]==expected
        assert summary['advance']==(module==H)
        for r in data['records']:
            assert all(v==(-1)**k for k,(_,v) in enumerate(r['awards']))
            assert r['score']==sum(v==1 for _,v in r['awards'][1:])


def test_carried_history_and_independent_reissue():
    deck,test = J.checked()
    assert test==list(range(8))
    report = _read(J.ROOT/'summary.json')
    assert report['protocol']==_hash(J.PLAN)
    assert all(_hash(Path(f))==h for f,h in report['pins'].items())
    state = _read(J.L.player.DEFAULT)
    old,new = [],[]
    rows = _read(P.LIVE)['records']+_read(H.LIVE)['records']
    for i in test:
        prior = _read(J.T.path('wrist',i))
        old.append(min(J.T.match.verify_stream(prior,deck,i),J.CAP))
        game = _read(J.path(i))
        assert game['before']==digest_json(state)
        state = game['end']
        count = 0
        for j,r in enumerate(game['points']):
            assert (r['card'],r['shot'])==J.T.match.serve(deck,i,j)
            count += sum(v==1 for _,v in r['awards'][1:])
            assert r['capped']==(count==J.CAP)
        assert game['returns']==count<=J.CAP
        new.append(count)
        rows.extend(game['points'])
    assert report['stock']==J.stats(old) and report['rebound']==J.stats(new)
    replay = _read(J.ROOT/'replay.json')
    assert replay['protocol']==_hash(J.PLAN)
    assert replay['controls']==sum(len(r['actions']) for r in rows)
    for row,verified in zip(rows,replay['rows'],strict=True):
        assert verified['sha256']==_hash(Path(verified['source']))
        assert row['events']==verified['events'] and row['score']==verified['score']
