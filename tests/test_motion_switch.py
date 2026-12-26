import gzip
import json
from itertools import product

import numpy as np
import pytest

from scripts.continual import motion_switch as job, motion_switch_score as score


@pytest.fixture(scope="module")
def data():
    with gzip.open(job.ROOT/'results.json.gz') as f:
        return json.load(f)


def test_choose_uses_preupdate_error_and_recency_tiebreak():
    x = np.ones((job.WINDOW,3))*job.STEP
    q = np.vstack([np.zeros(3),x.cumsum(axis=0)])
    base = np.zeros(600)
    perfect = base.copy()
    perfect[:24:8] = 1.
    # The first model is exact. No answer based on fresh or recent can fit it.
    d = job.choose([perfect,base],base,q,x)
    assert d['models']==[1,-1,0] and d['full']==0 and d['short']==1
    np.testing.assert_allclose(d['costs'], [15*job.STEP,15*job.STEP,0])
    tie = job.choose([perfect,perfect],perfect,q,x)
    assert tie['full']==tie['short']==1
    fresh = job.choose([],base,q,x)
    assert fresh['models']==[-1] and fresh['full']==fresh['short']==-1


def test_rebuild_preserves_prefix_rates_and_future_inputs():
    x = np.arange(35*8,dtype=float).reshape(8,35)
    origin = np.array([12,-7,9])
    rates = np.array([[3,1,-2],[1,1,0],[0,3,1],[-1,0,-1],[-3,1,-2]])
    pitch = np.vstack([origin,origin+rates.cumsum(axis=0)])
    locked = job.lock(x,pitch)
    np.testing.assert_array_equal(locked[:,:2],x[:,:2])
    np.testing.assert_array_equal(locked[5:],x[5:])
    assert not locked[:5,2:].reshape(5,3,11)[:,:,1:].any()
    actual = locked[:5,2::11]+.32*np.vstack([np.zeros(3),rates[:-1]])-.10*(pitch[:-1]-origin)
    np.testing.assert_allclose(actual,rates,atol=1.e-12)


def test_constant_cases_match_prior_and_switched_prefixes_are_causal(data):
    old = json.loads(gzip.decompress((job.previous.ROOT/'results.json.gz').read_bytes()))
    key = lambda r:(r['player'],r['panel'],r['group'])
    ref = {(key(r),r['arm']):r for r in old['rows']}
    assert len(data['rows'])==432
    prefixes = {}
    for r in data['rows']:
        first,mid,last = r['layout']
        if first==mid==last:
            for a,b in zip(r['events'],ref[key(r),first]['events'],strict=True):
                for name in ('tape','scores','motion'):
                    assert a[name][:len(job.previous.MODES)]==b[name]
        for i,e in enumerate(r['events']):
            tag = key(r),tuple(r['layout'][:1+i//2]),i
            assert prefixes.setdefault(tag,e)==e
            if e['start'] is None:
                assert e['choices'] is None and not any(e['scores'])
                continue
            active = sum(p['start'] is not None for p in r['events'][:i])
            for choice in e['choices']:
                assert sorted(choice['models'])==list(range(-1,active))
                assert choice['short'] in choice['models'][:2]
            full, restricted = e['tape'][-2:]
            end = e['start']+job.WINDOW
            assert full[:end]==restricted[:end]
            c = e['choices'][1]
            if c['full']==c['short']:
                assert full==restricted
            if active==0:
                assert full==e['tape'][0]==e['tape'][1]==e['tape'][2]
    assert len(prefixes)==16*2*(3+9+27)
    assert job.report(data['rows'])==data['stats']


def test_exact_crossing_and_same_trajectory_forecasts(data):
    audit = json.loads((job.ROOT/'audit.json').read_bytes())
    assert data['modes']==list(job.MODES)
    for player in job.trial.PLAYERS:
        rows = [r for r in data['rows'] if r['player']==player]
        assert {tuple(r['layout']) for r in rows}==set(product(job.trial.ARMS,repeat=3))
        pairs = list(score.matching(rows))
        assert len(pairs)==48
        for a,b in pairs:
            assert a['layout'][1:]==b['layout'][1:] and len(set(b['layout']))==3
        table = audit['players'][player]
        assert score.compare(pairs)==table['assignment']
        for key in ('return','novel'):
            assert data['stats'][player][key]['offers']==96
            records = table[key]['records']
            assert len(records)==84
            assert score.summary(records)==table[key]['summary']
            for x in records:
                if not x['older']:
                    assert x['full']==x['restricted']


def test_reissued_motion_bounds_and_all_axis_hold_distance(data):
    """Read nominal optics and recheck each distinct evaluated pitch trajectory."""
    fit = job.trial.shape.ROOT / 'results.json'
    shape = np.array(json.loads(fit.read_bytes())['fits']['shape'])
    source = {(e['panel'],e['r']['seed']):e
              for h in job.motor.histories([],True) for e in h}
    cache = {}
    for row in data['rows']:
        for event in row['events']:
            e = source[row['panel'],event['seed']]
            arm = row['layout'][event['offer']//2]
            start,stop = event['start'],e['stop']
            if start is None:
                continue
            for pitch, motion in zip(event['tape'],event['motion'],strict=True):
                key = row['panel'],event['seed'],arm,np.asarray(pitch,dtype=np.int8).tobytes()
                if key not in cache:
                    p = job.trial.response(e['r']['params'],shape,arm)
                    u = e['tape'].copy()
                    u[:,1:4] = pitch
                    assert abs(u).max()<=34 and abs(np.diff(u,axis=0)).max()<=8
                    assert abs(u[:,1:4]-e['origin']).max()<=34
                    accel = np.diff(u[start-2:stop,1:4],n=2,axis=0)
                    assert (abs(accel)<=e['x'][:,:1]).all()
                    assert np.all(u[stop:]==u[stop-1])
                    assert abs(u[stop-1]-u[stop-2]).max()<=4
                    # Include the nonpitch history in the Euclidean path length.
                    q = job.audit.archive.measured(p,u)[stop:stop+16]
                    assert q.shape==(16,5)
                    cache[key] = sum(np.linalg.norm(x) for x in np.diff(q,axis=0))
                assert abs(cache[key]-motion['hold_deg'])<1.e-10


def test_pins_cover_sources_and_secondary_audit(data):
    from pathlib import Path
    audit = json.loads((job.ROOT/'audit.json').read_bytes())
    for manifest in (data['pins'], audit['pins']):
        assert job.src.pins([Path(name) for name in manifest])==manifest
    assert str(job.ROOT/'results.json.gz') in audit['pins']
