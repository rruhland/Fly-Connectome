from pathlib import Path
import json

import numpy as np
import pytest

from scripts.continual import pair_leverage as job, pair_leverage_play as play
from scripts.continual import pair_leverage_audit as audit


@pytest.fixture(scope='module')
def saved():
    return [play.read(k+'.json.gz') for k in ('practice','bounds','play')]


def test_pulse_cancels_state_term_but_preserves_safety_channels():
    rng = np.random.default_rng(1622)
    x = rng.normal(size=(16,35))
    v = rng.integers(-8,9,size=(16,3))
    u = rng.integers(-34,35,size=(16,3))
    assert len(set(job.MENU))==136
    for i,(_,lag,duration,target) in enumerate(job.MENU):
        y = x.copy()
        job.pulse(y,2,i)
        lo,hi = 2+lag,2+lag+duration
        np.testing.assert_array_equal(x[:lo],y[:lo])
        np.testing.assert_array_equal(x[hi:],y[hi:])
        np.testing.assert_array_equal(x[:,:2],y[:,:2])
        part = y[lo:hi,2:].reshape(duration,3,11)
        assert not np.delete(part,[0,2,3],axis=-1).any()
        raw = (part[:,:,0]+part[:,:,2]*u[lo:hi]/24+part[:,:,3]*v[lo:hi]/8
               +.32*v[lo:hi]-.10*u[lo:hi])
        np.testing.assert_allclose(raw,target,atol=1.e-10)
        job.pulse(y,None,i)
        assert np.isfinite(y).all()


def test_same_observations_before_choice():
    def packet(n,ratio,period):
        return dict(effect=dict(n=n,request={},ratio=ratio),
                    choice=dict(ratio=ratio,period=period))
    frames = [packet(0,None,None),packet(1,.84,None),packet(1,.84,5.),packet(2,.84,5.)]
    table = dict(cue=0,actions=[0,1,2,3])
    for t in range(5):
        obs = frames[:t]
        times = job.cue_times(dict(frames=obs))
        assert times==[i if i<t else None for i in (1,2,3)]
        assert play.choose(table,'full',times,obs,.44)==(3 if t>1 else 0)
        assert play.choose(table,'full',times,obs,.44,True)==(2 if t>1 else 0)


def test_delay_assignment_keeps_final_gains():
    p = np.zeros(142)
    p[39:58:9] = [1.,.8,1.1]
    shape = np.arange(1,28).reshape(3,9)
    e = dict(p=[p])
    base, shoulder, distal = [job.response(e,k,shape)[31:58].reshape(3,9)
                              for k in ('desk','shoulder','distal')]
    np.testing.assert_array_equal(shoulder[1:],base[1:])
    np.testing.assert_array_equal(distal[0],base[0])
    a = np.vstack([shoulder[:1],distal[1:]])
    np.testing.assert_array_equal(a[:,-1],base[:,-1])
    np.testing.assert_array_equal(a[:,0],0.)
    np.testing.assert_allclose(a[:,1],.75*base[:,0])
    np.testing.assert_allclose(a[:,2:-1],.75*base[:,1:-2]+.25*base[:,:-3])


def test_frozen_choice_and_finite_family_counts(saved):
    practice,bounds,played = saved
    assert practice['tables']==played['tables']=={
        m:job.select(practice['rows'],m) for m in job.TABLES}
    assert job.ceiling(practice['rows'])==practice['stats']
    assert job.ceiling(bounds['rows'])==bounds['stats']['all']
    for r in practice['rows']+bounds['rows']:
        y = np.asarray(r['impacts'])
        assert y.shape==(136,2,4)
        powered = (y[:,:,0]>.05)&(y[:,:,1]>=.045)&(y[:,:,3]<r['deadline'])
        counts = np.cumprod(powered,axis=1).sum(1)
        np.testing.assert_array_equal(counts,np.minimum(2,r['scores']))
        index = np.array(r['changed'])
        after = (index>=0)&(y[0,0,3]>0)&((index+r['offset'])/30>y[0,0,3])
        assert np.flatnonzero(after).tolist()==r['after']
        assert np.all(y[after,0][:,[0,2,3]]==y[0,0,[0,2,3]])
        for j in np.flatnonzero(index>=0):
            cue,lag,_,_ = job.MENU[j]
            assert index[j]>=r['start']+r['times'][cue]+lag


def test_all_controls_rescore_and_keep_silent_offers(saved):
    practice,bounds,played = saved
    for data,key,stats in [(practice,'practice','practice'),(bounds,'screen','all')]:
        rows = played['rows'][key]
        assert play.report(rows)==played['stats'][stats]
        for r,b in zip(rows,data['rows'],strict=True):
            assert r['table']['base']['pitch']==b['base']
            assert r['direct']['hits']==b['scores'][r['direct']['action']]
            for m in play.MODES:
                item = r['table'][m]
                count = 0
                for v,z,_,t,_ in item['contacts'][1:]:
                    if v<=.05 or z<.045 or t>=r['deadline']:
                        break
                    count += 1
                assert item['hits']==count
                if r['start'] is None:
                    assert item['action']==0 and item['motion'] is None
                if item['action']:
                    cue = job.MENU[item['action']][0]
                    assert b['times'][cue] is not None
            if r['offer']==0:
                assert r['table']['full']['pitch']==r['table']['reset']['pitch']


def test_recompute_common_action_bound_and_hashes(saved):
    practice,bounds,played = saved
    extra = json.loads((job.ROOT/'audit.json').read_bytes())
    for source in (practice,bounds,played,extra):
        assert job.src.pins(list(map(Path,source['pins'])))==source['pins']
    for k,d in [('practice',practice),('screen',bounds)]:
        result = audit.inspect(d['rows'])
        assert json.loads(json.dumps(result))==extra['stats'][k]
        assert result['shared']['common']<=result['shared']['by_body']<=result['shared']['bound']
