import numpy as np

from scripts.experimental import tt768_slow_games as G
from scripts.experimental.tt4_transfer_trial import _read,_hash

L,D,P = G.L,G.L.D,G.P


def test_slow_detection_uses_incoming_public_velocity():
    assert not L.trigger(None)
    assert not L.trigger([0.,-.8,.9,0.,3.,-.5])
    assert not L.trigger([0.,-.8,.9,0.,-4.,-.5])
    assert L.trigger([0.,-.8,.9,0.,-3.,-.5])


def test_field_time_and_command_parity_on_first_live_reception():
    r = _read(L.ROOT/'shot-18.json.gz')
    m = D.Field()
    move = G.Movement(m,P.Memory('frozen'))
    h = r['history']
    assert r['case']['first'] and not r['case']['paid'] and r['replay']['legal']
    assert len(r['tape'])==24
    for j,u in enumerate(r['tape'],6):
        b = h[14+j]
        out = move.step(j,b['x'],np.array(b['q']),np.array(h[13+j]['q']),np.array(b['ref']),m.limits)
        assert out.tolist()==u
        assert abs(out).max()<=.8 and out[5]==0.
        assert move.choice['release']==(r['release'] if j>=r['release'] else None)
    assert 10<=move.slow.release<=20


def test_feedback_field_retains_first_trigger_examples():
    fit = _read(D.ROOT/'fit.json')
    assert _hash(D.BANK)==fit['bank']
    assert fit['protocol']==_hash(D.PLAN)
    with np.load(D.BANK) as b:
        assert b['d'].shape==(fit['samples'],10,5)
        assert np.all(b['x'][:,4]<-.85)
        assert fit['samples']>15*fit['n']
    s = _read(L.ROOT/'summary.json')
    assert s['protocol']==_hash(L.PLAN)
    for f,h in s['files'].items():
        assert _hash(L.ROOT/f)==h
    assert len(s['files'])==19
    assert s['stats']['lost']==0 and s['stats']['saved']==8


def test_settling_profiles_keep_same_reference():
    from scripts.experimental import tt769_anticipatory_settling as S
    h = [dict(ref=np.zeros(6)) for _ in range(15)]
    h[14] = dict(ref=np.array([.1,-.12,.08,.02,-.03,0.]))
    stride = np.ones(6)*.05
    tape = [h[14]['ref']/stride/8]*8
    v = S.profiles(h,tape,(stride,-np.ones(6),np.ones(6)))
    assert v.shape==(4,8,6)
    np.testing.assert_allclose(v[2],v[3,::-1])
    assert np.max(np.abs(v))<=.8 and not v[:,:,-1].any()
