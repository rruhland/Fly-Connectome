import numpy as np
from scripts.experimental import tt754_tolerance_course as P


def test_observation_likelihood_and_posterior_transfer():
    e = dict(miss=62.,shift=0.)
    paid = P.Memory('carry')
    lost = P.Memory('carry')
    assert paid.cutoff()==lost.cutoff()==55
    paid.update(e,True)
    lost.update(e,False)
    assert paid.cutoff()>55>lost.cutoff()
    clone = P.Memory('carry',paid.state())
    clone.update(e,False)
    assert clone.cutoff()==55
    assert clone.n==2 and paid.n==1
    assert clone.state()!=paid.state()
    assert P.Memory('reset').n==0


def test_award_charged_to_executed_estimate_and_frozen_unchanged():
    a,b,f = P.Memory('carry'),P.Memory('reset'),P.Memory('frozen')
    prior = f.state()
    a.update(dict(miss=70.,shift=12.),True)
    b.update(dict(miss=58.,shift=0.),True)
    np.testing.assert_allclose(a.logp,b.logp,rtol=0.,atol=1.e-14)
    f.update(dict(miss=70.,shift=12.),False)
    assert f.state()==prior
    b.update(dict(miss=121.,shift=11.),False)
    b.update(None,False)
    assert b.n==1


def test_long_stream_is_finite():
    m = P.Memory('carry')
    for j in range(1000):
        m.update(dict(miss=j%110,shift=10.),j%5!=0)
    assert np.isfinite(m.logp).all() and m.logp.max()==0.
    assert 35<=m.cutoff()<=75


def test_native_century_evidence_and_memory_continuity():
    from pathlib import Path
    from scripts.experimental.tt4_transfer_trial import _hash,_read
    v = _read(P.ROOT/'verified.json')
    assert all(_hash(Path(f))==digest for f,digest in v['pins'].items())
    a = _read(P.ROOT/'carry-00.json.gz')
    b = _read(P.ROOT/'carry-01.json.gz')
    w = _read(P.ROOT/'witness-00.json.gz')
    assert a['role']=='carry' and a['complete'] and a['end']==b['start']
    assert a['returns']==w['returns']==v['returns']==101
    assert w['source']==_hash(P.ROOT/'carry-00.json.gz')
    assert w['points'][0]['stats']['answered']==101
    assert w['controls']==len(a['points'][0]['actions'])==9763
    assert w['points'][0]['clearance']==v['clearance'] and v['clearance']['clear']
    assert v['clearance']['native_steps_and_final']==78103
    assert not v['clearance']['penetration_samples']
    memory = P.Memory('carry')
    for c in a['points'][0]['credit']:
        assert c['eligibility']['cutoff']==memory.cutoff()
        memory.update(c['eligibility'],c['legal'])
    assert memory.n==86 and memory.state()==a['end']


def test_complete_roles_and_first_divergences():
    from scripts.experimental.tt4_transfer_trial import _hash,_read
    f = P.ROOT/'summary.json'
    s = _read(f)
    c = _read(P.ROOT/'contrast.json')
    assert c['summary']==_hash(f)
    for name in P.ROLES:
        r = s['results'][name]
        assert len(r['scores'])==r['audit']['arm_fault']==24
        assert r['audit']['paid']==sum(r['scores'])==r['total']
        assert r['zeros']==0
        assert r['files']==[_hash(P.ROOT/f'{name}-{i:02}.json.gz') for i in range(24)]
    assert c['result']['frozen']['counts']==dict(both=10,other=1)
    assert c['result']['reset']['counts']==dict(both=5,other=1)
    assert s['motor'] and not s['learning']


def test_measured_delay_stops_on_first_eligible_frame():
    from scripts.experimental import tt755_slow_sight as S
    ticks = [None]*11+[dict(x=[0.,-1.53+.06*d,1.,0.,-3.6,1.]) for d in (9.,7.,6.,4.)]
    assert S.wait(ticks,6.)==3
