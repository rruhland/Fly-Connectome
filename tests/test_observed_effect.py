import numpy as np
from scripts.continual import observed_effect_score as s


def test_reissue_measurement_and_gate():
    d = s._read(s.ROOT/'results.json')
    assert all(s.digest(k)==v for k,v in d['pins'].items())
    assert s.assess(d['coverage'],d.get('later',{}).get('mse'))==d['decision']
    assert len(d['audit'])==81
    assert sum(v['visible'] for v in d['audit'])==d['coverage']['visible']
    if d['decision']['read']:
        assert s.model.score([v for v in d['predictions'] if v['i']>=12])==d['later']


def test_no_self_label():
    q = np.array([.1,1.,.4,.2,-3.,0.,-1.])
    a = np.ones(10)
    model = s.model.Readout()
    early = model.observe(q,a,-a,np.array([0.,3.,1.]),False)
    assert not np.any(early)
    again = model.observe(q,a,-a,np.array([0.,0.,0.]),True)
    assert np.all(again[:,1]>2.) and not np.any(again[:,0])
    assert model.compile().shape==(8,10)


def test_stop_if_time_order_or_observation_gate_fails():
    v = dict(visible=50,median=.1,mismatch=0)
    assert s.assess(v,[4.,2.,3.])['play']
    assert not s.assess(v,[4.,2.,1.])['play']
    assert not s.assess(dict(v,mismatch=1),[4.,2.,3.])['play']
    assert not s.assess(dict(v,visible=39),[4.,2.,3.])['read']


def test_held_baseline_and_credit_support():
    from scripts.continual import observed_effect_held as held
    d = s._read(s.ROOT/'held_results.json')
    assert all(s.digest(k)==v for k,v in d['pins'].items())
    assert held.assess(d['groups'])==d['passed']
    trials = s._read(s.ROOT/'held.json.gz')
    assert all(s.digest(k)==v for k,v in trials['pins'].items())
    baseline = s._read(s.trial.ROOT/'case-1.json.gz')
    for v,b in zip(trials['rows'],baseline['rows'],strict=True):
        assert v['outcomes'][0]==b['outcomes'][0]
        assert v['commands'][0]==b['commands'][0]
        u = np.asarray(v['commands'])
        np.testing.assert_allclose(u[1]+u[3],2.*u[0],atol=1.e-14,rtol=0.)
        assert np.max(abs(u))<=.8 and np.all(u[:,16:]==u[:1,16:])
