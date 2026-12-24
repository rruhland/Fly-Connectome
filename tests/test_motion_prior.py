from hashlib import sha256
import json
import subprocess

import numpy as np

from scripts.continual import motion_prior as train, motion_prior_score as prior
from scripts.continual import stop_forecast_score as stop, recorded_holds as real


def load(module):
    data = json.loads((module.ROOT/'results.json').read_text())
    assert all(stop.digest(p)==v for p,v in data['hashes'].items())
    return data


def test_point_boundaries_do_not_create_cross_correlations():
    pts = [np.array([v],float) for v in np.eye(3)]
    k = train.moments(pts)
    np.testing.assert_array_equal(k[0],np.eye(3))
    np.testing.assert_array_equal(k[1:],0.)
    known = json.loads(train.PRIOR.read_text())
    assert train.train()==known
    for role in train.ROLES:
        cov = prior.covariance(train.prior(np.array(known['lags']),role),20)
        np.testing.assert_allclose(cov, cov.T)
        assert np.linalg.eigvalsh(cov).min()>=.1-1e-12


def test_independent_input_prior_reproduces_old_readout_at_fractional_deadlines():
    fixture = """
    const {condition}=require('./scripts/continual/motion_prior.cjs');
    const {coupled}=require('./scripts/continual/common_lift.cjs');
    const bank=require('./artifacts/cl758_table_tool/prior.json');
    const w=Array(3).fill([0,.25,.5,.25,0,0,0,0]),u=Array(3).fill(Array(8).fill(0));
    const rows=[.2,3.58,10.1].map(h=>{
      const base=coupled({z:[0],changes:()=>[]},bank,w,u,[0,0,0],h,.23,.14);
      return {...base,h,weights:w,aim:.23,demand:.14,prev:[1,-.5,.5]};
    });
    console.log(JSON.stringify(rows));
    """
    rows = json.loads(subprocess.check_output(['node','-e',fixture]))
    k = np.zeros((21,3,3))
    k[0] = np.eye(3)
    for row in rows:
        np.testing.assert_allclose(prior.solve(row,k),row['change'],atol=1e-11,rtol=0.)


def test_new_actions_are_scored_on_the_same_offers():
    d = load(prior)
    check = prior.grade(d['groups'],d['waits'],d['holds'])
    assert check['checks']==d['checks'] and not check['passed']
    assert all(len(r)==8 for r in d['groups'].values())
    assert all(len(r)==4 and all(not v['allowed'] and not v['wrote'] for v in r) for r in d['waits'].values())
    assert all(r['updates']==0 for r in d['groups']['frozen'])
    assert all(r['change'] is not None for r in d['groups']['temporal'] if r['gate'] is not None)


def test_queued_displacement_is_convolution_tail_only():
    rng = np.random.default_rng(887)
    x,w = rng.normal(size=(2,3,8))
    expected = np.array([np.convolve(u[::-1],b)[8:].cumsum() for u,b in zip(x,w,strict=True)]).T
    np.testing.assert_allclose(stop.queued(x,w),np.pad(expected,((0,8),(0,0)),mode='edge'),atol=1e-12)


def test_prediction_precedes_current_write_and_uses_only_observed_transitions():
    rng = np.random.default_rng(888)
    state = json.loads(train.donor.STATE.read_text())
    q,u = rng.normal(size=(2,11,3))
    v,m = stop.predict(q,u,state,stop.blank())
    u[-1] += 100.
    revised,other = stop.predict(q,u,state,stop.blank())
    assert v[-1][0]==revised[-1][0]
    for a,b in zip(m,other,strict=True):
        np.testing.assert_array_equal(a,b)
    q[7:] += 100.
    altered,_ = stop.predict(q,u,state,stop.blank())
    assert v[6][0]==altered[6][0]


def test_stop_scoring_reproduces_public_inputs():
    d = load(stop)
    assert stop.score(d['rows'])['later']==d['later']
    assert not d['passed'] and d['later']['calls']==777
    assert d['early']['mae']['carry']<d['early']['mae']['cold']


def test_end_of_hold_and_pinned_physical_streams():
    u = np.repeat(np.array([[0],[0],[1],[1],[1],[2],[2]]),3,axis=1)
    assert list(real.windows(u))==[(1,2),(3,5),(4,5)]
    data = load(real)
    source = subprocess.check_output(['git','show',real.DATA])
    assert sha256(source).hexdigest()==data['source']
    assert real.analyze(source)==data['rows']
    assert real.score(data['rows'])['panels']==data['panels'] and not data['passed']
