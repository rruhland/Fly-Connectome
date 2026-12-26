from io import StringIO
import json
import subprocess

import numpy as np
import pytest

from scripts.continual import response_span as fit,hold_forecast as forecast,pose_room_score as ready


def node(lines,args):
    return json.loads(subprocess.check_output(['node','-e',lines],text=True,input=json.dumps(args)))


def test_span_filter_includes_exactly_three_differences_in_each_update():
    rng = np.random.default_rng(1154)
    u = rng.normal(size=(42,3))
    q = np.roll(u,2,axis=0)
    q[:2] = 0.
    prior = json.loads(fit.prior.corrected.STATE.read_text())['broad']
    js = """
    const {Span}=require('./scripts/continual/span_fit.cjs');
    const {p,q,u}=JSON.parse(require('fs').readFileSync(0));
    const s=new Span(p);
    console.log(JSON.stringify(q.map((x,i)=>{s.sample(x);s.accept(u[i]);return s.w.slice()})));
    """
    result = node(js,dict(p=prior,q=q.tolist(),u=u.tolist()))
    x = fit.design(u)
    expected = fit.fit(x,q,prior,3)
    np.testing.assert_allclose(result,expected.reshape(-1,24),atol=1e-10,rtol=0)
    np.testing.assert_array_equal(result[:3],[prior['mean']]*3)
    assert not np.array_equal(result[2],result[3])


def test_future_commands_cannot_change_previous_fit():
    rng = np.random.default_rng(7)
    u,q = rng.normal(size=(2,25,3))
    initial = dict(P=np.eye(24),mean=np.zeros(24))
    a = fit.fit(fit.design(u),q,initial,3)
    u[12:] *= -2
    q[13:] += 5
    b = fit.fit(fit.design(u),q,initial,3)
    np.testing.assert_array_equal(a[:13],b[:13])
    assert not np.array_equal(a[13:],b[13:])


def test_reference_keeps_reserve_and_recovery_distance():
    js = """
    const {target}=require('./scripts/continual/pose_room.cjs');
    const cases=JSON.parse(require('fs').readFileSync(0));
    console.log(JSON.stringify(cases.map(x=>target(...x))));
    """
    cases = [[a,s,[0,*[j*ready.STEP for j in counts],0]] for a in (-10.,-1.2,1.,7.)
             for s in (-.6,0.,.2) for counts in [(0,0,0),(34,-34,8),(-32,3,5),(5,18,30)]]
    for r,(a,s,old) in zip(node(js,cases),cases,strict=True):
        assert r==ready.reference(a,s,old)
        assert max(map(abs,r))<=18*ready.STEP
        assert max(abs(np.subtract(r,old)))<=30*ready.STEP


def test_monitor_only_learns_on_completed_intervals():
    rows = [(33.*i,(0.,0.,0.),(float(i>=3),0.,0.)) for i in range(8)]
    a = forecast.replay([('a',rows)])
    assert len(a['rows'])==4
    assert [r['forecast']['online']['probability'] for r in a['rows']]==[.5,.5,.5,1.]
    assert a['rows'][0]['known']==132.
    rows[3] = (99.,(1.,0.,0.),(1.,0.,0.))
    b = forecast.replay([('b',rows)])
    assert b['rows']==[]


def test_measurements_and_held_evidence_do_not_cross_sessions():
    rows = [(33.*i,(0.,0.,0.),(0.,0.,0.)) for i in range(5)]
    a = forecast.replay([('a',rows),('b',rows)],1)
    assert len(a['rows'])==1
    point = a['rows'][0]
    assert point['id']=='b' and not point['actual']
    assert point['forecast']['frozen']['probability']==0
    assert point['forecast']['cold']['probability']==.5
    with pytest.raises(ValueError):
        forecast.replay([('test',rows)],1)


def test_monitor_input_errors():
    with pytest.raises(ValueError):
        list(forecast.read(StringIO('')))
    header = 'id,read_ms,cmd_shoulder_deg,cmd_elbow_deg,cmd_wrist_deg,enc_shoulder_deg,enc_elbow_deg,enc_wrist_deg\n'
    with pytest.raises(ValueError):
        list(forecast.read(StringIO(header+'1,0,1,2,3,4,5,nan\n')))
    with pytest.raises(ValueError):
        list(forecast.read(StringIO(header+'1,33,1,2,3,4,5,6\n1,20,1,2,3,4,5,6\n')))


def test_full_recovery_preserves_every_old_reference():
    from scripts.continual.pose_budget_score import reference
    js = """
    const {target}=require('./scripts/continual/pose_budget.cjs');
    const cases=JSON.parse(require('fs').readFileSync(0));
    console.log(JSON.stringify(cases.map(x=>target(...x))));
    """
    cases = [[a,s,[0,*[j*ready.STEP for j in counts],0],wide] for a in (-9.,-3.,2.3,7.)
             for s in (0.,-.6,.2) for wide in (True,False)
             for counts in [(34,-34,8),(-30,13,22),(-32,3,5),(5,18,30)]]
    for r,case in zip(node(js,cases),cases,strict=True):
        assert r==reference(*case)
        a,s,old,wide = case
        original = np.clip(np.floor(-(a+s)/(3*ready.STEP)+.5),-11,11)
        assert abs(sum(r)+a+s)<=abs(3*original*ready.STEP+a+s)+1e-10
        assert max(abs(np.subtract(r,old)))<=45*ready.STEP
        if not wide:
            assert r[1:4]==[original*ready.STEP]*3


def test_hold_replay_measures_signed_excursions_separately_from_peak():
    from scripts.continual.hold_reality import STEP,excursion,summarize
    q = np.array([[20,10,5],[21,9,3],[23,11,2],[19,12,4]])*STEP
    observed = excursion(q,0)
    assert observed==[3,2,-3]
    result = summarize([dict(id='test',at=0,real=observed,sim={'one':[3,1,3],'two':[4,0,1]})])
    assert result['peak']['outside']==0
    assert result['elbow']['outside']==1 and result['elbow']['over_one']==[]
    assert result['wrist']['missed'][0]['gap']==4
    assert result['wrist']['missed']==result['wrist']['over_one']
