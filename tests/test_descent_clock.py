import json
import subprocess

import numpy as np
import pytest

from scripts.continual import descent_clock as clock,first_balance_score as paired
from scripts.continual.desk_landmarks import Mark


def fall(g=500.):
    # Rest at 12 radii, nominal contact 200 ms later, 100 ms after activation.
    return [Mark(t,t,12-g*.5*((t+100)/1000)**2,0.) for t in [-80,-40,0,30,60,90]]


def test_activation_is_causal():
    f = fall()
    assert clock.prefix(f,0)==clock.prefix(f[:3],0)
    assert clock.prefix(f,1)==clock.prefix(f[:4],1)
    assert clock.prefix(f[:2],0) is None and clock.prefix(f[:3],1) is None
    for i in (0,1):
        p = clock.prefix(f,i)
        assert clock.equivalent(p,500)==pytest.approx((100.,200.))
        v = clock.Clock(500.,.65).predict(p)
        assert v['at']==p[-1].read
        assert v['values']['both']['second']==pytest.approx(360.)


def test_renormalized_memory_and_screening():
    f = fall()
    p = clock.prefix(f,0)
    c = clock.Clock(400.,.65)
    label = dict(first=100.,interval=240.,state='in window')
    c.update(f,p,dict(label,state='late low'))
    assert not c.flights and not c.curvature
    c.update(f,p,label)
    c.update(f,p,dict(first=100.,state='in window'))
    result = c.predict(p)
    assert result['n']==1 and result['curves']==2
    for name,g in [('both',1400/3),('response',400.)]:
        v = result['values'][name]
        low,flight = clock.equivalent(p,g)
        assert v['g']==pytest.approx(g)
        assert v['second']==pytest.approx(low+.65*flight+120.)
    assert result['values']['scale']['ratio']==.65
    assert result['values']['frozen']==clock.Clock(400.,.65).predict(p)['values']['both']


def test_early_constraint_matches_independent_solution():
    rng = np.random.default_rng(4)
    filters = json.loads(paired.linear.FILTERS.read_text())
    taps = paired.linear.kernels(filters)
    code = """
const {balance}=require('./scripts/continual/first_balance.cjs');
const {Surface}=require('./scripts/continual/face_response.cjs');
const payload=JSON.parse(require('fs').readFileSync(0));
const surface=new Surface("encoder");
const out=payload.cases.map(({w,history,q,h,early})=>{
  surface.z=[];
  surface.start=null;
  q.forEach((v,j)=>surface.add(j/30,v,[]));
  return balance(surface,payload.filters,w,history,q.at(-1),h,.2,.17,early);
});
console.log(JSON.stringify(out));"""
    cases,models = [],[]
    for at,h in [(.001,2.5),(.7,4.),(1.1,4.75),(2.6,11.3)]:
        w = rng.uniform(-.1,.3,(3,8))
        q,u = rng.normal(size=(2,12,3))
        v = dict(h=h,early=dict(at=at,rate=.11),aim=.2,demand=.17,weights=w.tolist())
        prefix = [dict(issued=[0.,*a],encoder=b,readout=v) for a,b in zip(u,q,strict=True)]
        cases.append(dict(w=w.tolist(),history=np.diff(u[:-1],axis=0)[-8:][::-1].T.tolist(),
                          q=q.tolist(),h=h,early=v['early']))
        models.append((v,paired.combined(prefix,np.zeros(3),taps,h)))
    outputs = json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(
        dict(cases=cases,filters=filters)),text=True))
    for (v,linear),out in zip(models,outputs,strict=True):
        paired.check(v|out,linear)


def test_feedback_uses_only_available_centered_speed():
    code = """
const {revision}=require('./scripts/continual/moving_start.cjs');
const assert=require('node:assert/strict');
const e={tick:42,open:{time:.9,ratio:.7},last:{time:.7,effort:.1},count:0};
const history=new Map([[40,2.]]);
assert.equal(revision(e,history,true).speed,.1);
history.set(44,6.);
e.tick=44;
assert.equal(revision(e,history,true).speed,.06);
assert.equal(revision(e,history,false).speed,.1);
e.count=1;
assert.equal(revision(e,history,true),undefined);
e.count=0;
e.tick=56;
assert.equal(revision(e,history,true),undefined);
"""
    subprocess.run(['node','-e',code],check=True)


def test_opening_uses_prior_only_when_it_predicts_a_shortfall():
    code = """
const {request}=require('./scripts/continual/learned_opening.cjs');
const assert=require('node:assert/strict');
const e={tick:30,count:0,last:{time:.6,incoming:-2,effort:.1},open:{ratio:.65}};
assert.equal(request(e,null,false),undefined);
assert.equal(request(e,.65,false),undefined);
assert.equal(request(e,.7,false),undefined);
assert.equal(request(e,.4,false).rate,.1);
assert.equal(request(e,.6,false).rate,2*(.65-.60)/1.6);
assert.equal(request(e,.6,true),undefined);
assert.equal(request(e,.7,true).rate,2*(.70-.65)/1.7);
e.tick=36;
assert.equal(request(e,.4,false),undefined);
e.tick=30;
e.count=1;
assert.equal(request(e,.4,false),undefined);
"""
    subprocess.run(['node','-e',code],check=True)
