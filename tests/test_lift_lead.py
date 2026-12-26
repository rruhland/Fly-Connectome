from io import StringIO
import json
import subprocess

import numpy as np
import pytest

from scripts.continual import early_energy as early, image_interval as model, rise_review as tool


def test_split_moments():
    code = """
const {coupled}=require('./scripts/continual/common_lift.cjs');
const {separate}=require('./scripts/continual/lift_lead.cjs');
const assert=require('node:assert/strict');
const sequence=i=>Array.from({length:8},(_,j)=>Math.sin(i+j));
const args=[{z:sequence(1),changes:()=>sequence(2)},[[.2,.1],[.3,-.1]],
            [0,1,2].map(sequence),[3,4,5].map(sequence),[1,2,3]];
for(const h of [.1,.75,2,2.3,8.7]){
  const lead=Math.min(1,h/2),target=[2,.13];
  const base=coupled(...args,h,...target);
  const shorter=coupled(...args,h-lead,...target);
  const mixed=separate(...args,h,...target,lead,false);
  for (const k of ['pending','change']){
    assert.deepEqual(separate(...args,h,...target,0,false)[k],base[k]);
    assert.deepEqual(separate(...args,h,...target,lead,true)[k],shorter[k]);
  }
  assert.deepEqual(mixed.pending,[base.pending[0],...shorter.pending.slice(1)]);
}
assert.throws(()=>separate(...args,1,1,.1,1,false));
"""
    subprocess.run(['node','-e',code],check=True)


def test_ballistic_rise_and_rejections():
    g = 10.
    def mark(t):
        return dict(t=t+.04,z=.026+2*t-.5*g*t*t,vz=2-g*t)
    d = early.Rising(g,.04)
    assert d.observe(.05,mark(0),0) is None
    assert d.observe(.08,mark(.04),.09) is None
    result = d.observe(.13,mark(.08),.1)
    assert result['pair']['time']==pytest.approx(.4)
    assert result['peak']['rise']==pytest.approx(2.)
    assert d.observe(.26,mark(.21),0) is None
    assert d.observe(.3,mark(.24),0) is None
    assert d.observe(.3,None,0) is None
    with pytest.raises(ValueError,match='Future'):
        d.observe(.3,mark(.27),0)


def test_receipt_evidence_matches_reference():
    from scripts.continual.early_energy_score import G
    v = [[dict(t=.1,z=.035),dict(t=t,z=z,vz=.5),now,.04]
         for t in (.1,.131,.19) for z in (.02,.036,.08) for now in (.2,.8)]
    code = """
const {evidence}=require('./scripts/continual/rising_play.cjs');
console.log(JSON.stringify(JSON.parse(require('fs').readFileSync(0)).map(v=>evidence(...v))));
"""
    out = json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(v),text=True))
    for (p,q,now,age),observed in zip(v,out,strict=True):
        d = early.Rising(G,age)
        d.observe(.1,p,None)
        event = d.observe(now,q,0)
        if event:
            assert observed==pytest.approx(event['pair'])
        else:
            assert observed is None


def csv_log(series):
    lines = ['id,read_ms,frame_ms,gap_r,dx_r']
    for key,marks in series:
        lines.extend(f'{key},{i*33},{i*33-12},{gap},.1' for i,gap in enumerate(marks))
    return StringIO('\n'.join(lines))


GOOD = [10,8,5,2,4,6,5,3,2,4]


def test_personal_clock_uses_only_completed_examples():
    a = tool.review(csv_log([('a',GOOD),('b',GOOD),('c',GOOD)]))
    b = tool.review(csv_log([('a',GOOD),('b',GOOD[:5]),('c',GOOD)]))
    assert a[1]['pred']==b[1]['pred']
    assert a[2]['n']==2 and b[2]['n']==1
    assert b[2]['pred']==a[1]['pred']
    correction = (a[0]['interval']-a[0]['pred']['frozen'])/2
    assert a[1]['pred']['offset']==pytest.approx(a[1]['pred']['frozen']+correction)
    assert tool.summarize(a)['later']==2
    assert tool.summarize(b)['advice']


def test_occluded_first_reversal_never_teaches():
    rows = tool.review(csv_log([('a',[10,8,5,'','','',6,4,2,3,5,2,4]),
                                ('b',[10,'','',4,2,5,3,2,4]),('c',GOOD)]))
    assert [r['state'] for r in rows]==['late low','no descent','in window']
    assert rows[2]['n']==0 and all('pred' not in r for r in rows[:2])
    assert len(tool.summarize(rows)['advice'])==2


def test_fit_against_joint_solution():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(13,7))
    targets = rng.uniform(120,350,len(x))
    w = rng.normal(size=7)
    rows = [dict(x=a,interval=t,ballistic=200.) for a,t in zip(x,targets,strict=True)]
    for i,r in enumerate(model.replay(rows,w)):
        fitted = np.linalg.solve(np.eye(7)+x[:i].T@x[:i],w+x[:i].T@(targets[:i]-250))
        assert r['pred']['online']==pytest.approx(250+x[i]@fitted)


def test_invalid_recording():
    for cases in ([],[('a',GOOD),('b',GOOD),('a',GOOD)],[('a',GOOD+['nan'])]):
        with pytest.raises(ValueError):
            tool.review(csv_log(cases))
