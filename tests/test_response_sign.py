import json
import numpy as np
import subprocess
from scripts.continual import response_sign as bank,learned_margin as study


def test_issued_changes_match_both_write_limits():
    rng = np.random.default_rng(1323)
    old = bank.STEP*rng.integers(-34,35,(200,3))
    origin = bank.STEP*rng.integers(-11,12,(200,3))
    old = (old-origin).clip(-bank.LIMIT,bank.LIMIT)+origin
    change = rng.normal(0.,2.,(200,3))
    actual = bank.issue(old,origin,change)
    code = """
const {limitWrite}=require('./scripts/continual/execution_memory.cjs');
const {minus,add}=require('./scripts/continual/action_identity.cjs');
const [old,offset,change]=JSON.parse(require('fs').readFileSync(0,'utf8'));
console.log(JSON.stringify(old.map((u,i)=>{
  const last=minus(u,offset[i]);
  const du=limitWrite(add(last,change[i]),last);
  return minus(limitWrite(add(du,offset[i]),u),u);
})));
"""
    raw = json.dumps([v.tolist() for v in (old,origin,change)])
    expected = json.loads(subprocess.check_output(['node','-e',code],input=raw,text=True))
    np.testing.assert_array_equal(actual,expected)


def test_reversals_occur_on_both_lost_and_retained_pairs():
    r = bank.load(bank.ROOT/'results.json',set())
    assert bank.grade(r['rows'])==r['parts']
    groups = r['parts']['local']['groups']
    assert groups['loss']['seeds']==[102928,102930,102937]
    assert groups['kept']['both']>0


def test_lesson_does_not_use_evaluator_labels_or_affect_prior_prediction():
    d = study.load(study.ROOT/'results.json',set())
    model = tuple(np.array(v) for v in d['model'])
    for panel in d['data'].values():
        for g in range(4):
            cold = study.initial()
            carry = tuple(v.copy() for v in model)
            for row in panel:
                if row['g']!=g:
                    continue
                public = [dict(x=v['x'],lesson=v['lesson']) for v in row['records']]
                for k,p in (('cold',cold),('carry',carry)):
                    for v in row['records']:
                        np.testing.assert_allclose(np.dot(v['x'],study.solve(p)),v['values'][k])
                    study.update(p,public)
    assert not d['passed']


def test_motion_uses_no_future_commands():
    row = next(r for r in study.sim.play.read(study.fit.base.path(2)) if r['role']=='startup' and r['offer']==1)
    trace = row['trace']
    j,n = next(study.opportunities(trace))
    origin = np.array(row['prefix']['origin'][1:4])
    params = dict(w=15.,d=3.75,gain=.4)
    before = study.features(trace[:j+1],origin,params)
    trace[j]['issued'] = None
    assert before==study.features(trace[:j+1],origin,params)
