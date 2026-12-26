import json
import subprocess
import numpy as np

from scripts.continual import after_motion_score as fourth,response_blend_score as blend


def test_fourth_contact_is_distinct_from_third():
    e = dict(n=2,cue=dict(time=.65,rise=1.2),ratio=.7,request=None)
    t = dict(effect=e,started=True,stopped=False,encoder=[0]*3,obs=dict(now=0.))
    args = (np.zeros(3),)*3+(None,)
    assert fourth.old.point(t,*args) is None
    assert fourth.run.point(t,*args)[0]==4.
    assert fourth.run.point(dict(t,stopped=True),*args) is None
    assert fourth.run.point(dict(t,effect=dict(e,n=3)),*args) is None


def test_fourth_actions():
    script = """
const {increment}=require('./scripts/continual/after_motion.cjs');
const x=[4,2,.5,.3,0,-.2,.4];
console.log(JSON.stringify(['repeat','follow','coast'].map(k=>increment(x,k))));
"""
    values = json.loads(subprocess.check_output(['node','-e',script]))
    for mode,y in zip(['repeat','follow','coast'],values,strict=True):
        np.testing.assert_allclose(y,fourth.increment([4,2,.5,.3,0,-.2,.4],mode),atol=1.e-10)
    assert values[0]!=values[1] and values[2]==[0]*3


def test_optical_blend_uses_pooled_variance_and_missing_evidence():
    script = """
const {fraction}=require('./scripts/continual/response_blend.cjs');
console.log(JSON.stringify([null,.66,.735,.78].map(v=>[fraction(v,'adapt'),fraction(v,'equal')])));
"""
    values = json.loads(subprocess.check_output(['node','-e',script]))
    model = json.loads(blend.BANK.read_text())
    assert values[0]==[.5,.5] and values[1][0]>values[2][0]>values[3][0]
    for ratio,(a,b) in zip([None,.66,.735,.78],values,strict=True):
        np.testing.assert_allclose(a,blend.fraction(ratio,'adapt',model),atol=1.e-12)
        assert b==.5
