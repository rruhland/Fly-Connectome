import numpy as np

from scripts.experimental import tt451_motor_retention as t


def test_defended_paid_stroke_needs_independent_contrary_gains():
    key=np.zeros(24)
    p=dict(id=12,mode=6,powered=True,state=key.tolist())
    g=dict(id=2,mode=6,proposal=4,state=key.tolist(),
           ref=dict(paid=False,powered=False),alt=dict(paid=True,powered=True))
    block=t.Protect(dict(baseline=[p],pairs=[g],radius=.4))
    yes,why=block.judge(key,6,4)
    assert why['defended'] and not yes
    sure=t.Protect(dict(baseline=[p],pairs=[g,dict(g,id=9)],radius=.4))
    assert sure.judge(key,6,4)[0]
    assert not sure.judge(key,6,5)[0]


def test_factual_matched_loss_prevents_override_even_with_compatible_positive():
    key=np.zeros(24);same=key.tolist()
    good=dict(id=2,mode=6,proposal=4,state=same,ref=dict(paid=False,powered=False),alt=dict(paid=True,powered=True))
    bad=dict(good,id=5,ref=good['alt'],alt=good['ref'])
    m=t.Protect(dict(baseline=[],pairs=[good,bad],radius=.4))
    assert not m.judge(key,6,4)[0]


def test_stage_gate_needs_current_fitted_inward_ball():
    r=np.array([0.,-.98,1.,0.,-3.7,0.])
    assert t.stage_gate(r)
    r[1]=-.74
    assert not t.stage_gate(r)
    r[1]=-.99;r[4]=3.
    assert not t.stage_gate(r)
