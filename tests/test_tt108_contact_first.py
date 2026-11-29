import numpy as np

from scripts.experimental import tt108_contact_first as contact


def test_reverse_clock_lands_back_towards_a_plausible_near_bounce():
    q=np.array([.03,-1.53,1.08]);v=np.array([.10,-3.3,-.25]);w=np.array([-24.,2.,-1.])
    origin=contact.reverse(q,v,w,88,1./480.)
    assert -1.08<origin[1]<-.80
    assert origin[5]>v[2]
    assert origin[4]<v[1]
    assert contact.plausible(origin,1./480.)
    assert not contact.plausible(origin+np.array([1.,0.,0.,0.,0.,0.,0.,0.,0.]),1./480.)


def test_frozen_held_real_offers_do_not_share_a_training_card():
    p=contact.checked()
    assert len({v['id'] for v in p['practice']})==12
    assert not {v['id'] for v in p['practice']}&{v['id'] for v in p['held']}
    assert {v['role'] for v in p['held']}=={'touched','untouched','control'}
    assert p['budget']['aligned_max']==48
    assert p['budget']['jitter_each']==2
