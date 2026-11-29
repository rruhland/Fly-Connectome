import numpy as np

from scripts.experimental import tt171_contrastive_motor_feedback as t


def example(k):
    return dict(context=dict(blade=[0,-1.5,1.0],x=[.03*k,-.80,1.1,-.09,-4.,.40],
        q=[0.]*6,qd=[0.,.2,.3,-.1,.2,0.],ref=[0.]*6),
        paid=[.8,-.4,.1,.2,-.1],missed=[-.3,-.3,.3,.2,.2])


def test_paired_preference_reverses_when_the_physical_labels_reverse():
    raw=[example(k) for k in range(4)]
    G=t.gradient(raw)
    swapped=[dict(x,paid=x['missed'],missed=x['paid']) for x in raw]
    np.testing.assert_allclose(t.gradient(swapped),-G)
    np.testing.assert_allclose(t.gradient(raw,sign=[-1]*len(raw)),-G)


def test_direct_proposal_remains_bounded_by_the_exact_command_envelope():
    old=np.array([.8,-.8,.1,.03,.1])
    moved=t.bounded(old,np.array([1.,-1.,-1.,1.,.2]))
    assert np.max(np.abs(moved))<=.8
    assert np.max(np.abs(moved-old))<=t.STEP+1.e-15
    np.testing.assert_allclose(moved[:2],old[:2])
    np.testing.assert_allclose(t.bounded(old,[0]*5),old)


def test_published_fit_uses_only_sealed_independent_held_cues():
    p=t._read(t.PLAN)
    d=t._read(t.CUES)
    report=t._read(t.FIT)
    assert d['complete'] and report['cues']==t._hash(t.CUES)
    assert {r['release'] for r in d['rows'] if r['held']}==set(p['held'])
    assert not any(r['release'] in p['train'] for r in d['rows'] if r['held'])
    assert all(r['independently_matched_cue'] for r in d['rows'] if r['held'])
    assert report['protocol']==t._hash(t.PLAN)
