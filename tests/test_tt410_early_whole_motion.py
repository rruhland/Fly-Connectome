import numpy as np

from scripts.experimental import tt410_early_whole_motion as t
from scripts.experimental.tt410_fit_whole_motion import signature


def test_short_history_constructs_a_direct_desired_joint_key():
    x=np.arange(6)*.1;q=np.arange(6)*.13;prev=q-.01;ref=q+.025
    a=t.history(x,q,ref,prev,x-.007,np.zeros(6))
    assert a.shape==(27,)
    assert np.all(np.isfinite(a))
    np.testing.assert_allclose(a[-5:],np.full(5,.01/.045),rtol=0,atol=1e-12)


def test_unequal_donor_length_cannot_dominate_by_repetition():
    ids=np.array([1,1,1,1,2,3,4])
    mode=np.array([0,0,0,0,1,1,1])
    _,selected=t.group_votes(ids,np.ones(len(ids)),mode,0)
    assert selected==1


def test_training_only_motion_mode_is_joint_offset_invariant():
    refs=np.array([np.zeros(5),np.linspace(.0,.2,5),np.linspace(.0,.4,5),np.repeat(.4,5)])
    np.testing.assert_allclose(signature(refs),signature(refs+np.array([1.,.31,-.52,.61,.03])),atol=1e-12)


def test_every_new_launch_avoids_other_ongoing_residue():
    p=t.seal(); sets={k:{r['id'] for r in d['assessment']} for k,d in p['decks'].items()}
    assert len(sets['early'])==20 and len(sets['wide'])==12 and len(sets['late'])==6
    assert not sets['early'] & sets['wide']
    assert sets['late'] <= sets['early']
    assert not any(i%16==3 for i in sets['early']|sets['wide'])


def test_whole_joint_labels_do_not_shadow_the_inherited_center_labels():
    if not t.MODEL.exists():
        return
    model=t.WholeTarget()
    assert model.y.shape[1]==5
    assert model.whole_y.shape[1]==10
