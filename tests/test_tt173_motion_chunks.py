import numpy as np

from scripts.experimental import tt173_motion_chunks as t


def test_no_current_encoder_or_future_contact_needed_for_optical_descriptor():
    notes=[(30,[.05,-.36,.99],True),(35,[.06,-.70,1.03],True)]
    f,h,projection=t.context(notes,[0.]*6,[[0.]*6]*5,[0.]*6)
    assert len(f)==17 and 9<=h<=16 and len(projection)==2
    assert t.context(notes[-1:],[0.]*6,[[0.]*6]*5,[0.]*6) is None


def test_issued_targets_trim_before_actual_aftercontact_updates():
    r=np.zeros((50,5));r[:,0]=np.arange(50)*.05
    out=t.target(r,10,16,6).reshape(6,5)
    assert np.allclose(out[-1],[.3,0,0,0,0])
    assert np.allclose(out[-1],out[-2])
    limit=t.execution(np.ones(30)*2,15)
    assert np.max(abs(np.diff(np.vstack([np.zeros((1,5)),limit]),axis=0)))<=.8*t.STRIDE+1.e-10


def test_equal_width_generator_stays_continuous_and_can_change_with_outcome_weight():
    rng=np.random.default_rng(5551)
    x=rng.normal(0,.4,(80,17)); y=rng.normal(0,.025,(80,30)); y[:40,0]+=.20; mask=np.arange(80)<40
    b=t.Library(x,y,mask)
    scored,_=b.propose(np.zeros(17),'paid'); blind,_=b.propose(np.zeros(17),'blind'); near,_=b.propose(np.zeros(17),'nearest')
    assert scored.shape==blind.shape==near.shape==(3,30)
    assert not np.allclose(scored,blind)
    assert all(np.min(np.linalg.norm(y-row,axis=1))>.00001 for row in scored)
