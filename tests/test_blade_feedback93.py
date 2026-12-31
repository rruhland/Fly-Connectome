import numpy as np
import pytest

from scripts.continual import blade_feedback93 as view, blade_feedback93_score as study


@pytest.mark.parametrize("rotate",[True,False])
def test_inverse_pose_affects_only_the_synthetic_lens(rotate):
    x=np.zeros((5,26))
    x[:,6:9]=[.01,.02,-.01]
    n=np.array([.03,-.18,.99])
    x[:,9:12]=n/np.linalg.norm(n)
    x[:,12:15]=[.1,.02,.035]
    altered=x.copy()
    s=np.linspace(-.012,.012,5)/.22
    motion=np.column_stack((s*.22,.22*(np.sqrt(1.-s*s)-1.),np.arcsin(s)*int(rotate),np.zeros(5)))
    p,r,_,_=view.rig.blade.frame(x[:,6:9],x[:,9:12],motion)
    altered[:,6:9]=p
    altered[:,9:12]=r[:,:,2]
    altered[:,18]=motion[:,0]
    before=altered.copy()
    lens=view.rigid_camera(altered,rotate)
    np.testing.assert_allclose(lens,x,rtol=0.,atol=1.e-12)
    np.testing.assert_array_equal(before,altered)


def test_loss_categories_keep_inactive_offers_out_of_the_powered_denominator():
    events=[None,None,[.6,.05,.003,.1,.04]]
    assert study.losses([dict(n=0,events=[]),dict(n=1,events=events),
                         dict(n=1,events=events[:2])])==dict(no_third=1,slow=1,short=0,pair=0)
