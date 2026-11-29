import numpy as np

from scripts.experimental.tt186_boundary import patch,restore_once


def test_patch_uses_signed_face_world_offset_and_angular_velocity():
    body=np.r_[[0.,0.,0.],[0.,-1.,0.],[0.,0.,2.],[0.,.5,0.]]
    n,g,r,v=patch(body,np.array([.05,.024,0.]),-1.)
    assert np.array_equal(n,[0.,1.,0.])
    assert g==.024 and r==.05
    assert np.allclose(v,[-.012,.60,0.])


def test_single_bounded_projection_uses_distinct_earlier_controls_without_assistance():
    class NativeOracle:
        def motion(self,start,u,last):
            return None,np.r_[np.sum(u[:,2]),np.sum(u[:,3])],None
    d=NativeOracle();u=np.zeros((9,5));target=lambda x:x-np.array([.5,-.6])
    out,note=restore_once(d,u,8,target)
    assert note['after']<.1*note['before']
    assert np.all(out[:,2]>0) and np.all(out[:,3]<0) and max(abs(out.ravel()))<=.8
