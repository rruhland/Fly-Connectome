import numpy as np
from scipy.spatial import cKDTree
from scripts.experimental import tt547_signed_innovation as T


def test_signed_rail_projection_and_targets_agree_when_unsaturated_cheap():
    ref=np.array([.2,.4,-.9])
    lo=np.array([-1.,-1.,-1.]);hi=-lo;stride=.25
    cheap=np.array([.2,.46,-.89])
    applied=np.array([2.,1.1,-2.])
    u=T.limit_signed(T.limit_target(cheap,ref,stride,lo,hi)+applied,ref,stride,lo,hi)
    assert np.allclose(u,T.limit_target(cheap+stride*applied,ref,stride,lo,hi))
    assert np.allclose(u,[.8,.8,-.4])


def test_causal_readout_carries_only_its_own_applied_residual_and_resets():
    ix=[0,1,2,3,4]
    d=dict(phase=[0,1,2,0,1],ref=np.zeros((5,5)),base=np.zeros((5,5)),stride=.25,
           lo=np.full(5,-1.),hi=np.ones(5),history=np.full((5,5),-.4))
    pred=np.zeros((5,5));pred[0]=1.2;pred[3]=.2
    u,forced=T.closed(d,ix,pred,np.array([0.,.75,.5,0.,0.]))
    assert np.allclose(u[:,0],[.8,.6,.3,.2,.15])
    assert np.allclose(forced[:,0],[.8,-.3,-.2,.2,-.3])


def test_batched_local_readout_matches_original_scalar_regression():
    g=np.random.default_rng(55);K=g.normal(size=(180,9));Y=g.uniform(-.8,.8,(180,5));Z=g.normal(size=(16,9))
    tree=cKDTree(K)
    def reference(x):
        dist,near=tree.query(x,k=60,eps=.05);w=1/np.maximum(dist,.05)**2;w/=w.sum()
        body=K[near]-x;delta=Y[near];center=w@body;mean=w@delta
        z=body-center;gram=z.T@(w[:,None]*z);gram+=.035*np.eye(9)
        tangent=np.linalg.solve(gram,z.T@(w[:,None]*(delta-mean)))
        return np.clip(mean-center@tangent,delta.min(0),delta.max(0))
    assert np.allclose(T.local(Z,K,tree,Y),np.stack([reference(x) for x in Z]),atol=1.e-12)
    assert np.allclose(T.local(K[0],K,tree,Y)[0],Y[0])
