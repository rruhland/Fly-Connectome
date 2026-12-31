"""Only the chosen movement may create the next lesson."""
import numpy as np
import pytest

from scripts.continual import recall125 as m


def cue(x=0.):
    return (.065,.6,.045,.032,.022,x,.0,1.31,.184,.109)


def forest():
    # A history of valid observations favors one route.
    return [[[10.,.5,1.,2.,0.,0.,0.,0.,0.,0.],
          [-2.,0.,-1.,-1.,1.,0.,0.,0.,0.,0.],
          [-2.,0.,-1.,-1.,0.,1.,0.,0.,0.,0.]]]


def test_cold_then_reuse_then_change():
    a=m.Context("recall")
    f=forest()
    assert a.select(cue(),f)==0
    a.add(cue(),[.2]*m.WIDTH)
    assert a.select(cue(),f)==1
    assert a.select(cue(.12),f)==0
    assert a.select(cue(),f)==1


def test_bounded_buffer_and_no_empty_updates():
    a=m.Context("recall")
    for i in range(48):
        a.add(cue(),[.001*i]*m.WIDTH)
    a.add(cue(),None)
    assert len(a.past)==40 and a.recent.count==48
    assert a.past[0][1][0]==.008


def test_continuous_and_reset_controls():
    a=m.Context("carry")
    b=m.Context("reset")
    for k in range(5):
        a.add(cue(),[.3]*m.WIDTH)
        b.add(cue(),[.3]*m.WIDTH)
    assert a.select(cue(.15),forest())==1
    assert b.select(cue(.15),forest())==0
    with pytest.raises(ValueError):
        m.Context("secret")


def test_world_interventions_are_selective():
    from scripts.continual import recall125_chain as chain
    x,(s,f,a,d,mix),y=chain.generate(1258)
    for axis in ("k","config"):
        for p in (x,y,f,d):
            np.testing.assert_array_equal(getattr(p,axis),getattr(s,axis))
        np.testing.assert_array_equal(getattr(a,axis),getattr(mix,axis))
    assert np.all(s.config[:,0]!=a.config[:,0]) and np.all(s.config[:,2]!=a.config[:,2])
    np.testing.assert_array_equal(s.lens,f.lens)
    np.testing.assert_array_equal(s.lens,a.lens)
    np.testing.assert_array_equal(mix.lens,d.lens)
    np.testing.assert_array_equal(s.p,a.p)
    assert not np.array_equal(x.p,y.p)
    assert not np.array_equal(d.p,s.p) and not np.array_equal(f.p,s.p)
    np.testing.assert_array_equal(f.p[:,:,115:121],s.p[:,:,115:121])
    np.testing.assert_array_equal(mix.p[:,:,115:121],d.p[:,:,115:121])
    np.testing.assert_array_equal(mix.p[:,:,141:144],f.p[:,:,141:144])


def test_contrasts_cluster_by_original_setup():
    from scripts.continual import recall125_score as s
    a=np.zeros((4,s.N*s.BATCHES,2,4))
    b=a.copy()
    a[:,2,0,0]=3.
    b[0,11,1,1]=2.
    x=s.match(a,b)
    assert x[1]["net"]==3 and x[1]["omit"]==-1 and x[1]["positive"]==1
    assert x[2]["net"]==4 and x[2]["loss"]==0 and x[3]["net"]==0


def test_no_effect_of_unissued_motion_outcomes():
    from scripts.continual import recall125_chain as s
    sz=(6,s.N,s.L)
    state=np.zeros((*sz,15))
    cues=[[cue()]*s.L for _ in range(s.N)]
    lessons=[[[[.2]*m.WIDTH for _ in range(s.L)] for _ in range(s.N)] for _ in range(6)]
    rates=np.zeros((*sz,50,3),np.int8)
    inputs=(state,cues,lessons,np.zeros((*sz,3)),rates)
    before=s.history(forest(),[inputs]*3)
    state[2:]=222.
    rates[2:]=8
    after=s.history(forest(),[inputs]*3)
    for x,y in zip(before,after,strict=True):
        np.testing.assert_array_equal(x,y)
