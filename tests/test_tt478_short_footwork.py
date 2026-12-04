import numpy as np

from scripts.experimental import tt478_short_footwork as p
from scripts.experimental.tt478_short_verify import shared


def test_prepare_above_short_postbounce_trajectory_not_normal_feed():
    path=np.zeros((20,10))
    path[:,0]=np.linspace(.33,.64,20)
    path[:,1]=np.linspace(.54,.72,20)
    path[:,2]=np.linspace(.31,.69,20)
    path[:,3]=.788+.10*np.sin(np.linspace(0,np.pi,20))
    path[:,5]=1.38
    goal,peak=p.short_goal(path,.7625)
    assert goal[0]>.60 and goal[1]>.48 and goal[2]>peak[3]+.20
    assert p.short_goal(path[:2],.7625) is None
    assert p.short_goal(path+np.r_[0.,0.,.32,0.,0.,0.,0.,0.,0.,0.],.7625) is None
    path[:,5]=.12
    assert p.short_goal(path,.7625) is None


def test_exact_earned_prefix_accepts_native_tuple_but_checks_near_signed_inputs():
    def point(ball,z):
        return dict(actions=[[0.]*6,[z]*6,[1.]*6],events=[
            dict(kind="legal_return",side=1,time=.001),
            dict(kind="legal_return",side=-1,time=.003),
            dict(kind="legal_return",side=1,time=.023,ball=ball),
            dict(kind="point",winner=1,reason="second_bounce",time=.04)])
    a=point([.35,.32,.78],0.)
    b=point((.35,.32,.78),0.)
    receipt=shared(a,b)
    assert len(receipt)==1 and receipt[0]["identical_control_clocks"]==2
    assert shared(a,point((.35,.32,.78),1.))==[]
