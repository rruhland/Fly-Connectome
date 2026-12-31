"""Public use, memory isolation, balanced actuator crossing and flight grading."""
import numpy as np
import pytest

from scripts.continual import lift_bank123_memory as m


def turn():
    return m.view(.080,.99,.034,.024,.012,-.042)


def test_motion_memory_learns_first_response_and_survives_copy():
    inst=m.Exposure(turn())
    for k in range(7):
        inst.read(.08+.01*k,.4-.35*k,.001*k,.005+k*.034,True,
                  [k,k,k],[1,1,1],[k*2]*3)
    z=inst.lesson()
    a=m.Memory()
    t=a.info(turn())
    a.add(z)
    b=m.Memory()
    b.restore(a.save())
    assert b.count==1
    assert b.info(turn())==a.info(turn())!=t
    assert b.state[0]==pytest.approx(.135)
    a.add(np.multiply(z,.5))
    np.testing.assert_allclose(a.state,np.multiply(z,.75))
    assert b.count==1 and b.state!=a.state
    assert b.info(turn())[:m.INPUTS]==t[:m.INPUTS]


@pytest.mark.parametrize("dt,age",[(.001,.040),(.104,.004),(.039,-.001)])
def test_camera_clock(dt,age):
    with pytest.raises(ValueError):
        m.view(.073,.45,dt,age,.008,.023)


def test_no_missing_or_nonfinite_lessons():
    a=m.Memory()
    a.add(m.Exposure(turn()).lesson())
    assert a.count==0
    with pytest.raises(ValueError):
        a.restore([0.]*m.WIDTH+[.4])
    with pytest.raises(ValueError):
        a.add([float("nan")]*m.WIDTH)
    assert a.save()==[0.]*(1+m.WIDTH)


def test_portable_tree_and_reversed_evidence():
    f=[[
        [m.INPUTS,.5,1.,2.,0.,0.,0.,0.,0.,0.],
        [-2.,0.,-1.,-1.,0.,0.,.8,.6,.7,-.2],
        [-2.,0.,-1.,-1.,.1,.9,.7,.6,.2,-.1]]]
    a=m.Memory()
    assert m.choose(f,a.info(turn()))==2
    a.add([.3]*m.WIDTH)
    assert m.choose(f,a.info(turn()))==1


def test_crossed_material_and_arm():
    from scripts.continual import lift_bank123_test as s
    for seed in range(130,138):
        d=s.crossed(seed)
        p=s.exchange(d)
        i=np.arange(len(p))
        assert ((p-i)%4==1).all()
        assert ((d.config[p,0]+d.config[:,0])==1.).all()
        for k,v in s.screen.masks(seed,len(i),d.config).items():
            if k in s.train.KINDS:
                assert d.config[v,0].sum()==v.sum()/2.
    with pytest.raises(ValueError):
        s.crossed(10,n=7)


def test_selection_does_not_read_post_cue_observations_or_the_proposal():
    from scripts.continual import lift_bank123_lessons as s
    rows=np.zeros((50,26))
    rows[:,7]=np.arange(50)/30.-.031
    rows[5:12,:5]=[1.,1.,.080,.99,.012]
    rows[5:12,5]=-.042
    expected=s.describe(rows)
    rows[6:12,8:11]=2.
    rows[:,20:]=7.
    nxt=s.describe(rows)
    assert expected[0]==nxt[0] and expected[1]!=nxt[1]
    rows[8,0]=0.
    with pytest.raises(ValueError):
        s.describe(rows)


def test_counterfactual_labels_do_not_affect_history():
    from scripts.continual import lift_bank123_test as s
    n=2
    x=np.zeros((6,n,3,15))
    cues=[[turn()]*3 for _ in range(n)]
    after=[[[[float(k+i+1)]*m.WIDTH for j in range(3)] for i in range(n)] for k in range(6)]
    f=[[
        [m.INPUTS+1,1.5,1.,2.,0.,0.,0.,0.,0.,0.],
        [-2.,0.,-1.,-1.,1.,0.,.8,.6,.7,-.2],
        [-2.,0.,-1.,-1.,.1,.9,.7,.6,.2,-.1]]]
    def play():
        return s.roles(f,(x,cues,after,x.copy()),np.array([1,0]))[2]
    a=play()
    np.testing.assert_array_equal(a[0],[[0,0,0],[0,1,1]])
    np.testing.assert_array_equal(a[1],0)
    np.testing.assert_array_equal(a[2],[[0,1,1],[0,0,0]])
    x[3:,0,:,1]=12.
    np.testing.assert_array_equal(a,play())
