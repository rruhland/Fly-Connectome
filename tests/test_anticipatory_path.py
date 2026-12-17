import numpy as np
from scripts.continual import anticipatory_path as path
from scripts.continual import anticipatory_cuts as cuts
from scripts.continual.phase_preview import Preview,previous


def test_early_packet_waits_for_receipt():
    seq = [(i==2,[0,y,1,0,-4,0]) for i,y in enumerate((.3,.2,1.,.7,.4,.1))]
    assert cuts.early(seq,5)==3
    seq[3] = (False,None)
    assert cuts.early(seq,5)==4


def test_prediction_before_write():
    prior = np.array([.1,1.,.45,0.,-3.,.5,5.])
    item = prior,np.ones(12)
    seq = [item,None]
    models = [path.Predictor() for _ in range(3)]
    a,b = prior[:6],prior[:6]+.03
    read = lambda v: list(path.readout(seq,v,models))[0]
    np.testing.assert_array_equal(read(a)[1:5],read(b)[1:5])
    models[0].learn(path.examples(seq,b))
    assert models[0].n==1 and read(a)[2][1]>read(a)[3][1]


def test_causal_issued_prefix():
    z = np.random.default_rng(430)
    train = np.tile([0.,1.,.4,0.,-4.,0.,1.],(40,1)),z.uniform(-.6,.6,(40,46,5))
    limits = np.tile([.03,-1.,1.],(5,1)).T
    f = train[0][0,:6]
    def branch(v):
        return path.commands(train,v,1,np.zeros(5),limits,[np.r_[f,2.],np.r_[v,1.]],6)
    a,b = branch(f),branch(f*.8)
    assert not a[:6].any() and a[6].any()
    np.testing.assert_array_equal(a[:7],b[:7])
    assert not np.array_equal(a[7:],b[7:])


def test_zero_age_identical_to_previous():
    limits = np.tile([.03,-1.,1.],(5,1)).T
    u = np.random.default_rng(431).uniform(-.8,.8,(46,5))
    ref = np.full(5,.99)
    a = Preview(ref,limits)
    b = previous.prior.Movement(u,28.,limits)
    for i in range(46):
        cmd = a.step(ref,u,28.,0,-i,i==0)
        np.testing.assert_array_equal(cmd,b.step(ref,0))
        ref += cmd*limits[0]
