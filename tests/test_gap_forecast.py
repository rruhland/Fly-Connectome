import numpy as np
from scripts.continual.gap_forecast import Player,Response,key


def test_online_kernel_matches_batch():
    rng = np.random.default_rng(71)
    p = Response('both')
    for j in range(17):
        p.write(rng.normal(size=6)*.05+[.1,1.,.4,0.,-4.,0.],None,rng.normal(size=2))
    k = 1+p.x@p.x.T+np.exp(-.5*np.sum((p.x[:,None]-p.x[None])**2,axis=-1))
    np.testing.assert_allclose(p.inv,np.linalg.inv(k+.25*np.eye(len(k))),atol=1.e-11)
    f = np.array([-.1,1.,.4,0.,-4.,.5])
    np.testing.assert_allclose(p.predict(f,None),p.predict(f*[-1,1,1,-1,1,1],None)*[-1,1])


def test_unplayed_stock_and_missing_readings_are_not_written():
    a = Player()
    f = np.ones(6)
    for u in range(1,9):
        a.learn(f,f,None,[.1,.2],u)
    a.learn(f,f,None,[np.nan,.2],0)
    assert a.late.x is None and a.early.x is None
    a.learn(f,f,None,[.1,.2],0)
    assert a.prepare(f,f,None)[0]==a.strike(f,None)[0]==2
