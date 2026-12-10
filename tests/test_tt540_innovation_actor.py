import numpy as np

from scripts.experimental import tt540_innovation_actor as e


def test_propagated_packet_is_not_an_exposure():
    m=e.Innovation()
    q=np.zeros(6)
    x=np.array([.01,-.51,.88,.05,-3.1,-1.3])
    y=x.copy();y[2]+=.03;y[5]=1.25
    f,v,_=m.read(2,x,0.,q,q)
    assert f and not v
    f,v,_=m.read(3,y,1/60,q,q)
    assert not f and not v
    assert m.last_t==2 and np.array_equal(m.last_x,x)
    f,v,phi=m.read(4,y,0.,q,q)
    assert f and v and phi[2]>.9
    assert m.last_t==4 and np.array_equal(m.last_x,y)


def test_update_uses_signed_physical_return_and_bounds_paid_anchor():
    x=np.r_[1.,np.zeros(e.D-1)]
    Z=[];y=[]
    for k in range(6):
        for a in e.OPTIONS:
            Z.append(dict(i=k,phi=x,a=a))
            y.append(1.+.6*a[0]-.4*a[1])
    w=e.estimate(Z,[x],y)
    z=np.tanh(2.5*(w@x))
    assert z[0]>0>z[1]
    assert np.linalg.norm(z,ord=1)<=.45+1.e-7


def test_presealed_source_and_win_carry_decks_do_not_overlap():
    p=e.check()
    before,after=[set(p['assessment'][i]['id'] for i in p[key]) for key in
                  ('practice_indices','assessment_indices')]
    future,held=[set(p['continuation_decks'][k]) for k in ('practice','held')]
    assert len(before)==12 and len(after)==8
    assert len(before|after|future|held)==sum(map(len,(before,after,future,held)))
    assert set(p['continuation_ids'])==future|held
    assert len(set(p['fingerprints'].values()))==len(p['fingerprints'])
