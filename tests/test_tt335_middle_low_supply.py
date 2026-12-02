import numpy as np

from scripts.experimental import tt335_middle_low_supply as s


def test_three_real_route_families_retain_the_original_suffix_and_never_touch_first():
    c=s.seal()['assessment'][0];r=s.options(c,1)
    assert s.options(c,0)==s.ORIGINAL(c,0)
    assert r[3:]==s.ORIGINAL(c,1)[3:]
    assert r==s.options(c,1) and r[:3]!=s.options(c,2)[:3]
    assert len({z['stratum'] for z in r[:3]})==3
    for z in r[:3]:
        assert tuple(z['cell']) in s.OP.atlas().records


def test_complete_depth_validates_actual_contiguous_low_middle_only():
    t=np.arange(33)/480
    x=np.linspace(-.19,-.12,len(t));y=-1.38-3.2*t;z=.974+0*t
    p=np.column_stack((t,x,y,z,np.zeros_like(t),np.full_like(t,-3.2),np.zeros_like(t)))
    ok=s.low.through(p,s.GEOMETRY)
    assert ok['low'] and ok['right']
    assert s.low.through(p[:23],s.GEOMETRY) is None
    p[12,3]=1.011
    assert not s.low.through(p,s.GEOMETRY)['low']
