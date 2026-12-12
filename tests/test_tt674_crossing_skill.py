import numpy as np
from scripts.experimental import tt674_crossing_skill as T


def test_arrival_projection_matches_for_distinct_approaches_to_same_region():
    t = .1
    def packet(v):
        x = [.1-v*t,-1.13,1.02-1.1*t+4.905*t*t,v,-4.,1.1]
        return T.L.key(x)
    a,b = T.keys(np.stack([packet(-.6),packet(.6)]))["crossing"]
    np.testing.assert_allclose(a,b,atol=1.e-10)
    np.testing.assert_allclose(a,[.1/.16,.02/.06,0.],atol=1.e-10)
    assert T.keys(packet(-.6))["direction"][3]<0<T.keys(packet(.6))["direction"][3]
