import pytest
import numpy as np

from scripts.continual import rival_drive51 as m
from scripts.continual import rival_drive51_score as report


def test_pressure_mirror():
    z=np.arange(11)*2.
    t=np.full((46,5),.19)
    d=m.proposed()
    assert d.shape==(83,10)
    np.testing.assert_array_equal(d[1:42],-d[42:])
    np.testing.assert_array_equal(t,m.drive(t,z,[1.],d[0]))
    sign=np.array([-1,1,1,1,-1])
    np.testing.assert_allclose(m.drive(t,z,[.1],d[37])*sign,m.drive(t*sign,z,[-.1],d[37]))


def test_finite_and_bounded():
    t=np.zeros((46,5))
    a=m.drive(t,np.zeros(11),[.1],np.full(10,1.e3))
    assert a.max()==.8 and not a[-1].any()
    with pytest.raises(ValueError):
        m.drive(t,np.zeros(11),[.1],np.full(10,np.nan))


def test_screen_counts_unique_losses():
    r=[dict(prior=2,n=0),dict(prior=0,n=46),dict(prior=0,n=1)]
    a=report.compare(r)
    assert a["new"]==2 and not a["advance"] and a["lost"]==1
    assert report.compare(r+[dict(prior=0,n=1)])["advance"]
