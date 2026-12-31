import numpy as np
import pytest
from scripts.continual import desk_law58 as law


def test_paired_exchange():
    a=np.arange(72).reshape(8,-1)
    mask=np.ones(5)
    b=law.exchange(a,mask)
    np.testing.assert_array_equal(law.exchange(b,mask),a)
    np.testing.assert_array_equal(b[:,:2],a[:,:2])
    np.testing.assert_array_equal(b[:4,2:],a[4:,2:])
    with pytest.raises(ValueError):
        law.exchange(a[:4],mask)


def test_matching_normal_response_off_center():
    p=np.zeros((1,192))
    p[0,143]=.08
    p[0,142]=.3
    first=np.array([[0.,0.,.038,0.,0.,0.,.60]])
    x=law.freeze(p,first,False)
    np.testing.assert_allclose(x[0,[109,142,143]],[.60+1.60*.16,0.,.08])
    y=law.freeze(p,first,True)
    np.testing.assert_allclose(y[0,[109,142,143]],[.60,0.,0.])
    assert p[0,142]==.3


def test_actual_low_and_first_departure():
    d=law.delivery.read(law.ROOT/"responses.json.gz")["records"]["joint"]["controlled"]
    original=law.first(d["orig"])
    assert len(original)==54
    for key in ("no_speed","constant"):
        np.testing.assert_allclose(law.first(d[key]),original,rtol=0.,atol=1.e-12)
