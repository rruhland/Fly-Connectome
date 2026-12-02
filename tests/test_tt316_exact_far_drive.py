import numpy as np
import pytest

from scripts.experimental import tt29_partner as stock, tt316_native_driver as alternate


def test_order_sensitive_native_force_matches_python():
    drive=alternate.Driver()
    if drive.native is None:
        pytest.skip('Reviewed private numerical ABI/compiler is not installed')
    rng=np.random.default_rng(316)
    def orientation():
        vector=rng.normal(size=3)
        return stock._face(vector/np.linalg.norm(vector))
    for _ in range(24):
        base,center,velocity=rng.normal(size=(3,3))
        quat=orientation()
        strike=stock.Stroke(0.,.400,rng.normal(size=(6,3)),center,velocity,quat,base)
        phases=(0.,.002,.234,.400-1/480,.400,.407,.428,.478,.61)
        for t in phases:
            q=np.r_[rng.normal(size=3),orientation()]
            v=rng.normal(size=6)
            for stroke in (None,strike):
                args=(q,v,t,1/480,stroke,base,quat)
                expected=np.empty(6)
                result=np.empty(6)
                stock._drive(expected,*args)
                drive(result,*args)
                assert result.tobytes()==expected.tobytes()
    assert drive.fast_calls==24*(len(phases)*2-1)
    assert drive.fallback_calls==24


def test_unsupported_array_and_patch_go_back_to_preserved_driver():
    drive=alternate.Driver()
    q=np.r_[.1,.2,.3,1.,0.,0.,0.]
    v=np.arange(6,dtype=float)
    args=(q,v,.2,1/480,None,np.zeros(3),q[3:])
    out=np.zeros(12)
    expected=np.empty(6)
    stock._drive(expected,*args)
    with alternate.enabled() as bound:
        assert stock._drive is bound
        stock._drive(out[::2],*args)
        assert bound.fallback_calls==1
    assert stock._drive is alternate.STOCK
    assert out[::2].tobytes()==expected.tobytes()
    assert (out[1::2]==0).all()
