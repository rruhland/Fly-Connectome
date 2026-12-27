import numpy as np
import pytest
from scripts.continual import joint_surplus as motor


def test_readout_protects_prefix():
    x = np.ones((9,35))
    w = np.zeros((2,31))
    w[1,-1] = .32
    r = motor.rates(x,6.5,5,w)
    np.testing.assert_array_equal(r[0,:5],x[:5])
    np.testing.assert_array_equal(r[0], motor.source.apply(x,6.5,5,w[:1,:-1])[0])
    np.testing.assert_allclose(r[1,5:,5::11],0.,atol=1e-14)
    with pytest.raises(ValueError):
        motor.rates(x,6.,2,w[:,:-1])


def test_paired_loss_values_the_same_release():
    n = np.array([[[2,2],[1,1]],[[2,1],[1,2]]])
    q = np.zeros_like(n)
    single = motor.advantage(n,n,q,q,False)
    paired = motor.advantage(n,n,q,q,True)
    assert single[0]==single[1]==paired[0]>paired[1]
    with pytest.raises(ValueError):
        motor.advantage(n[0],n,q,q,True)


def test_result_matches_locked_readout():
    import gzip
    import json
    from pathlib import Path
    path = Path("artifacts/cl1924_joint_surplus")
    rows = json.loads(gzip.decompress((path/"results.json.gz").read_bytes()))["rows"]["transfer"]
    assert len(rows)==48
    for k in ("independent","paired"):
        assert all(r[k]["n"]>0 for r in rows)
        assert all(len(r[k]["shifts"])==13 for r in rows)
        assert all(r[k]["n"]==r[k]["shifts"][6] for r in rows)
