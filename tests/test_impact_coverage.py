import gzip
import json
from pathlib import Path
import numpy as np
import pytest

from scripts.continual import impact_coverage as motor


def test_zero_residual_is_identical_and_nonmutating():
    x = np.arange(350).reshape(10,35)
    w = np.zeros((2,motor.SIZE))
    w[1,0] = 2.
    y = motor.apply(x,7.,w)
    np.testing.assert_array_equal(y[0],x)
    np.testing.assert_array_equal(y[1,:,:2],x[:,:2])
    assert y[1,0,2]>x[0,2]
    with pytest.raises(ValueError):
        motor.apply(x,7.,w[:,:-1])


def test_reward_exposure():
    a = np.array([[1.,0.],[2.,2.]])
    b = np.zeros_like(a)
    narrow = motor.reward(b,a,b,False)
    broad = motor.reward(b,a,b,True)
    assert narrow[0]==narrow[1] and broad[0]>broad[1]


def test_missed_activation_remains_in_panel():
    data = json.loads(gzip.decompress(Path("artifacts/cl1926_impact_coverage/results.json.gz").read_bytes()))
    group = data["rows"]["soft"]
    assert len(group)==12
    missed, = [r for r in group if r["start"] is None]
    assert missed["seed"]==190907
    assert not any(missed[k]["n"] for k in ("base","broad","narrow","fixed"))
