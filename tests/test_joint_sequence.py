from pathlib import Path
import gzip
import json

import numpy as np
import pytest

from scripts.continual import joint_sequence as a


def test_public_counts_and_initial_prior():
    u = np.zeros((8,3))
    u[1:] = 5
    w = np.ones((5,3,3,9))
    w[-1,2] = 0.
    assert a.decide(None)==0
    assert a.decide(a.lesson(u,np.zeros_like(u),w))==1
    u *= -1
    assert a.decide(a.lesson(u,np.zeros_like(u),w))==0
    with pytest.raises(ValueError):
        a.lesson(u,u+.01,w)


def test_no_late_packet_dependence():
    x = np.ones((20,35))
    w = np.ones((1,len(a.KNOTS),3))
    np.testing.assert_allclose(a.rates(x,6.5,w)[:,:7],a.rates(x[:7],6.5,w))


def test_each_choice_precedes_receipt():
    p = Path("artifacts/cl1947_joint_sequence/history.json.gz")
    data = json.loads(gzip.decompress(p.read_bytes()))
    for k,rows in data["paths"].items():
        for name in ("carry","first","alt_carry","alt_first","reverse","alt_reverse"):
            for i,r in enumerate(rows[name]):
                if i%6==0:
                    assert r["key"]=="broad"
                else:
                    earlier = rows[name][i-i%6 if name.endswith("first") else i-1]
                    j = earlier["cue"]^int(name.endswith("reverse"))
                    assert r["j"]==j
            assert data["report"][k][name]["n"]==sum(v["n"] for v in rows[name])
