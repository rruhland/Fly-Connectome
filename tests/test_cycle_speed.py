"""Physical and provenance checks for the offline CL1429 interpretation."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import cycle_speed as s


def test_energy_equality():
    # Independent integration of the ballistic orbit including split steps.
    for n in [6,11,24]:
        for phase in range(22):
            up,down,rise = s.flight(n,phase)
            v,z,peak = up,0.,0.
            for i in range(1,22*n+1):
                k = (phase+i)%22
                v -= s.GRAVITY[k]
                z += v*s.DT[k]
                peak = max(peak,z)
            assert abs(z)<1e-11 and abs(down+v)<1e-11 and abs(peak-rise)<1e-11
            u = s.required(up,down,.68)
            assert abs(u+.68*(down+u)-up)<1e-10
            if n==11:
                assert .164 < rise < .166


def test_cyclic_linear_convolution():
    rng = np.random.default_rng(1429)
    h = rng.normal(size=(31,22,3))
    q = rng.normal(size=(7,3))
    for at in (-1,0,1):
        expected = sum(h[i]@q[(at-i)%7] for i in range(len(h)))
        actual = (np.roll(s.fold(h,7),at,axis=1)*q).sum((1,2))
        np.testing.assert_allclose(actual,expected,atol=1e-11)


def test_wrap_and_initial_ramp():
    o = np.array([-24.,0.,24.])
    rng = np.random.default_rng(142900)
    for n,cap in [(6,4),(11,8),(24,4)]:
        x = rng.normal(size=(n,3))
        optimum,u = s.maximize(x,s.constraints(o,n,cap),True)
        assert abs(min((np.roll(x,i,axis=0)*u).sum() for i in (-1,0,1))-optimum)<1e-7
        q = s.integer(u,o,cap)
        ramp = s.join(q,15)
        np.testing.assert_array_equal(ramp[-n:],q)
        np.testing.assert_array_equal(ramp,np.rint(ramp))
        assert abs(ramp+o).max()<=34 and abs(ramp).max()<=34
        v = np.diff(ramp,axis=0,prepend=np.zeros((2,3)))
        assert abs(v).max()<=8 and abs(np.diff(v,axis=0)).max()<=cap


@pytest.mark.parametrize('filename',['results.json','sensitivity.json','desk.json'])
def test_pins(filename):
    d = json.loads((s.ROOT/filename).read_text())
    assert len({r['seed'] for r in d['rows']})==8
    for path,digest in d['pins'].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==digest


def test_archive_agreement():
    d = json.loads((s.ROOT/'results.json').read_text())
    assert d['verification']['contacts']==745
    assert d['verification']['worst']<1e-7
    for row in d['rows']:
        for k,q in row['conditions'].items():
            s.validate(np.array(q['command']),np.array(row['origin']),4 if k=='smooth' else 8)
            assert abs(q['choice']['limit']-q['checks']['continuous']['minimum'])<.008
    desk = json.loads((s.ROOT/'desk.json').read_text())
    assert desk['summary']['all']['passes']==[0,0,0,4,8,8]
    assert desk['summary']['combined_height']['passes']==[0,0,0,0,0,4]
