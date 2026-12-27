"""CL1915 response fitting, command constraints and independent contact checks."""
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import velocity_match as motor, velocity_match_face as optics

ROOT = Path("artifacts/cl1915_velocity_match")


def load(name):
    with gzip.open(ROOT/name) as f:
        return json.load(f)


def test_causal_lags_and_wrong_joint_control():
    u = np.zeros((12,3))
    u[1:,0] = 8
    q = np.zeros_like(u)
    q[3:,0] = 4
    x,y = motor.readings(u,q)
    np.testing.assert_array_equal(x[:8,0],8*np.eye(8))
    np.testing.assert_array_equal(y[:8,0],np.eye(8)[1]*4)
    memory = motor.Memory()
    initial = np.zeros((3,8))
    np.testing.assert_array_equal(initial,memory.estimate(initial))
    memory.learn(u,q)
    fitted = memory.estimate(initial)
    assert fitted[0,1] == .25 and np.count_nonzero(fitted)==1
    np.testing.assert_array_equal(fitted[::-1],memory.estimate(initial,True))


def test_velocity_projection_has_zero_sum_and_bounded_support():
    for h in (6.,6.75,9.5):
        gain = motor.contribution(h,motor.GENERIC)
        np.testing.assert_array_equal(gain,optics.transfer(h,len(gain),motor.GENERIC))
        x,v = motor.correction(h,np.zeros(21),motor.GENERIC,motor.GENERIC)
        np.testing.assert_allclose(x.sum(0),0.,atol=1.e-12)
        assert (v==0).all() and (np.sum(gain*x,0)<0).all()
        assert np.max(abs(x))<=6.+1.e-12
        assert not x[np.arange(len(x))<h-5].any()
        assert not x[np.arange(len(x))>h+2].any()
    with pytest.raises(ValueError):
        motor.correction(np.nan,np.zeros(21),motor.GENERIC,motor.GENERIC)


def test_face_prior_matches_encoder_and_ignores_absent_images():
    f = optics.Face()
    readings = [(t/30.,[0.,t*.1,t*.1]) for t in range(8)]
    assert not f.learn([],readings,.04)
    np.testing.assert_array_equal(f.response(),optics.RIGID)
    body = motor.GENERIC
    u = np.arange(30).reshape(10,3)
    a = optics.forecast(5.5,u,body)
    assert a==optics.forecast(5.5,u,optics.coupling(body,f.response()))
    # Later writes cannot affect an earlier velocity.
    u[7:]+=100
    assert a==optics.forecast(5.5,u,body)


def test_projected_proxy_preserves_start_and_respects_slew_rate_and_range():
    origin = [-15,0,15]
    h = 8.25
    delta = optics.project(h,np.zeros(21),motor.GENERIC,motor.GENERIC,origin)
    assert not delta[:4].any()
    assert np.max(abs(delta))<=8.00001
    assert np.max(abs(np.diff(delta,axis=0)))<=7.00001
    for i,o in enumerate(origin):
        low,high = optics.limits(o)
        position = delta[:,i].cumsum()
        assert low-1.e-5 <= position.min() <= position.max() <= high+1.e-5


@pytest.mark.parametrize("name",["results.json.gz","follow.json.gz","contact.json.gz"])
def test_locked_artifacts(name):
    data = load(name)
    assert all(sha256(Path(path).read_bytes()).hexdigest()==value for path,value in data["pins"].items())
    if "rows" in data:
        assert data["holds"]==[190925,190926]
        assert [r["seed"] for r in data["rows"]]==list(range(190901,190925))
        assert [r["seed"] for r in data["rows"] if r["start"] is None]==[190907]


def test_match_and_face_use_past_experience_only():
    rows = load("results.json.gz")["rows"]
    shifted = load("follow.json.gz")["rows"]
    later = []
    for a,b in zip(rows,shifted,strict=True):
        assert a["base"]["pitch"]==b["base"]["pitch"]
        if a["start"] is not None:
            if a["i"]%6==0:
                assert a["carry"]["pitch"]==a["ready"]["pitch"]==a["wrong"]["pitch"]
                assert b["body"]["pitch"]==b["face"]["pitch"]==b["reverse"]["pitch"]
            else:
                later.append(a)
    assert len(later)==20
    for group in range(4):
        for k in ("generic","ready","wrong"):
            gain = [np.subtract(r["errors"][k],r["errors"]["carry"]) for r in later if r["i"]//6!=group]
            assert (np.mean(gain,axis=0)>0).all()


def test_only_local_velocity_changes_at_second_impact():
    records = load("contact.json.gz")["records"]
    for actor,rows in records.items():
        expected = {"base":(3,11,7),"recent":(0,7,2),"rehearsal":(1,10,4)}
        soft = [r for r in rows if r["level"]==.54]
        assert len(soft)==12 and sum(r["active"] for r in soft)==11
        assert tuple(sum(r[k]["n"]>0 for r in soft) for k in ("observed","impulse","rigid"))==expected[actor]
        for r in rows:
            a,b = [r[k]["hits"] for k in ("observed","impulse")]
            assert a[0]==b[0] and a[1][2:6]==b[1][2:6]
            assert a[1][0]-a[1][5]==b[1][0]
            if r["active"] and r["level"]==.54:
                assert a[1][5]<0
            for k in ("observed","impulse","rigid","settled"):
                s = r[k]
                assert len(s["shifts"])==len(s["upper"])==13
                assert s["floor"]==min(s["shifts"]) and s["strong"]==min(s["upper"])
                assert s["n"]==s["shifts"][6] and s["high"]==s["upper"][6]
