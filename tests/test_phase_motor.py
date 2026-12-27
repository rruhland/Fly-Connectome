"""CL1907. Causality, timing and movement audit."""
from pathlib import Path
import gzip
import hashlib
import json
import numpy as np
import pytest

from scripts.continual import phase_motor as actor, phase_motor_score as audit


def load(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def test_prefix_and_public_limits():
    rng = np.random.default_rng(327)
    x,w = rng.normal(size=(24,35)),rng.normal(size=(4,actor.SIZE))
    y = actor.rates(x,6.1,w)
    np.testing.assert_array_equal(y[:,:,:2],np.repeat(x[None,:,:2],4,axis=0))
    x[:,2:] *= -300.
    np.testing.assert_allclose(y[:,:11],actor.rates(x[:11],6.1,w))
    with pytest.raises(ValueError):
        actor.rates(x,np.nan,w)


def test_cancel_old_rate_bias():
    y = actor.rates(np.ones((18,35)),6.,np.zeros((2,actor.SIZE)))
    a = y[:,:,2:].reshape(2,18,3,11)
    for u,v in ((-28,2),(6,-7),(14,0)):
        np.testing.assert_allclose(a[:,:,:,2]*u/24+a[:,:,:,3]*v/8+.32*v-.10*u,0.,atol=1.e-12)


def test_active_jerk():
    quality = audit.grade.prior.verifier.quality.motion_quality
    q = np.random.default_rng(1907).normal(size=(7,24,5)).cumsum(axis=1)
    q[:,10:15] = q[:,9:10]
    speed,jerk = audit.train.roughness(q)
    for j,s in enumerate(q):
        r = quality.score(np.arange(24)/30.,s,quality.AXES)["arm"]
        np.testing.assert_allclose([speed[j],jerk[j]],[r["speed"],r["jerk_per_speed"]])


def test_miss_blocks_later_credit():
    h = np.zeros((2,16,7))
    h[:,1:4,:4] = [.051,.045,0.,.3]
    h[0,2,0] = .05
    assert audit.train.reward(h,.31)[1].tolist()==[1,3]
    assert audit.train.reward(h,.3)[1].tolist()==[0,0]


def test_archive_split():
    model = load(audit.MODEL)
    study = load(audit.RESULT)
    assert study["selected"]==max(model["results"],key=lambda k:model["results"][k]["score"])
    for obj in (model,study):
        for name,h in obj["pins"].items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
    assert len(study["holds"])==18
    for name,rows in study["rows"].items():
        if name in ("practice","later"):
            assert len(rows)==(32 if name=="practice" else 16)
            assert all((r["i"]%6<4)==(name=="practice") for r in rows)
        for role in audit.ROLES:
            report = study["report"][name][role]
            assert sum(r[role]["n"] for r in rows)==report["n"]
            assert sum(audit.protected(r["base"],r[role]) for r in rows)==len(report["strict"])
            for r in rows:
                s = r[role]
                assert s["n"]==s["shifts"][6] and s["high"]==s["upper"][6]
                assert s["strong"]==min(s["upper"]) and s["floor"]==min(s["shifts"])
                assert all(a>=b for a,b in zip(s["shifts"],s["upper"],strict=True))
