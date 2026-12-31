"""Offline CL2030 generator and isolated free-flight checks. No match is started."""

from copy import deepcopy
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from scripts.continual import rally_mixture as model, rally_mixture_audit as audit
from scripts.continual import rally_mixture_sources as sources


@pytest.fixture(scope="module")
def bank():
    return model.load()


def test_historical_split(bank):
    fit = sources.training()
    assert model.digest(fit) == bank.calibration
    held, origins, _ = sources.held(fit["shots"])
    assert len(bank.x) == 504 and len(held) == 160
    assert (len(fit["origins"]), len(origins)) == (28, 8)
    assert all(2400 <= int(Path(s["path"]).parent.name[2:6]) < 2428 for s in fit["origins"])
    assert all(2428 <= int(Path(s["path"]).parent.name[2:6]) < 2436 for s in origins)


def test_partition_and_moments(bank):
    rng = np.random.default_rng(203009)
    groups = bank.groups.reshape(model.PARTITIONS, -1, model.GROUP)
    for partition in groups:
        assert np.array_equal(np.sort(partition.ravel()), np.arange(len(bank.x)))
        for indices in partition:
            x = bank.x[indices]
            q, _, _ = bank.mix(rng, x)
            y = q @ x
            assert bank.admissible(y)
            np.testing.assert_allclose(q.T @ q, np.eye(model.GROUP), atol=1e-13)
            np.testing.assert_allclose(y.sum(0), x.sum(0), atol=1e-11)
            np.testing.assert_allclose(y.T @ y, x.T @ x, atol=1e-10)


def test_reduced_angle_preserves_source_group(bank, monkeypatch):
    monkeypatch.setattr(model, "ATTEMPTS", 1)
    rng = np.random.default_rng(203010)
    for group in bank.groups:
        x = bank.x[group]
        q, tries, halves = bank.mix(rng, x)
        if halves:
            assert tries == 1 and bank.admissible(q @ x)
            assert not np.allclose(x, q @ x)
            np.testing.assert_allclose(q.sum(0), np.ones(model.GROUP), atol=1e-13)
            np.testing.assert_allclose(q.T @ q, np.eye(model.GROUP), atol=1e-13)
            return
    pytest.fail("No reduced angle tested")


def test_impossible_bounds_stop(bank, monkeypatch):
    monkeypatch.setattr(bank, "admissible", lambda rows: False)
    with pytest.raises(RuntimeError):
        bank.issue(203001, 99, 0)


def test_random_access_and_untampered_reissue(bank):
    keys = [(203001, 0, 0), (203001, 0, 1), (203001, 1, 0), (203002, 0, 0),
            (2**32 - 1, 2**32 - 1, 2**32 - 1)]
    samples = [bank.issue(*key) for key in keys]
    assert len({r["physical_sha256"] for r in samples}) == len(keys)
    assert len({r["shot"]["id"] for r in samples}) == len(keys)
    for r in reversed(samples):
        s = bank.verify(json.loads(model.canonical(r)))
        assert s == r["shot"] and set(s) == {"id", *model.FIELDS}
        assert s["id"] >= 1 << 96
        np.random.SeedSequence((s["id"], 0, 4))  # same integer type as a reset
        for key in ("weights", "shot", "source_ids"):
            forged = deepcopy(r)
            forged[key]["pos_x" if key == "shot" else 0] += 1
            with pytest.raises(ValueError):
                bank.verify(forged)


def test_invalid_addresses(bank):
    for address in ((-1, 0, 0), (0, False, 0), (0, 0, 2**32), (91000000, 0, 0), (91099999, 0, 0)):
        with pytest.raises(ValueError):
            bank.issue(*address)


def test_joint_proximity():
    a = np.zeros((1, 9))
    b = np.zeros((2, 9))
    b[0, 0] = .031
    b[1, 3] = .151
    assert audit.proximity(a, b, np.ones(9))["broad"] == 0
    b[0, 0] = .03
    assert audit.proximity(a, b, np.ones(9))["broad"] == 1


def test_free_sphere_against_isolated_solver(bank):
    # Compile only a free ball, without a table, player, opponent or referee.
    import mujoco
    xml = ElementTree.parse("scripts/experimental/tt4_arena.xml")
    options = ElementTree.tostring(xml.find("option"), encoding="unicode")
    ball = ElementTree.tostring(xml.find(".//body[@name='ball']"), encoding="unicode")
    scene = f"<mujoco>{options}<worldbody>{ball}</worldbody></mujoco>"
    m = mujoco.MjModel.from_xml_string(scene)
    d = mujoco.MjData(m)
    coefficients = json.loads(audit.FIT.read_bytes())["held_scores"]["match_fit"]["coefficients"]
    drag, lift = coefficients
    x = bank.x[:3]
    planes, margins = audit.flight(x, coefficients)
    for row, plane, margin in zip(x, planes, margins, strict=True):
        mujoco.mj_resetData(m, d)
        d.qpos[:3] = row[:3]
        d.qvel[:] = row[3:]
        for _ in range(480):
            p = d.qpos[:3].copy()
            v = d.qvel[:3]
            spin = np.empty(3)
            mujoco.mju_rotVecQuat(spin, d.qvel[3:], d.qpos[3:])
            d.xfrc_applied[1, :3] = m.body_mass[1] * (-drag * np.linalg.norm(v) * v + lift * np.cross(spin, v))
            d.xfrc_applied[1, 3:] = -.18 * m.body_inertia[1] * spin
            mujoco.mj_step(m, d)
            q = d.qpos[:3]
            if p[1] < 0 <= q[1]:
                height = p[2] - (q[2] - p[2]) * p[1] / (q[1] - p[1])
                np.testing.assert_allclose(height - .1725, margin, atol=1e-12, rtol=0)
            if q[2] < .02:
                delta = (.02 - q[2]) / d.qvel[2]
                pos = q[:2] + delta * d.qvel[:2]
                np.testing.assert_allclose(np.r_[pos, d.time + delta], plane, atol=1e-12, rtol=0)
                break
        else:
            pytest.fail("Solver did not cross the plane")
