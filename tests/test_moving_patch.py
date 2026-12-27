"""Independent checks on the CL1703 moving point relaxation."""
import json

import numpy as np
import pytest

from scripts.continual import moving_patch as model
from scripts.continual.moving_patch import cycle, PITCH, ROLL, END, TICK


@pytest.fixture(scope="module")
def p():
    return np.array(json.loads(cycle.PREFIX.read_bytes())["rows"][0]["params"])


def test_roll_kinematics(p):
    pitch = p[1:4]+TICK*p[111:114]*p[31:58].reshape(3, 9)[:, -1]
    def z(roll):
        h = np.cos(pitch.sum())
        return h*(np.sin(roll)*p[27]+np.cos(roll)*p[29])
    q = p[4]+p[114]*TICK
    assert model.roll_lever(p) == pytest.approx((z(q+1.e-6)-z(q-1.e-6))/2.e-6, abs=1.e-10)
    assert np.allclose(model.roll_response(7).reshape(7, len(END), 7)[:, END <= .21], 0)


def test_polygon_contains_unit_circle():
    y = model.polygon(8)
    theta = np.arange(9000)*2*np.pi/9000
    projected = np.column_stack([np.sin(theta), np.cos(theta)])@y.T
    assert projected.max(axis=1).min() >= 1.-1.e-10
    assert np.linalg.norm(y, axis=1).max() == pytest.approx(1/np.cos(np.pi/8))


@pytest.mark.parametrize("n", [6, 13])
def test_conditional_mean_includes_nonidentical_flights(p, n):
    # Four different contact sites on a closed path. Test short overlapping
    # command histories and both sides of the final .04 read.
    vertices = model.polygon(8)
    axes = PITCH+ROLL
    envelope = model.build(p, n, model.center(p, n), axes, vertices)
    rng = np.random.default_rng(1703+n)
    count = 4
    tape = rng.choice([-1, 0, 1], size=(n*count, 4))
    gains = p[31:58].reshape(3, 9)
    delayed = sum(np.roll(tape[:, :3], k, axis=0)*g for k,g in
                  enumerate(np.diff(gains, prepend=np.zeros((3, 1)), axis=1).T))
    rate = (delayed-np.roll(delayed, 1, axis=0))*30*TICK
    # Generate an independent long-history first-order roll trace.
    state = 0.
    roll = np.empty(len(tape))
    for _ in range(5):
        for i, row in enumerate(tape):
            roll[i] = state
            state += .65*(row[-1]-state)
    starts = np.arange(count)*n
    idx = [1, 4, 4, 7]
    features = np.zeros((len(vertices), envelope.box.shape[0]//len(vertices)))
    for j, t in zip(idx, starts, strict=True):
        block = tape[(t+np.arange(-10, n)) % len(tape)]
        features[j] += np.r_[block.T.ravel(), roll[t], 1.]/count
    x = features.ravel()
    np.testing.assert_allclose(envelope.equality@x, envelope.target, atol=1.e-12)
    assert (envelope.a@x).max() <= 1.e-12
    velocity = np.repeat(np.roll(rate, 1, axis=0), len(END), axis=0)
    velocity[np.tile(END > .96, len(tape))] = rate
    drive = np.repeat(.65*(tape[:, -1]-roll)*(30*TICK/.79), len(END))
    drive[np.tile(END <= .21, len(tape))] = 0.
    base = velocity@(cycle.levers(p)/TICK) + model.roll_lever(p)*drive
    full = base+sum(cycle.flex(base[:, None], m)[:, 0] for m in p[128:138].reshape(2,5))
    rows = starts[:, None]*len(END)+np.arange(len(END))
    local = -vertices[idx, 0, None]*velocity[rows].sum(axis=2)+vertices[idx, 1, None]*drive[rows]
    np.testing.assert_allclose(envelope.base@x, full[rows].mean(0), atol=1.e-12)
    np.testing.assert_allclose(envelope.rotation@x, local.mean(0), atol=1.e-12)


def test_constraints_on_conditional_sequences(p):
    n = 6
    shape = model.build(p, n, model.center(p,n), ROLL, [[0., 1.]])
    def feasible(u):
        x = np.r_[u, 0., 1.]
        return np.all(shape.a@x <= 1.e-10)
    assert feasible([0]*8)
    assert not feasible([0,0,0,0,0,0,0,5])  # legal magnitude and step, too abrupt
    assert not feasible([0,4,12,21,25,25,25,25])
    assert not feasible([35]*8)


def test_consistent_bounds_against_fixed_offset_and_center(p):
    from scripts.continual import moving_patch_score as audit
    n = 12
    base = model.center(p, n)
    central, _, _ = model.screen(p, n, base)
    pitch = model.build(p, n, base, PITCH, [[1,0],[-1,0]])
    roll = model.build(p, n, base, ROLL, [[0,1],[0,-1]])
    joint = model.build(p, n, base, PITCH+ROLL, model.polygon(8))
    ref = json.loads(audit.LEVER.read_bytes())["rows"][0]["rows"][n-6]
    assert ref["period"] == n
    fixed = ref["curves"]["settled"]["0.076"]
    j = int(np.argmin(abs(END-fixed["phase"])))
    limit = joint.upper(j, .076)[0]
    assert limit >= fixed["best"]-1.e-7
    assert limit <= pitch.upper(j, .076)[0]+roll.upper(j, .076)[0]+1.e-7
    assert central[j] == pytest.approx(pitch.upper(j, 0.)[0]+roll.upper(j, 0.)[0], abs=1.e-7)


def test_saved_bounds_and_pins():
    from hashlib import sha256
    from pathlib import Path
    from scripts.continual import moving_patch_score as audit
    data = json.loads((audit.ROOT/"results.json").read_bytes())
    for filename, expected in data["pins"].items():
        assert sha256(Path(filename).read_bytes()).hexdigest() == expected
    assert len(data["rows"]) == 4
    for r in data["rows"]:
        assert [p["period"] for p in r["periods"]] == list(range(6,19))
        for p in r["periods"]:
            for tag, m in p["radii"].items():
                tight = np.asarray(m["center"])+float(tag)*np.asarray(m["angular"])
                assert list(np.flatnonzero(tight >= p["demand"]*.85)) == [i for i,*_ in m["square"]]
                for i, a, b in m["square"]:
                    tight[i] = min(tight[i], a+b)
                assert list(np.flatnonzero(tight >= p["demand"])) == [i for i,_ in m["refined"]]
                for i, v in m["refined"]:
                    tight[i] = min(tight[i], v)
                np.testing.assert_allclose(tight, m["upper"])
                assert tight.max()/p["demand"] == pytest.approx(m["exact"])
