"""CL1512. Evaluator-only contact and integration diagnostics on CL1511 shots."""
from copy import copy, deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path("artifacts/cl1512_impact_resolution")
ARMS = ("carry", "omit")
FACTORS = (1, 2, 4, 8, 16)
WINDOW = 16


def cpu():
    return sum(r.ru_utime+r.ru_stime for r in map(resource.getrusage,
               (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)))


def point_speed(twist, offset, axis):
    """The normal component is invariant to the point's offset along the normal."""
    velocity = twist[3:] + np.cross(twist[:3], offset)
    return dict(surface=velocity.tolist(), drive=float(velocity@axis),
                center=float(twist[3:]@axis))


def onset(mj, m, d, c, blade, v, sample):
    # mj_step has advanced qpos/qvel but the collision, geom pose and cvel
    # correspond to the start of that integration interval.
    axis = c.frame[:3]*(1. if c.geom[0] == blade else -1.)
    n = d.geom_xmat[blade].reshape(3, 3)[:, 2]
    n = n*np.sign(n@axis)
    twist = np.empty(6)
    mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, blade, twist, 0)
    offset = c.pos-d.geom_xpos[blade]
    # Move from the solver midpoint to the physical blade surface.
    offset = offset-.5*c.dist*axis
    jac = np.empty((3, m.nv))
    mj.mj_jac(m, d, jac, None, d.geom_xpos[blade]+offset, m.geom_bodyid[blade])
    speed = point_speed(twist, offset, axis)
    np.testing.assert_allclose(speed["surface"], jac@v, rtol=0, atol=1e-10)
    return dict(sample=sample, depth_mm=-1e3*c.dist, axis=axis.tolist(), face=n.tolist(),
                loft_deg=float(np.rad2deg(np.arcsin(n[2]))), offset=offset.tolist(),
                angular=twist[:3].tolist(), **speed)


def state(mj, model, data, spec):
    x = np.empty(mj.mj_stateSize(model, spec))
    mj.mj_getState(model, data, x, spec)
    return x


def observe(mj, a, start, respond):
    """Read only. Tape the applied inputs after slew, clipping and motor limits."""
    samples = []
    original = a._aerodynamics
    m = a.model
    assert abs(m.opt.timestep-1./480) < 1e-14 and a.control_dt == 1./60

    def watch():
        original()
        d = a.data
        i = round(d.time/m.opt.timestep)-start
        if 0 <= i <= WINDOW:
            assert len(samples) == i
            samples.append((state(mj, m, d, mj.mjtState.mjSTATE_INTEGRATION),
                            state(mj, m, d, mj.mjtState.mjSTATE_USER),
                            m.actuator_forcerange.copy()))

    with patch.object(a, "_aerodynamics", watch):
        result = respond()
    assert len(samples) == WINDOW+1
    return result, samples


def projection(mj, flight, pos, vel):
    """First table contact or escape on the native isolated ball model."""
    from scripts.experimental.tt29_partner import _air
    m, d = flight.model, flight.data
    mj.mj_resetData(m, d)
    d.qpos[:] = pos
    d.qvel[:] = vel
    mj.mj_forward(m, d)
    spin = np.empty(3)
    net = m.geom("net").id
    touched = False
    for _ in range(round(2/m.opt.timestep)):
        mj.mju_rotVecQuat(spin, d.qvel[3:], d.qpos[3:])
        _air(d.xfrc_applied[1], d.qvel[:3], spin)
        mj.mj_step(m, d)
        for c in d.contact:
            if c.efc_address < 0:
                continue
            touched |= net in c.geom
            if any(g in flight.surface for g in c.geom):
                return dict(far=bool(c.pos[1] > 0 and abs(c.frame[2]) > .55),
                            net=touched, table=c.pos.tolist())
        if d.qpos[2] < .7 or d.qpos[1] > 1.39:
            return dict(far=False, net=touched, table=None)
    raise RuntimeError("Unresolved projection")


def replay(mj, a, flight, tape, factor, change=None):
    """Separate model and data. The native arena remains untouched."""
    m = copy(a.model)
    d = mj.MjData(m)
    ball, blade = a._geom_ids["ball"], a._racket_ids[1]
    q = slice(a._ball_joint, a._ball_joint+7)
    v = slice(a._ball_dof, a._ball_dof+6)
    spec = mj.mjtState
    m.opt.timestep /= factor
    mj.mj_setState(m, d, tape[0][0], spec.mjSTATE_INTEGRATION)
    first, release, active = None, None, []
    for i, (native, controls, limits) in enumerate(tape):
        mj.mj_setState(m, d, controls, spec.mjSTATE_USER)
        m.actuator_forcerange[:] = limits
        if factor == 1 and change is None:
            np.testing.assert_array_equal(state(mj, m, d, spec.mjSTATE_INTEGRATION), native)
        if i == WINDOW:
            break
        if change is not None and i == change[0]["sample"]:
            before, target = change
            d.qpos[q][:3] += .001*(before["depth_mm"]-target)*np.array(before["axis"])
        for j in range(factor):
            pre = d.qvel.copy()
            mj.mj_step(m, d)
            contacts = [c for c in d.contact if c.efc_address >= 0 and ball in c.geom]
            if contacts:
                c, = contacts
                assert blade in c.geom and release is None
                active.append(-1e3*c.dist)
                if first is None:
                    first = onset(mj, m, d, c, blade, pre, i+j/factor)
                    first["incoming"] = pre[v][:3].tolist()
                    first["initial_forward_kick"] = float((d.qvel[v]-pre[v])[1])
            elif first is not None and release is None:
                release = d.qvel[v][:3].tolist()
    assert release is not None and abs(d.time-tape[-1][0][0]) < 1e-10
    if change is not None:
        before, target = change
        assert first["sample"] == before["sample"] and first["incoming"] == before["incoming"]
        assert abs(first["depth_mm"]-target) < 1e-5
        assert abs(first["drive"]-before["drive"]) < 1e-6
        np.testing.assert_allclose(first["face"], before["face"], atol=1e-10, rtol=0)
    return dict(first=first, duration_ms=len(active)*1e3*m.opt.timestep,
                max_depth_mm=max(active), separation=release, exit=d.qvel[v][:3].tolist(),
                projection=projection(mj, flight, d.qpos[q], d.qvel[v]))


def pair(mj, a, flight, at, expected, respond):
    start = round(8*(at+min(expected[k]["time"] for k in ARMS)))-3
    rows = {}
    tapes = {}
    for k in ARMS:
        result, tape = observe(mj, a, start, lambda: respond(k))
        tapes[k] = tape
        motion = sha256(np.asarray(result.pop("trajectory")).tobytes()).hexdigest()
        assert motion == expected[k]["sha256"]
        for key, value in result.items():
            assert np.array_equal(value, expected[k][key]), (key, value, expected[k][key])
        runs = {str(f):replay(mj, a, flight, tape, f) for f in FACTORS}
        original = runs["1"]
        assert original["separation"] == expected[k]["exit"]
        assert start+original["first"]["sample"]+1 == round(8*(at+expected[k]["time"]))
        h = sha256()
        for sample in tape:
            for array in sample:
                h.update(array.tobytes())
        rows[k] = dict(legal=result["legal"], motion=motion, tape=h.hexdigest(), runs=runs)
    for k, other in zip(ARMS, reversed(ARMS)):
        before = rows[k]["runs"]["1"]["first"]
        target = rows[other]["runs"]["1"]["first"]["depth_mm"]
        rows[k]["swap"] = replay(mj, a, flight, tapes[k], 1, (before, target))
    return dict(start=start, height=expected["height"], **rows)


def run(pilot=False):
    sys.setrecursionlimit(6000)
    core = max(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    import mujoco as mj
    from . import fault_stability as old
    from scripts.experimental import tt1188_switch_witness as witness, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi, tt1065_rotary_transfer as body
    from scripts.experimental import tt29_rally_physics as physics, tt29_partner as partner, tt4_arena as arena
    bench, trial = old.bench, old.trial
    cases = [old.ROOT/f"case-{i}.json" for i in range(4)]
    prior = [json.loads(p.read_text()) for p in cases]
    pins = prior[0]["pins"]
    assert all(d["pins"] == pins for d in prior)
    assert all(old.cost.prior.digest(p) == h for p, h in pins.items())
    files = set(cases) | {Path(__file__), ROOT/"PROTOCOL.md", *(Path(x.__file__)
                          for x in (old, physics, partner, arena))}
    selected = [r for i in range(4) for r in json.loads((trial.ROOT/f"case-{i}.json").read_text())["rows"]
                if r["arms"]["carry"]["legal"] != r["arms"]["omit"]["legal"]]
    data = bench.base._read(trial.INPUT)
    ready = bench.base._read(env.S.C.NEAR.source.PLAN)["ready"]
    stand = bench.game.game.cap.opening.live.base.stand
    rows = []
    with (patch.object(bench.prior, "DECK", old.source.DECK), bench.context(old.source.Rally),
          stand.arena_context()):
        env.S.C.worker([core])
        a, res = env.S.M.WORLD[0]
        bench.game.game.cap.opening.geometry(a.model, "stock")
        a.max_steps = 1000000
        flight = physics.BallFlight(a)
        with (patch.object(witness.N, "S", far), witness.N.course(a),
              env.S.C.NEAR.local.partner.enabled([])):
            for base, previous in zip(selected, prior, strict=True):
                game = base["game"]
                assert (game, base["leg"]) == (previous["game"], previous["leg"])
                player = bench.game.player(body.Arm(), "carry")
                with old.previous.response(a, old.source.LEVELS[game]):
                    for i, j, p, t, agent, levels, reading in trial.prefixes(player, data["games"], game%4):
                        if (i, j) == (game, base["leg"]):
                            break
                    else:
                        raise ValueError("Absent CL1511 prefix")
                    assert t == base["at"] and reading == base["read"]
                    for expected in previous["cases"]:
                        def respond(k):
                            return old.respond(a, res, env, roi, ready, p, t, deepcopy(agent),
                                               levels[k], expected["height"])
                        row = pair(mj, a, flight, t, expected, respond)
                        rows.append(dict(id=base["id"], game=game, leg=j, **row))
                        print(base["id"], row["height"], round(cpu(), 2), flush=True)
                        if pilot:
                            print(json.dumps(rows[-1], allow_nan=False))
                            return
    assert len(rows) == 12
    doc = dict(rows=rows, mujoco=mj.__version__, pins=old.previous.practice.pins(files), cpu=cpu())
    with (ROOT/"results.json").open("x") as out:
        json.dump(doc, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")


if __name__ == "__main__":
    run(sys.argv[1:] == ["--pilot"])
