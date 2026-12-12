"""Independently count free flights, verify command reissue and check full CAD."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1060_bounce_world as W, tt1061_wrist_bounce as V
from .tt4_arena import BALL_RADIUS, mujoco
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_so101 import BLADE, GRIP_BODY, CAMERA_BODY
from .tt29_arm_clearance import ArmClearance
from .tt29_rally_physics import RallyArena

ROOT = Path('artifacts/tt1063_bounce_replay')
FIRST = Path('artifacts/tt1068_first_switch')
WRIST = Path('artifacts/tt1070_wrist_switch')


def audit_cad():
    """A geometry-only copy, using original high-resolution SO-101 meshes."""
    a = RallyArena(detail='cad')
    guard = ArmClearance(a.model)
    # Standard TT29 skips adjacent parts of the held assembly. Additionally
    # measure the blade against the gripper, moving jaw, PCB, bracket and
    # glass. Report any interference separately from nonadjacent clearances.
    group = {GRIP_BODY, 'learner_moving_jaw_so101_v1', 'learner_wrist_camera_mount', CAMERA_BODY}
    guard.grip = [i for i, b in enumerate(a.model.geom_bodyid)
                  if a.model.body(b).name in group and a.model.geom_group[i] != 3]
    assert guard.grip
    a.close()
    return guard


class Audit:
    """Watch the native contacts before running TT1060's scorer."""

    def __init__(self, a, guard):
        self.court = a
        self.guard = guard
        self.blade = a.model.geom(BLADE).id
        self.ball = a.model.geom('ball').id
        self.shadow = mujoco.MjData(guard.model)
        assert guard.model.nq == a.model.nq
        assert [guard.model.joint(i).name for i in range(guard.model.njnt)] == [
            a.model.joint(i).name for i in range(a.model.njnt)]
        self.nearest = None
        self.blade_gap = .025
        self.samples = 0
        self.impacts = []
        self.touching = False
        self.flight = None
        self.paid = []
        self.score_step = a._contacts

    def geometry(self):
        m, d = self.guard.model, self.shadow
        d.qpos[:] = self.court.data.qpos
        mujoco.mj_kinematics(m, d)
        near = min(self.guard.distances(d, horizon=.025, update=False),
                   key=lambda r: r[2], default=None)
        if near is not None and (self.nearest is None or near[2] < self.nearest[2]):
            self.nearest = (*near, self.samples)
        blade = m.geom(BLADE).id
        for other in self.guard.grip:
            dist = mujoco.mj_geomDistance(m, d, blade, other, .025, None)
            self.blade_gap = min(self.blade_gap, dist)
        self.samples += 1

    def watch(self, incoming):
        a = self.court
        d = a.data
        self.geometry()
        t = d.time
        p = d.geom_xpos[self.ball]
        axis = d.geom_xmat[self.blade].reshape(3, 3)[:, 2]
        touches = [c for c in d.contact if c.efc_address >= 0 and self.ball in c.geom]
        hit = next((c for c in touches if self.blade in c.geom), None)
        if hit is not None and not self.touching:
            normal = hit.frame[:3] if hit.geom[0] == self.blade else -hit.frame[:3]
            row = dict(start=t, hit_z=float(p[2]), incoming=incoming[2],
                       alignment=abs(float(axis @ normal)), up=float(normal[2]), gap=0.)
            self.impacts.append(row)
            self.flight = row
        if self.flight is not None and not touches:
            r = self.flight
            if self.touching:
                r.update(launch=t, launch_vz=incoming[2], high=float(p[2]))
            # Compute distance to a finite capped cylinder directly, independently
            # of the scoring code's mj_geomDistance call.
            relative = p - d.geom_xpos[self.blade]
            h = float(relative @ axis)
            radius, depth = a.model.geom_size[self.blade, :2]
            radial = np.linalg.norm(relative - axis*h)
            gap = np.hypot(max(0., radial - radius), max(0., abs(h) - depth)) - BALL_RADIUS
            r['gap'] = max(r['gap'], float(gap))
            r['high'] = max(r['high'], float(a.ball[2]))
            if a.velocity[2] <= 0.:
                r.update(apex=t, rise=r['high']-r['hit_z'], air=t-r['launch'])
                if (r['incoming'] < -.25 and r['launch_vz'] > .25 and
                        r['launch']-r['start'] <= .032 and r['rise'] >= .045 and
                        r['air'] >= .065 and r['gap'] >= .01 and
                        r['alignment'] > .95 and r['up'] > .55):
                    self.paid.append((len(self.impacts), t))
                self.flight = None
        self.touching = hit is not None
        self.score_step(incoming)

    def check(self, tape):
        nsteps = round(tape['time']/self.court.model.opt.timestep)
        assert self.samples == nsteps+1
        assert self.nearest[2] > 0
        observed = [(e['index'], e['time']) for e in tape['events'] if e['kind'] == 'bounce']
        assert self.paid == observed and len(self.paid) == tape['score']
        assert len({i for i, _ in observed}) == tape['score']
        assert len(self.impacts) == sum(e['kind'] == 'contact' for e in tape['events'])
        return dict(samples=self.samples, nearest=self.nearest, blade_gripper_m=self.blade_gap,
                    impacts=self.impacts, verified=self.paid)


def shell_vertices(guard, a):
    """Verify whether actual mesh vertices are inside the blade at reset."""
    m, d = guard.model, mujoco.MjData(guard.model)
    d.qpos[:] = a.data.qpos
    mujoco.mj_kinematics(m, d)
    b = m.geom(BLADE).id
    radius, depth = m.geom_size[b, :2]
    rows = []
    for g in guard.grip:
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        j = m.geom_dataid[g]
        k = m.mesh_vertadr[j]
        verts = m.mesh_vert[k:k+m.mesh_vertnum[j]]
        pos = verts @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        x = (pos - d.geom_xpos[b]) @ d.geom_xmat[b].reshape(3, 3)
        gap = np.maximum(np.linalg.norm(x[:, :2], axis=1)-radius, abs(x[:, 2])-depth)
        rows.append(dict(shell=guard.labels[g], inside=int(np.sum(gap < 0)), margin=float(gap.min())))
    return rows


def replay(path, guard, *, rgb=True):
    z = _read(path)
    assert z['protocol'] == _hash(path.parent/'protocol.json')
    tape = z['trial']
    start = process_time()
    if 'view' in tape:
        w = V.WristWorld(view=tape['view'], physics=tape['physics'])
    else:
        w = W.BounceWorld(physics=tape['physics'])
    try:
        w.reset(tape['seed'])
        audit = Audit(w.arena, guard)
        audit.geometry()
        with patch.object(w.arena, '_contacts', audit.watch):
            for i, u in enumerate(tape['actions']):
                if rgb:
                    x, q, ref = w.observe()
                    assert z['history'][i] == [None if x is None else x.tolist(), q.tolist(), ref.tolist()]
                done = w.step(u)
                assert not done or i == tape['ticks'] - 1
        out = w.record()
        omissions = set() if rgb else {'observed', 'rgb_sha256'}
        assert all(tape[k] == out[k] for k in tape.keys() - omissions)
        assert bool(z['censored']) == (out['reason'] is None)
        result = audit.check(tape)
        return dict(file=str(path), digest=_hash(path), ticks=w.ticks, score=w.score,
                    terminal=w.reason, rgb=rgb, cpu=process_time()-start, **result)
    finally:
        w.close()


def run():
    ROOT.mkdir(exist_ok=True)
    files = [FIRST/f'{name}-carry-{i}.json.gz'
             for i in range(3) for name in ('native', 'loaded', 'light')]
    files += [WRIST/f'loaded-{view}-0.json.gz' for view in ('hybrid', 'wrist')]
    guard = audit_cad()
    w = W.BounceWorld()
    ready = shell_vertices(guard, w.arena)
    w.close()
    records = []
    for path in files:
        row = replay(path, guard)
        records.append(row)
        print(path, row['score'], row['nearest'], row['blade_gripper_m'], round(row['cpu'], 2), flush=True)
    evidence = ROOT/'flights.json.gz'
    _write(evidence, records)
    sources = [Path(__file__), Path(W.__file__), Path(V.__file__), FIRST/'protocol.json', WRIST/'protocol.json']
    _write(ROOT/'summary.json', dict(
        pins={str(p.resolve().relative_to(Path.cwd())): _hash(p) for p in sources},
        evidence=_hash(evidence), ready_shells=ready, trials=len(records), credited=sum(r['score'] for r in records),
        contacts=sum(len(r['impacts']) for r in records), samples=sum(r['samples'] for r in records),
        controls=sum(r['ticks'] for r in records), nearest_m=min(r['nearest'][2] for r in records),
        blade_gripper_m=min(r['blade_gripper_m'] for r in records)))


if __name__ == '__main__':
    run()
