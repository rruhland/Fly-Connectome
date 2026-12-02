"""Evaluation-only native stock-arm actuator sweeps and finite-patch atlas comparison."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.stats import qmc

from .tt4_transfer_trial import _hash, _read, _write
from .tt19_so101 import BLADE
from .tt29_arm_clearance import ArmClearance
from .tt29_rally_physics import BladeIK, NOMINAL_NO_LOAD
from .tt31_ready import centered
from .tt33_joint import FAR_COMMAND
from .tt37_opponent import arena
from .tt256_reachable_opponent import ATLAS, FLIGHT_TIME, INTERIOR, NORMAL_SPEED

ROOT = Path('artifacts/tt259_stock_sweep')
SEED = 259021226
CAD_MARGIN = .008
SAMPLES = 152
LEADS = (.45, .55, .65, .75, .85, .90)
N_FORWARD = .38  # common TT256 incoming-face minimum
GRID_M = .050
END_CORRIDOR = (-1.75, -1.34)
BROADER_CORRIDOR = (-1.88, -.91)
APPROACH_VECTORS = np.asarray(((-.45, -3.2, .35), (0., -3.2, 0.), (.45, -3.2, -.35)))


def pose_candidates(ik, ready, count):
    """A low-discrepancy joint exploration, stratified by geometric variation only."""
    lo, hi = ik.low, ik.high
    cloud = qmc.Sobol(5, scramble=True, seed=SEED).random_base2(13)
    full = qmc.scale(cloud[:4096], lo, hi)
    local = qmc.scale(cloud[4096:], np.maximum(lo, ready[:5]-[1.55,.65,.72,1.35,1.65]),
                                    np.minimum(hi, ready[:5]+[1.55,2.1,2.35,.35,1.65]))
    # Kinematics budgets endpoint diversity. None of these unexecuted endpoints
    # enters the measured support and no prior game event or score is queried.
    packets = []
    for qi, q in enumerate(np.vstack([local, full])):
        p, n = ik.pose(q)
        if (n[1] >= N_FORWARD and -.66 < p[0] < .66 and BROADER_CORRIDOR[0] <= p[1] <= BROADER_CORRIDOR[1]
                and .77 <= p[2] <= 1.43 and np.max(np.abs(q-ready[:5])) <= 3.25):
            packets.append((qi, q, p, n))
    # Prioritize at least one program per planar/depth cell, including edge and
    # alternate signed pan/wrist fold choices. Then fill holes in the command cloud.
    works = {}
    for tag, q, p, n in packets:
        k = tuple(np.floor(p / [.08,.11,.065]).astype(int))
        works.setdefault(k, []).append((tag, q, p, n))
    rng = np.random.default_rng(SEED+1)
    keys = list(works)
    rng.shuffle(keys)
    selected, layer = [], 0
    while len(selected) < count and any(len(works[k]) > layer for k in keys):
        for k in keys:
            if len(works[k]) > layer:
                selected.append(works[k][layer])
                if len(selected) == count:
                    break
        layer += 1
    program = [dict(id=-1, family='ready', goal=ready[:5].tolist())]
    for ordinal, (tag, q, p, n) in enumerate(selected):
        mode = ('direct', 'preshape', 'direct', 'late_pan')[ordinal % 4]
        program.append(dict(id=int(tag), family=mode, goal=q.tolist(),
                            proposal_center=p.tolist(), proposal_normal=n.tolist()))
    return program


class Rejected(Exception):
    pass


class StockSweep:
    def __init__(self, live, shadow, ready):
        self.live, self.cad = live, shadow
        self.ready = np.asarray(ready)
        self.model = shadow.model
        self.ball_id = self.model.geom('ball').id
        self.ballq = int(self.model.joint('ball_free').qposadr[0])
        self.blade_id = self.model.geom(BLADE).id
        self.clearance = ArmClearance(self.model, tolerance=0.)
        self.shadow = mujoco.MjData(self.model)
        self.ray_shadow = mujoco.MjData(self.model)
        m = live.model
        self.g = m.geom(BLADE).id
        self.axes = live._arm_ids[1][2]
        self.dt = float(live.control_dt)
        self.stride = live._joint_increments[self.axes] * self.dt / m.opt.timestep
        self.low, self.high = live._joint_low[self.axes],live._joint_high[self.axes]
        self.ray_geoms = np.asarray([i for i in range(self.model.ngeom) if i != self.blade_id and
            self.model.geom_group[i] != 3 and
            (self.model.body(self.model.geom_bodyid[i]).name.startswith(('learner_', 'tt20_table_end_clamp'))
             or (self.model.geom(i).name in ('table', 'table_right', 'net', 'tt19_pedestal')))], dtype=int)
        ball = live.model.geom('ball')
        # Isolate the tracer only. Actuators, loaded weld, inertias, court and all
        # arm contacts remain untouched. No stationary or controlled ball can help.
        ball.contype[0] = ball.conaffinity[0] = 0

    def check(self):
        a, d = self.live, self.shadow
        d.qpos[:] = a.data.qpos
        hit = min(self.clearance.distances(d, horizon=CAD_MARGIN+.001), key=lambda x:x[2], default=None)
        if not a.grasped:
            raise Rejected('grasp_released')
        if np.max(np.abs(a.data.qvel[a._near_dofs])) > NOMINAL_NO_LOAD+1e-8:
            raise Rejected('native_no_load_speed')
        if hit is not None and hit[2] < CAD_MARGIN:
            raise Rejected('CAD_support_margin')
        self.minimum = min(self.minimum, hit[2] if hit else CAD_MARGIN+.001)

    def can_enter(self, qpos, destination, normal):
        """At least one direct finite ball-center corridor clears shaft, links and table."""
        d = self.ray_shadow
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.model,d)
        centers = d.geom_xpos[self.ray_geoms].copy()
        radii = self.model.geom_rbound[self.ray_geoms]+.0215
        qualified = []
        step = np.linspace(0.,.044,23)
        for i, v in enumerate(APPROACH_VECTORS):
            if -v @ normal < NORMAL_SPEED:
                continue
            path = destination - step[:, None]*v
            clear = True
            for p in path:
                distance = np.linalg.norm(p-centers,axis=1)
                d.qpos[self.ballq:self.ballq+3] = p
                mujoco.mj_kinematics(self.model,d)
                for g in self.ray_geoms[distance<radii]:
                    if mujoco.mj_geomDistance(self.model,d,self.ball_id,int(g),.0015,None) < .0008:
                        clear = False
                        break
                if not clear:
                    break
            if clear:
                qualified.append(i)
        return qualified

    def measure(self, program, controls=None):
        a = self.live
        a.reset(seed=SEED,render=False)
        a.ball[:] = (0.,0.,-.43)
        a.velocity[:] = 0.
        a.data.qvel[a._ball_dof+3:a._ball_dof+6] = 0.
        mujoco.mj_forward(a.model,a.data)
        np.testing.assert_allclose(a.joints,self.ready,rtol=0.,atol=1e-8)
        self.minimum = 1.
        mark = {round(t/self.dt): t for t in LEADS}
        count = 0
        record, answers = [], []
        goal = np.r_[program['goal'],self.ready[5]]
        current = a._contacts
        start = a.data.qpos.copy()

        def track(incoming):
            nonlocal count
            current(incoming)
            count += 1
            self.check()

        def direct(k):
            g = goal.copy()
            if program['family'] == 'preshape' and k < 9:
                g[[0,4]] = self.ready[[0,4]]
                g[1] = max(g[1], self.ready[1]+.19)
            elif program['family'] == 'late_pan' and k < 12:
                g[0] = self.ready[0]
            return np.clip((np.clip(g,self.low,self.high)-a.data.ctrl[self.axes])/self.stride,-a.rate_scale,a.rate_scale)

        fault = None
        try:
            self.check()
            n = max(mark) if controls is None else len(controls)
            with patch.object(a,'_contacts',track):
                for k in range(n):
                    cmd = direct(k) if controls is None else np.asarray(controls[k])
                    assert np.max(np.abs(cmd)) <= a.rate_scale + 1.e-10
                    record.append(cmd.tolist())
                    _, _, done, cap, _ = a.exchange(cmd,FAR_COMMAND)
                    if done or cap or a.events:
                        raise ValueError('An isolated stock pose probe unexpectedly played a point')
                    if k+1 not in mark:
                        continue
                    # The CAD shadow was refreshed on the last actual physical step.
                    pos = self.shadow.geom_xpos[self.blade_id].copy()
                    nrm = self.shadow.geom_xmat[self.blade_id].reshape(3,3)[:,2].copy()
                    nrm *= 1. if nrm[1]>=0. else -1.
                    if nrm[1] < N_FORWARD or not BROADER_CORRIDOR[0] <= pos[1] <= BROADER_CORRIDOR[1]:
                        continue
                    facing = pos + (a.model.geom('ball').size[0]+a.model.geom(BLADE).size[1])*nrm
                    legs = self.can_enter(a.data.qpos,facing,nrm)
                    if not legs:
                        continue
                    answers.append(dict(lead_s=mark[k+1], blade=pos.tolist(), normal=nrm.tolist(),
                                        ball_center=facing.tolist(), clearance_lower_bound_m=self.minimum,
                                        ingress_vectors=legs, q=a.joints.tolist(), qrate_rad_s=a.data.qvel[a._near_dofs].tolist()))
        except Rejected as ex:
            fault = str(ex)
        # No aborted future path censors a verified earlier pose.
        np.testing.assert_allclose(a.data.qpos[a._arm_ids[1][0]][5],start[a._arm_ids[1][0]][5],atol=.012)
        return dict(program=program, fault=fault, checked_native_substeps=count, attained=answers, controls=record)


def corners(table, lead_lo, lead_hi, y0, y1):
    return [r for r in table if lead_lo <= r['lead_s'] <= lead_hi and y0 <= r['blade'][1] <= y1]


def occupied(rows, grid=GRID_M):
    xyz = np.asarray([r['ball_center'] for r in rows]).reshape(-1,3)
    return frozenset(tuple(z) for z in np.floor(xyz[:,[0,2]]/grid).astype(int).tolist())


def extent(rows):
    if not rows:
        return None
    xyz = np.asarray([r['ball_center'] for r in rows])
    return dict(min_m=xyz.min(axis=0).tolist(),max_m=xyz.max(axis=0).tolist(),xz_span_m=np.ptp(xyz[:,[0,2]],axis=0).tolist())


def coverage(prior, samples):
    cells, former = occupied(samples), occupied(prior)
    return dict(atlas_points=len(prior), native_points=len(samples), atlas_extent=extent(prior),
                native_extent=extent(samples), atlas_cells=len(former), native_cells=len(cells),
                common_cells=len(cells&former), only_native_cells=sorted(cells-former), only_atlas_cells=len(former-cells),
                fraction_independent_native_cells_has_atlas_center=(len(cells&former)/len(cells) if cells else None))


def build(output, count):
    atlas = _read(ATLAS)
    t = process_time()
    ready = np.asarray(atlas['ready'])
    rows, replays = [], []
    # The original stock fixture and full CAD geometry are used in both roles.
    with centered(ready), closing(arena(width=32,height=24)) as live, closing(arena(width=32,height=24,detail='cad')) as cad:
        stock = StockSweep(live,cad,ready)
        np.testing.assert_allclose(live.data.body('learner_shoulder').xpos, atlas['stock_pivot_xyz'], rtol=0.,atol=1.e-10)
        for i, prog in enumerate(pose_candidates(BladeIK(live),ready,count)):
            rows.append(stock.measure(prog))
            if i%25 == 0:
                print('stock sweep',i,'attained',sum(len(r['attained']) for r in rows),flush=True)

        old = [dict(r,ball_center=(np.asarray(r['blade'])+(atlas['ball_radius_m']+atlas['blade_half_thickness_m'])
                                   *np.asarray(r['normal'])).tolist()) for r in atlas['witnesses']]
        live_samples = [dict(x,program=r['program']['id'],family=r['program']['family'])
                        for r in rows for x in r['attained']]
        region = (*FLIGHT_TIME,*END_CORRIDOR)
        common = corners(live_samples,*region)
        alt = corners(live_samples,*FLIGHT_TIME,*BROADER_CORRIDOR)
        reference = corners(old,*region)
        report = dict(common_corridor=coverage(reference,common),
                      wider_corridor=coverage(corners(old,*FLIGHT_TIME,*BROADER_CORRIDOR),alt),
                      lead_bands={f'{lo:.2f}..{hi:.2f}':coverage(corners(old,lo,hi,*END_CORRIDOR),
                                      corners(live_samples,lo,hi,*END_CORRIDOR))
                                  for lo,hi in ((.42,.59),(.60,.74),(.75,.91))})
        witnesses = {}
        baseline = np.array([x['ball_center'] for x in reference])
        normals = np.array([x['normal'] for x in reference])
        radii = INTERIOR * np.sqrt(np.maximum(0., 1.-normals**2))
        for k, field, direction in (('left',0,-1),('right',0,1),('low',2,-1),('high',2,1)):
            if not common:
                continue
            best = max(common,key=lambda p:direction*p['ball_center'][field])
            beyond = direction*best['ball_center'][field] - max(direction*baseline[:,field])
            main = next(r for r in rows if r['program']['id'] == best['program'])
            # Repeat from a cold fixed body with the exact original issued controls.
            replay = stock.measure(main['program'],main['controls'])
            if replay != main:
                raise ValueError('Selected native geometry and command replay diverged')
            old_extreme = max(direction*baseline[:,field] + radii[:,field])
            extras = [r for r in common if direction*r['ball_center'][field] > old_extreme+.025]
            witnesses[k] = dict(excess_over_atlas_center_m=float(beyond),
                                excess_over_any_atlas_patch_m=float(direction*best['ball_center'][field]-old_extreme),
                                independent_programs_at_least_25mm_past_atlas_patch=len({r['program'] for r in extras}),
                                extents_past_atlas_patch=extent(extras), **best)
            replays.append(main['program']['id'])
    summary = dict(schema='tt259-evaluation-only-fixed-stock-positive-support', atlas_sha256=_hash(ATLAS),
                   count=len(rows), lead_s=LEADS, packet_seed=SEED,
                   eligibility=dict(stock_ready=ready.tolist(), minimum_CAD_clearance_m=CAD_MARGIN,
                                    minimum_signed_face_y=N_FORWARD, common_y_m=END_CORRIDOR, wider_y_m=BROADER_CORRIDOR,
                                    grid_m=GRID_M, ingress_velocities_mps=APPROACH_VECTORS.tolist(),
                                    note='Finite sampled positive pose support only. No proof of a moving intercept, legal attack, uniform coverage, unreachable unsampled location, or deployed actor access. Geometry samples are not outcomes.'),
                   stopped=dict(Counter(r['fault'] or 'completed' for r in rows)), stats=report,
                   witnesses=witnesses, replay_checked_programs=replays,
                   program_paths_sha256=None, audit_cpu_s=process_time()-t)
    output.mkdir(parents=True,exist_ok=True)
    _write(output/'native-routes.json.gz',dict(rows=rows))
    summary['program_paths_sha256']=_hash(output/'native-routes.json.gz')
    _write(output/'summary.json',summary)
    print(summary['count'],summary['stopped'],summary['stats']['common_corridor'],flush=True)


if __name__ == '__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT)
    p.add_argument('--count',type=int,default=SAMPLES)
    a=p.parse_args()
    build(a.output,a.count)
