"""Audit alternative five-joint configurations for the same stock blade task pose."""

from contextlib import closing
from pathlib import Path

import numpy as np
from numpy.polynomial import polynomial as poly
from scipy.optimize import linprog, minimize
from scipy.spatial.transform import Rotation

from . import tt280_short_low_audit as survey
from .tt29_rally_physics import BladeIK
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt283_stock_pose_authority')
J_NAMES = ('pan', 'lift', 'elbow', 'wrist_flex', 'wrist_roll')
DT = 1 / 60
POSITION_TOL = .004
NORMAL_TOL = np.deg2rad(3.)


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def turn(axis, angle, xyz):
    return Rotation.from_rotvec(axis * angle).apply(xyz)


class StockInverse:
    """Enumerate rigid-grasp solutions, including both native blade faces.

    Three parallel pitch hinges preserve transverse x. After unpanning, the
    target's x and normal x give a 2x2 system for cos/sin roll. Their unit
    circle reduces pan to a quartic in tan(pan/2). Remaining orientation fixes
    aggregate pitch. Planar two-link closure gives the two elbow families.
    """

    def __init__(self, arena):
        self.ik = ik = BladeIK(arena)
        c, _ = ik.pose(np.zeros(5))
        aid = [ik.model.joint('learner_' + s).id for s in
               ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')]
        p, l, e, w, r = ik.data.xanchor[aid].copy()
        pan, pitch, el, wrist, roll = ik.data.xaxis[aid].copy()
        if not (np.allclose(pan, [0, 0, -1], atol=1e-10) and
                np.allclose([pitch, el, wrist], [[-1, 0, 0]] * 3, atol=1e-10)):
            raise ValueError('Compiled stock axes no longer have the expected parallel pitch geometry')
        self.pan, self.pitch, self.roll = -pan, pitch, roll
        self.p, self.lp, self.el, self.we, self.rw = p, l - p, e - l, w - e, r - w
        self.u = c - r
        self.n = ik.data.xmat[ik.gripper].reshape(3, 3) @ ik.normal
        self.ux = self.u - (self.u @ roll) * roll
        self.nx = self.n - (self.n @ roll) * roll
        self.offset = np.array([(r - p + self.u - self.ux)[0], (self.n - self.nx)[0]])
        self.matrix = np.array([[v[0], np.cross(roll, v)[0]] for v in (self.ux, self.nx)])
        if abs(np.linalg.det(self.matrix)) < 1e-9:
            raise ValueError('Transverse inversion is singular')
        e1 = np.array([0, 1., 0])
        e2 = np.cross(pitch, e1)
        self.planar = lambda v: v @ e1 + 1j * (v @ e2)
        self.A, self.B = self.planar(self.el), self.planar(self.we)
        limits = arena.motor_audit()
        self.rate = np.asarray(limits['target_rate_limit_rad_s'][:5])
        self.no_load_rate = limits['no_load_reference_rad_s']

    def branches(self, center, normal):
        cv = np.asarray(center) - self.p
        found, diagnostics = [], []
        for branch_sign in (1, -1):
            nv = branch_sign * np.asarray(normal)
            x = np.array([cv[0], nv[0]])
            numerator = np.array([x - self.offset, -2 * np.array([cv[1], nv[1]]), -x - self.offset]).T
            numer_cs = np.linalg.solve(self.matrix, numerator)
            equation = poly.polyadd(poly.polymul(numer_cs[0], numer_cs[0]), poly.polymul(numer_cs[1], numer_cs[1]))
            equation = poly.polysub(equation, [1, 0, 2, 0, 1])
            roots = [float(z.real) for z in poly.polyroots(equation) if abs(z.imag) < 1e-7]
            options = [(2 * np.arctan(t), np.arctan2(*((numer_cs @ [1, t, t*t])[::-1]))) for t in roots]
            # tan(pan/2) omits pi, outside the installed pan range. Retain
            # pi as a diagnostic if exactly a root of the leading term.
            if len(equation) < 5 or abs(equation[-1]) < 1e-10:
                options.append((np.pi, np.arctan2(*numer_cs[:, -1][::-1])))
            for pan, roll in options:
                cp, np_ = turn(self.pan, pan, cv), turn(self.pan, pan, nv)
                tip_n = turn(self.roll, roll, self.n)
                vn, nn = tip_n.copy(), np_.copy()
                vn[0] = nn[0] = 0
                if min(np.linalg.norm(vn), np.linalg.norm(nn)) < 1e-7:
                    raise ValueError('Target has singular pitch projection, so this finite-case audit cannot enumerate it')
                alpha = np.arctan2(self.pitch @ np.cross(vn, nn), vn @ nn)
                tip = self.rw + turn(self.roll, roll, self.u)
                target = self.planar(cp - self.lp - turn(self.pitch, alpha, tip))
                cosine = (abs(target)**2 - abs(self.A)**2 - abs(self.B)**2) / (2 * abs(self.A) * abs(self.B))
                if abs(cosine) > 1 + 1e-8:
                    diagnostics.append(dict(sign=branch_sign, pan_rad=pan, roll_rad=roll, impossible_planar_cosine=cosine))
                    continue
                ab = np.angle(self.B / self.A)
                for sign in (1, -1):
                    elbow = wrap(sign * np.arccos(np.clip(cosine, -1, 1)) - ab)
                    lift = wrap(np.angle(target / (self.A + np.exp(1j * elbow) * self.B)))
                    wrist = wrap(alpha - lift - elbow)
                    q = np.array([pan, lift, elbow, wrist, roll])
                    c, n = self.ik.pose(q)
                    accuracy = [np.linalg.norm(c - center), np.linalg.norm(np.cross(n, normal))]
                    if max(accuracy) > 2e-7:
                        raise ValueError(f'Closure disagrees with independent native FK: {accuracy}')
                    if any(np.linalg.norm(wrap(q - r['q_rad'])) < 1e-7 for r in found):
                        continue
                    lo, hi = self.ik.low, self.ik.high
                    excluded = {name: float(v - np.clip(v, a, b)) for name, v, a, b in
                                zip(J_NAMES, q, lo, hi) if v < a - 1e-7 or v > b + 1e-7}
                    found.append(dict(q_rad=q.tolist(), feasible=not excluded, hard_stop_excess_rad=excluded,
                                      closure_position_m=accuracy[0], closure_normal_sine=accuracy[1]))
        return found, diagnostics

    def equivalent_report(self, q, start_q, start_ref):
        c, n = self.ik.pose(q)
        found, impossible = self.branches(c, n)
        for row in found:
            branch = np.array(row['q_rad'])
            row.update(joint_travel_from_seed_rad=np.linalg.norm(branch - q),
                       optimistic_reference_travel_ms=1000 * max(abs(branch - start_ref) / self.rate),
                       nominal_no_load_from_body_ms=1000 * max(abs(branch - start_q) / self.no_load_rate))
        found.sort(key=lambda r: r['joint_travel_from_seed_rad'])
        _, _, j, k = self.ik.pose(q, jacobian=True)
        return dict(center=c.tolist(), normal=n.tolist(), weighted_task_jacobian_singular_values=np.linalg.svd(
            np.r_[j, .10 * k], compute_uv=False).tolist(), branches=found, rejected_planar=impossible)

    def authority(self, q, ref, direction):
        """Single-reference-tick geometric cone, not a driven motion result."""
        _, _, j, k = self.ik.pose(q, jacobian=True)
        lo = np.maximum(-self.rate, (self.ik.low - ref) / DT)
        hi = np.minimum(self.rate, (self.ik.high - ref) / DT)
        fixed = dict(down=(0, 1), forward=(0,), toward=(0,))
        vectors = dict(down=[0, 0, -1.], forward=[0, 1., 0], toward=direction)
        report = {}
        for key, dims in fixed.items():
            v = np.array(vectors[key]); v /= np.linalg.norm(v)
            # For pure forward, preserve height as well as lateral position.
            within = (0, 2) if key == 'forward' else dims
            sol = linprog(-(v @ j), A_eq=np.r_[k, j[list(within)]], b_eq=np.zeros(3 + len(within)),
                          bounds=list(zip(lo, hi)), method='highs')
            if not sol.success:
                raise ValueError(f'Linearized authority constraints are infeasible: {sol.message}')
            report[key] = dict(projected_mps=float(v @ j @ sol.x), qdot_rad_s=sol.x.tolist())
        return report

    def nearby(self, q, start_ref, window):
        """Local best lower-stop elbow/lift reserve with tolerant task lock.

        The optimizer only certifies attained feasible optima as candidates;
        it is not a universal certificate across the tolerance tube.
        """
        c, n = self.ik.pose(q)
        lo, hi = self.ik.low, self.ik.high
        lower = np.maximum(lo, start_ref - window * self.rate)
        upper = np.minimum(hi, start_ref + window * self.rate)
        if np.any(lower > upper):
            raise ValueError('Inconsistent reference limits')
        position_tol, face_tol = POSITION_TOL, NORMAL_TOL
        bounds = list(zip(lower, upper)) + [(0, np.pi)]

        def constr(arg):
            x = arg[:5]
            a, b = self.ik.pose(x)
            return np.r_[1 - np.sum((a-c)**2)/position_tol**2, (n @ b - np.cos(face_tol))/(1-np.cos(face_tol)),
                         x[1:3] - lo[1:3] - arg[5]]

        candidates = [q, start_ref]
        exact, _ = self.branches(c, n)
        candidates += [u['q_rad'] for u in exact]
        rng = np.random.default_rng(283)
        candidates += [lower + (upper - lower) * rng.random(5) for _ in range(12)]
        scans = []
        for start in candidates:
            near = np.clip(start, lower, upper)
            result = minimize(lambda arg: -arg[5], np.r_[near, min(near[1:3] - lo[1:3])],
                              constraints=[dict(type='ineq', fun=constr)], bounds=bounds, method='SLSQP',
                              options=dict(maxiter=180, ftol=1e-11))
            if min(constr(result.x)) >= -1e-6:
                scans.append(result)
        if not scans:
            return dict(solver='Bounded multistart local search; no feasible candidate found, not proof of absence',
                        starts=len(candidates), reference_box_rad=[lower.tolist(), upper.tolist()])
        best = max(scans, key=lambda x: x.x[5]); alt = best.x[:5]
        ac, an = self.ik.pose(alt)
        return dict(q_rad=alt.tolist(), attempts=len(candidates), feasible_starts=len(scans),
                    initial_min_lift_elbow_reserve_rad=float(min(q[1:3]-lo[1:3])),
                    candidate_min_lift_elbow_reserve_rad=float(best.x[5]),
                    shift_from_seed_rad=np.linalg.norm(alt-q), max_axis_shift_rad=max(abs(alt-q)),
                    tool_shift_xyz_m=(ac-c).tolist(), tool_shift_m=np.linalg.norm(ac-c),
                    face_shift_deg=np.rad2deg(np.arccos(np.clip(an @ n,-1,1))),
                    optimistic_ref_travel_ms=1000 * max(abs(alt - start_ref) / self.rate),
                    reference_box_rad=[lower.tolist(), upper.tolist()])

    def tolerant_unlocked_screen(self, q, start_ref=None, window=None, mesh=.015):
        """Conservative interval rejection for a TT191-like elbow >= -1.10.

        Cover every reference-reachable pan and roll, not just cell centers.
        Enlarge each cell by analytic norm bounds, then test for simultaneous
        planar link radius, elbow and lift. Surviving intervals are unknown,
        not joint pose solutions. No wrist bound is needed for a rejection.
        """
        center, face = self.ik.pose(q)
        cv = np.asarray(center) - self.p
        lo,hi = self.ik.low.copy(),self.ik.high.copy()
        if start_ref is not None:
            lo = np.maximum(lo, start_ref - window*self.rate)
            hi = np.minimum(hi, start_ref + window*self.rate)
        lo[2] = max(lo[2], -1.10)
        if lo[2] > hi[2]:
            return dict(ruled_out=True, reason='Elbow already excluded by allowed reference change')
        eps = 1e-10
        norm_tol = 2*np.sin(NORMAL_TOL/2)
        to_cells = lambda a,b: np.linspace(a, b, max(2, int(np.ceil((b-a)/mesh)) + 1))
        pan_edges, roll_edges = (to_cells(lo[j], hi[j]) for j in (0,4))
        phase = np.angle(self.B / self.A)
        rad_product = 2*abs(self.A)*abs(self.B)
        rad_sum = abs(self.A)**2 + abs(self.B)**2
        visible = planar = survives = 0

        def max_angle(uncertainty, magnitude):
            return np.arcsin(uncertainty / magnitude) if uncertainty < magnitude else np.pi

        for p0,p1 in zip(pan_edges, pan_edges[1:]):
            theta, dtheta = .5*(p0+p1), .5*(p1-p0)
            cp = turn(self.pan, theta, cv)
            nc = turn(self.pan, theta, face)
            c_uncertainty = POSITION_TOL + np.linalg.norm(cv[:2]) * dtheta + eps
            n_uncertainty = norm_tol + np.linalg.norm(face[:2]) * dtheta + eps
            for r0,r1 in zip(roll_edges, roll_edges[1:]):
                phi, dphi = .5*(r0+r1), .5*(r1-r0)
                rr = turn(self.roll, phi, self.u)
                c_error = c_uncertainty + np.linalg.norm(self.ux) * dphi
                if abs(cp[0] - (self.lp+self.el+self.we+self.rw+rr)[0]) > c_error:
                    continue
                rn = turn(self.roll, phi, self.n)
                n_rot = np.linalg.norm(self.nx) * dphi + eps
                tip = self.rw + rr
                for desired in (nc,-nc):
                    if abs(rn[0]-desired[0]) > n_uncertainty + n_rot:
                        continue
                    visible += 1
                    first, second = self.planar(rn), self.planar(desired)
                    alpha = np.angle(second*np.conj(first))
                    alpha_error = min(np.pi, max_angle(n_uncertainty, abs(second)) + max_angle(n_rot, abs(first)))
                    target = self.planar(cp - self.lp - turn(self.pitch, alpha, tip))
                    target_error = c_error + np.linalg.norm(tip) * 2*np.sin(alpha_error/2) + eps
                    lower_r2 = max(0., abs(target)-target_error)**2
                    upper_r2 = (abs(target)+target_error)**2
                    low_cos, high_cos = np.array([lower_r2-rad_sum, upper_r2-rad_sum])/rad_product
                    if low_cos > 1 or high_cos < -1:
                        continue
                    u,v = np.arccos(np.clip([high_cos,low_cos], -1, 1))
                    for q0,q1 in ((u,v),(-v,-u)):
                        for period in (-2*np.pi,0,2*np.pi):
                            left, right = max(lo[2], q0-phase+period), min(hi[2], q1-phase+period)
                            if left > right + eps:
                                continue
                            planar += 1
                            mid = .5*(left+right)
                            link = self.A + self.B*np.exp(1j*mid)
                            link_error = abs(self.B) * 2*np.sin(max(0.,right-left)/4) + eps
                            lift = np.angle(target*np.conj(link))
                            half = max_angle(target_error,abs(target)) + max_angle(link_error,abs(link)) + eps
                            if any(max(lo[1], lift + k - half) <= min(hi[1], lift + k + half)
                                   for k in (-2*np.pi,0,2*np.pi)):
                                survives += 1
        return dict(ruled_out=survives == 0, mesh_max_step_rad=mesh, position_tol_m=POSITION_TOL,
                    unsigned_face_tol_deg=float(np.rad2deg(NORMAL_TOL)), reference_box_rad=[lo.tolist(),hi.tolist()],
                    pan_roll_cells=(len(pan_edges)-1)*(len(roll_edges)-1), transverse_face_cells=visible,
                    intersecting_elbow_intervals=planar, unresolved_lift_intervals=survives)


def native_travel(arrival, start_t):
    """Read real loaded body motion, not a static FK prediction."""
    p = np.array(arrival['physical']); close = arrival['closest_actual_stock_disk']['time_s']
    roles = [('optical_clock', start_t), ('minus_50_ms', close-.050), ('minus_25_ms', close-.025), ('encounter', close)]
    out = {}
    for role, target in roles:
        row = p[np.argmin(np.abs(p[:,0]-target))]
        if abs(row[0] - target) > 1e-7:
            raise ValueError(f'Missing native contact-window sample {role}: {target}')
        out[role] = dict(t_s=row[0], ball_m=row[1:4].tolist(), blade_m=row[7:10].tolist(), face=row[10:13].tolist())
    start, before50, end = [np.array(out[k]['blade_m']) for k in ['optical_clock','minus_50_ms','encounter']]
    return dict(samples=out, signed_xyz_from_optical_clock_to_encounter_m=(end-start).tolist(),
                signed_xyz_in_last_50_ms_m=(end-before50).tolist())


def main():
    corpus = survey.ROOT/'before-low.json.gz'
    clock_path = survey.ROOT/'authority-clock.json'
    rows = {t['card']['id']: t['arrivals'] for t in _read(corpus)['rows']}
    clock = _read(clock_path)
    names = [(14411, 0, 82, 72), (9550, 2, 286, 278), (2721, 0, 70, 62)]
    earliest = next(t for t in clock['optical'] if t['tick'] == 72)
    reports = []
    with closing(survey.opponent.arena()) as a:
        chain = StockInverse(a)
        rng = np.random.default_rng(283)
        random_validation = []
        for q in rng.uniform(chain.ik.low, chain.ik.high, size=(300, 5)):
            branches, _ = chain.branches(*chain.ik.pose(q))
            err = min(np.linalg.norm(r['q_rad'] - q) for r in branches if r['feasible'])
            random_validation.append(err)
        for idx, leg, encounter_tick, start_tick in names:
            r = next(v for v in rows[idx] if v['leg'] == leg)
            ticks = {v['tick']: v for v in r['public']}
            s, at = ticks[start_tick], ticks[encounter_tick]
            start_ref, start_q = np.array(s['reference'][:5]), np.array(s['q'][:5])
            qt, actual_face = np.array(at['q'][:5]), at['face']
            qr = np.array(at['reference'][:5]); hard_q = np.clip(qt, chain.ik.low, chain.ik.high)
            near = r['closest_actual_stock_disk']; remaining = near['time_s'] - start_tick * DT
            direction = np.asarray(near['delta_xyz'], dtype=float); direction[0] = 0
            alternatives = {key: chain.equivalent_report(q, start_q, start_ref) for key,q in
                            [('actual_encoder_pose', qt), ('hard_clip_encoder_pose', hard_q), ('applied_reference_pose', qr)]}
            nearby = chain.nearby(hard_q, start_ref, remaining)
            if 'q_rad' in nearby:
                nearby['candidate_local_cone'] = chain.authority(nearby['q_rad'], np.array(nearby['q_rad']), direction)
            selected_ticks = (72, 78, 82) if idx == 14411 else (start_tick, encounter_tick)
            local = []
            for t in selected_ticks:
                q, ref = [np.array(ticks[t][k][:5]) for k in ('q', 'reference')]
                local.append(dict(tick=t, actual_q_rad=q.tolist(), actual_dq_rad_s=ticks[t]['dq'][:5],
                                  applied_ref_rad=ref.tolist(), cone=chain.authority(q, ref, direction)))
            reports.append(dict(release=idx, leg=leg, paid=r['paid'], touched=r['touched'],
                                selected_tick=encounter_tick, start_tick=start_tick, remaining_ms=1000*remaining,
                                native_disk_at_closest=near, same_pose=alternatives, relaxed_pose=nearby,
                                actual_face_at_selected_tick=actual_face, local_geometric_cones=local,
                                tolerant_unlocked_screen=chain.tolerant_unlocked_screen(hard_q,start_ref,remaining),
                                native_travel=native_travel(r,start_tick*DT)))
            if idx == 14411:
                reports[-1]['tolerant_unlocked_all_hard_ranges'] = chain.tolerant_unlocked_screen(hard_q,mesh=.025)
                branch_clock = []
                for tick in range(start_tick,encounter_tick+1):
                    q = np.clip(ticks[tick]['q'][:5],chain.ik.low,chain.ik.high)
                    alts = chain.equivalent_report(q, start_q, start_ref)['branches']
                    branch_clock.append(dict(tick=tick, n_hard_range=sum(x['feasible'] for x in alts),
                                             nearest_distinct=next(x for x in alts if x['joint_travel_from_seed_rad'] > 1e-5)))
                reports[-1]['public_clock_exact_branches'] = branch_clock
        signature = dict(joint_low_rad=chain.ik.low.tolist(), joint_high_rad=chain.ik.high.tolist(),
                         rate_rad_s=chain.rate.tolist(), inverse_transverse_determinant=np.linalg.det(chain.matrix),
                         random_fk_roundtrips=len(random_validation), worst_fk_roundtrip_error_rad=max(random_validation))
    ROOT.mkdir(parents=True, exist_ok=True)
    _write(ROOT/'summary.json', dict(experiment='Diagnostic only, no new points, commands or learner updates',
        compiled_stock=signature, audited_public_tick72=earliest,
        inputs={str(p):_hash(p) for p in [corpus, clock_path]}, episodes=reports))
    for group in reports:
        branches = group['same_pose']['hard_clip_encoder_pose']['branches']
        print(group['release'], len(branches), 'exact rigid branches;', sum(b['feasible'] for b in branches),
              'within hard ranges; tolerant unlocked ruled out', group['tolerant_unlocked_screen']['ruled_out'],
              flush=True)


if __name__ == '__main__':
    main()
