"""Audit playable flight, not bounce location, against the stock fixed SO-101 blade."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import process_time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .tt4_transfer_trial import _read, _write
from .tt19_so101 import AXES, BLADE, GRIP_BODY
from .tt19_view_full_game import digest_json
from .tt31_ready import centered
from .tt37_opponent import arena as ordinary_arena

ROOT = Path('artifacts/tt244_fixed_stock_reach')
BLADE_RIM_SAMPLES = 256
ROLL_SAMPLES = 96
WELD_ALLOWANCE = .005
ANGLE_ALLOWANCE = 1e-5
HEIGHT_STEP = .001


class StockReach:
    """Two nested outer bounds for a ball center touching a rigid stock blade.

    The first uses exact anchor-to-anchor lengths and unrestricted hinge angles.
    The tighter bound still throws away all pitch limits, pan limits, actuation,
    collisions and stroke orientation. Three parallel pitch joints sweep a disc
    for every gripper point and roll setting. We bound the union of their yaw
    revolutions at a queried z. Finite sampling of the blade disk and wrist roll
    is expanded by a rigorous nearest-sample error, not treated as an exclusion.
    """

    def __init__(self, model):
        d = mujoco.MjData(model)
        mujoco.mj_kinematics(model, d)
        joints = [model.joint('learner_' + k).id for k in AXES[:5]]
        pan, lift, elbow, wrist, roll = d.xanchor[joints].copy()
        axes = d.xaxis[joints].copy()
        np.testing.assert_allclose(axes[0], [0., 0., -1.], atol=1e-10, rtol=0.)
        np.testing.assert_allclose(axes[1:4], np.tile([-1., 0., 0.], (3, 1)), atol=1e-10, rtol=0.)
        np.testing.assert_allclose(d.xpos[model.body(GRIP_BODY).id], roll, atol=1e-10, rtol=0.)
        blade = model.geom(BLADE)
        self.pan, self.lift = pan, lift
        self.table_half_width = float(model.geom('table').size[0])
        self.table_half_length = float(model.geom('table').size[1])
        self.radius, self.thickness = blade.size[:2]
        ball = model.geom('ball')
        self.contact_radius = float(ball.size[0] + ball.margin[0] + blade.margin[0]) + WELD_ALLOWANCE
        weld = model.eq_data[model.equality('tt19_grasp').id, 3:10]
        grip_rot = d.xmat[model.body(GRIP_BODY).id].reshape(3, 3)
        grip_basis = grip_rot @ Rotation.from_quat(np.roll(weld[3:], -1)).as_matrix()
        blade_basis = grip_basis @ Rotation.from_quat(np.roll(blade.quat, -1)).as_matrix()
        blade_center = grip_rot @ weld[:3] + grip_basis @ blade.pos
        offsets = np.diff(d.xanchor[joints[1:]], axis=0)
        self.lengths = np.linalg.norm(offsets, axis=1)
        self.rigid_center = np.linalg.norm(blade_center)
        self.generous_radius = (self.lengths.sum() + self.rigid_center
                                + np.hypot(self.radius, self.thickness) + self.contact_radius
                                + ANGLE_ALLOWANCE)
        pitch_lengths = np.linalg.norm(offsets[:2, 1:], axis=1).sum()
        axis_sum = offsets[:, 0].sum()
        # Linear support after yaw is cos(phi)*rho + sin(phi)*abs(z).
        # For each pose and phi∈[0,pi/2] this is convex on the blade, so its
        # maximum over the cylinder is attained at one of its two rim circles.
        phase = np.linspace(0., 2. * np.pi, BLADE_RIM_SAMPLES, endpoint=False)
        rim = np.c_[self.radius * np.cos(phase), self.radius * np.sin(phase), np.full(len(phase), self.thickness)]
        cylinder = np.concatenate((rim, rim * [1., 1., -1.]))
        samples = blade_center + cylinder @ blade_basis.T
        angles = axes[-1] * np.linspace(0., 2. * np.pi, ROLL_SAMPLES, endpoint=False)[:, None]
        turns = Rotation.from_rotvec(angles).as_matrix()
        distal = (samples @ turns.transpose(0, 2, 1)).reshape(-1, 3)
        self.disc_r = pitch_lengths + np.linalg.norm(distal[:, 1:] + offsets[2, 1:], axis=1)
        self.disc_x = lift[0] - pan[0] + axis_sum + distal[:, 0]
        self.abs_disc_y = abs(lift[1] - pan[1])
        roll_r = np.linalg.norm(np.cross(axes[-1], blade_center)) + np.hypot(self.radius, self.thickness)
        self.mesh_pad = (2 * self.radius * np.sin(np.pi / (2 * BLADE_RIM_SAMPLES))
                         + 2 * roll_r * np.sin(np.pi / (2 * ROLL_SAMPLES)))
        self.swept_padding = self.contact_radius + self.mesh_pad + ANGLE_ALLOWANCE
        h0 = np.arange(0., self.disc_r.max() + HEIGHT_STEP, HEIGHT_STEP)
        rho = self._radial_at_height(h0)
        normals = np.linspace(0., np.pi / 2, 181)
        self.normals = np.stack((np.cos(normals), np.sin(normals)))
        # Monotone profile. For a whole 1 mm height cell use its lowest h
        # for the radial part and highest h for the height part. Both favor reach.
        keep = np.isfinite(rho)
        enclosing = np.c_[rho[keep], h0[keep] + HEIGHT_STEP]
        self.support = np.max(enclosing @ self.normals, axis=0) + self.swept_padding
        self.joints = joints
        self.joint_ranges = model.jnt_range[joints].tolist()

    def generous_gap(self, xyz, segment_pad=0.):
        rho = np.linalg.norm(xyz[:, :2] - self.pan[:2], axis=1)
        radial_lift = np.linalg.norm(self.lift[:2] - self.pan[:2])
        return np.hypot(rho - radial_lift, xyz[:, 2] - self.lift[2]) - self.generous_radius - segment_pad

    def _radial_at_height(self, height):
        result = np.empty(len(height))
        for n in range(0, len(height), 16):
            h = height[n:n + 16]
            # At allowable height, each pitch disc's horizontal interval is
            # bounded by +/- sqrt(r^2 - h^2). Full pan maps this to top-down rho.
            left = self.disc_r[None, :] ** 2 - h[:, None] ** 2
            result[n:n + len(h)] = np.max(np.where(left >= 0., np.hypot(self.disc_x,
                self.abs_disc_y + np.sqrt(np.maximum(left, 0.))), -np.inf), axis=1)
        return result

    def swept_gap(self, xyz, segment_pad=0.):
        """Conservative combined vertical or lateral exclusion, metres."""
        height = abs(xyz[:, 2] - self.lift[2])
        rho = np.linalg.norm(xyz[:, :2] - self.pan[:2], axis=1)
        return (np.c_[rho, height] @ self.normals - self.support).max(axis=1) - segment_pad

    def facts(self):
        levels = np.array([.78, .9, 1., 1.1, 1.2])
        cos, sin = self.normals[:, :-1]
        widths = np.min((self.support[:-1] - abs(levels[:, None] - self.lift[2]) * sin) / cos, axis=1)
        all_heights = self.support[0]
        floor = self.pan[1] + self.table_half_length
        resting_area = (0.5 * np.pi * all_heights ** 2 + floor * np.sqrt(all_heights ** 2 - floor ** 2)
                        + all_heights ** 2 * np.arcsin(floor / all_heights))
        return dict(pan_xyz=self.pan.tolist(), shoulder_pitch_xyz=self.lift.tolist(),
                    links_m=self.lengths.tolist(), grip_to_blade_center_m=self.rigid_center,
                    rigid_blade_radius_m=float(self.radius), blade_half_thickness_m=float(self.thickness),
                    model_contact_radius_with_weld_m=self.contact_radius,
                    welded_tool_allowance_m=WELD_ALLOWANCE, swept_sampling_error_m=float(self.mesh_pad),
                    swept_any_height_xy_radius_m=float(all_heights),
                    swept_max_inboard_y_m=float(self.pan[1] + all_heights),
                    swept_max_receiver_half_xy_fraction=float(resting_area / (2 * self.table_half_width * self.table_half_length)),
                    generous_pitch_ball_center_radius_m=float(self.generous_radius),
                    swept_height_radial_caps_m=np.c_[levels, widths].tolist(),
                    joint_ranges_rad=self.joint_ranges, half_table_m=[self.table_half_width, self.table_half_length])


def compress_path(path, reach):
    data = np.asarray(path)
    xyz = data[:, 1:4]
    endline = -reach.table_half_length
    # Every point on the piecewise-linear native position record lies within
    # half of its segment length of a reported knot. Deliberately favor reach.
    half_step = float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).max(initial=0.) / 2)
    generous = reach.generous_gap(xyz, half_step)
    sweep = reach.swept_gap(xyz, half_step)
    # Intersect both relaxations: either rigorous exclusion is sufficient.
    bounded = np.maximum(generous, sweep)
    ok = bounded <= 0.
    ids = np.flatnonzero(ok)
    return dict(n=len(path), start=path[0], end=path[-1], span_s=float(data[-1, 0] - data[0, 0]),
                min_y_m=float(xyz[:, 1].min()), lateral_minmax_m=[float(xyz[:, 0].min()), float(xyz[:, 0].max())],
                maximum_native_half_step_m=half_step,
                generous_min_gap_m=float(generous.min()), swept_min_gap_m=float(bounded.min()),
                closest=path[int(np.argmin(bounded))],
                first_possible=path[ids[0]] if len(ids) else None, last_possible=path[ids[-1]] if len(ids) else None,
                window_ms=float((data[ids[-1], 0] - data[ids[0], 0]) * 1e3) if len(ids) else 0.,
                possible_beyond_endline=bool(np.any(ok & (xyz[:, 1] < endline))),
                possible_over_table_depth=bool(np.any(ok & (xyz[:, 1] >= endline - half_step))))


def replay_row(a, reach, card, row):
    """Preserve and verify the original action/event tape; record native knots only."""
    a.launch(row['shot'], card=card)
    a.partner.reset(seed=card['seed'])
    contacts = a._contacts
    paths = {}
    nearest = {}
    blade = a.model.geom(BLADE).id
    ball_radius = float(a.model.geom('ball').size[0])

    def trace(incoming):
        before = a._last_hitter == -1 and a._received_bounce
        receptions = a.rival_returns
        contacts(incoming)
        after = a._last_hitter == -1 and a._received_bounce
        if before and paths.get(receptions):
            sample = paths[receptions][-1]
            center = a.data.geom_xpos[blade]
            delta = sample[1:4] - center
            axis = float(delta @ a.data.geom_xmat[blade].reshape(3, 3)[:, 2])
            radial = float(np.sqrt(max(0., delta @ delta - axis ** 2)))
            gap = float(np.hypot(max(0., radial - reach.radius), max(0., abs(axis) - reach.thickness))) - ball_radius
            if receptions not in nearest or gap < nearest[receptions]['ball_surface_gap_m']:
                nearest[receptions] = dict(ball_surface_gap_m=gap, ball=sample, blade=center.tolist(),
                                           axis_dist_m=axis, face_radial_m=radial)
        if before or after:
            n = receptions if before else a.rival_returns
            paths.setdefault(n, []).append([float(a.data.time), *a.ball.tolist()])

    a._contacts = trace
    try:
        for action in row['actions']:
            a.exchange(action, np.zeros(5))
    finally:
        a._contacts = contacts
    if digest_json(a.events) != digest_json(row['events']):
        raise ValueError(f'Referee event divergence on release {card["id"]}')
    received = row['placements']['delivered']
    if len(paths) != len(received):
        raise ValueError(f'Native flight count divergence on {card["id"]}, {len(paths)} != {len(received)}')
    result = []
    for delivery in received:
        leg = delivery['leg']
        touch = delivery['near_contact']
        path = paths[leg + 1]
        bounce = delivery['near_bounce']
        if not np.allclose(path[0], [bounce['time'], *bounce['ball']], atol=1e-8, rtol=0.):
            raise ValueError(f'Did not capture exact received bounce on {card["id"]} leg {leg}')
        if touch:
            if abs(path[-1][0] - touch['time']) > 1e-8:
                raise ValueError('Received path did not stop at native blade touch')
            # The last knot is following the collision impulse. The preceding
            # physical sample is the last untouched ball state.
            path = path[:-1] or path
        receipt = compress_path(path, reach)
        if touch and receipt['first_possible'] is None:
            raise ValueError(f'Real blade contact outside envelope on {card["id"]} leg {leg}')
        result.append(dict(leg=leg, target=delivery['target'], bounce_xyz=bounce['location'],
                           touch_xyz=touch['location'] if touch else None,
                           blade_xyz=touch['racket'] if touch else None, paid=delivery['near_landed'],
                           closest_to_attained_blade=nearest.get(leg + 1),
                           **receipt))
    terminal = next((e['reason'] for e in reversed(a.events) if e['kind'] == 'point'), a.reason)
    return dict(card=card, own=row['score']['learner'], other=row['score']['opponent'],
                terminal=terminal, events_sha256=digest_json(a.events), offers=result)


def stored_grid_row(reach, card, row):
    """Read the native TT243 stationary tracer without rerunning its far planner."""
    lines = np.asarray(row['attained_substeps']).reshape(-1, 10)
    results = []
    for delivery in row['placements']['delivered']:
        bounce, touch = delivery['near_bounce'], delivery['near_contact']
        use = lines[:, 0] >= bounce['time']
        if touch:
            use &= lines[:, 0] < touch['time']
        path = lines[use, :4].tolist()
        if not path or not np.allclose(path[0], [bounce['time'], *bounce['ball']], atol=1e-8, rtol=0.):
            raise ValueError(f"Missing observed bounce on probe {card['index']}")
        receipt = compress_path(path, reach)
        if touch and receipt['first_possible'] is None:
            raise ValueError(f"Actual touch lies outside envelope on probe {card['index']}")
        results.append(dict(leg=delivery['leg'], target=delivery['target'], bounce_xyz=bounce['location'],
                            touch_xyz=touch['location'] if touch else None, blade_xyz=touch['racket'] if touch else None,
                            paid=delivery['near_landed'], **receipt))
    terminal = next((e['reason'] for e in reversed(row['events']) if e['kind'] == 'point'), None)
    return dict(card=card, own=row['score']['learner'], other=row['score']['opponent'], terminal=terminal,
                events_sha256=digest_json(row['events']), offers=results)


def summarize(games, half_length):
    shots = [p for game in games for p in game['offers']]
    bounces = np.array([p['bounce_xyz'] for p in shots]).reshape(-1, 3)
    paid = np.array([p['touch_xyz'] for p in shots if p['paid']]).reshape(-1, 3)
    misses = [p for p in shots if p['touch_xyz'] is None]
    stats = Counter()
    for shot in shots:
        stats['offers'] += 1
        stats['touched'] += shot['touch_xyz'] is not None
        stats['paid'] += shot['paid']
        stats['generously_outside'] += shot['generous_min_gap_m'] > 0.
        stats['swept_outside'] += shot['swept_min_gap_m'] > 0.
        stats['potentially_only_after_endline'] += (shot['possible_beyond_endline']
                                                   and not shot['possible_over_table_depth'])
        stats['paid_after_endline'] += shot['paid'] and shot['touch_xyz'][1] < -half_length
        stats['short_bounces'] += shot['bounce_xyz'][1] > -.5
        stats['wing_bounces'] += abs(shot['bounce_xyz'][0]) > .50
    return dict(games=len(games), games_with_offer=sum(bool(g['offers']) for g in games),
                games_with_pay=sum(g['own'] > 0 for g in games),
                games_with_exclusion=sum(any(p['swept_min_gap_m'] > 0. for p in g['offers']) for g in games),
                opening=dict(Counter('none' if not g['offers'] else
                                     'paid' if g['offers'][0]['paid'] else
                                     'outside' if g['offers'][0]['swept_min_gap_m'] > 0. else
                                     'unconverted' for g in games)),
                stats=dict(stats), untouched_within_bound=sum(p['swept_min_gap_m'] <= 0. for p in misses),
                bounce_minmax=np.stack((bounces.min(axis=0), bounces.max(axis=0))).tolist() if len(bounces) else None,
                paid_contact_minmax=np.stack((paid.min(axis=0), paid.max(axis=0))).tolist() if len(paid) else None)


def run(args):
    source = _read(args.source)
    if 'pairs' in source:
        cards = [p['card'] for p in source['pairs']]
        rows = [p['arms'][args.arm] for p in source['pairs']]
    else:
        rows = source['rows']
        cards = source['cards'] if 'cards' in source else [r['placements']['card'] for r in rows]
    ready = source.get('ready')
    if args.ready:
        doc = _read(args.ready)
        ready = doc['ready']['center'] if isinstance(doc['ready'], dict) else doc['ready']
    if ready is None:
        raise ValueError('A source with no embedded ready vector requires --ready')
    if args.profile == 'wide':
        from .tt243_full_table_opponent import arena as wide_arena
        build = wide_arena
    else:
        build = ordinary_arena
    start = process_time()
    games = []
    with centered(ready):
        a = build()
        try:
            limits = StockReach(a.model)
            for card, row in zip(cards[:len(rows)], rows, strict=True):
                if args.attained:
                    games.append(stored_grid_row(limits, card, row))
                else:
                    games.append(replay_row(a, limits, card, row))
                if args.limit and len(games) >= args.limit:
                    break
        finally:
            a.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write(args.output, dict(source=str(args.source), source_sha256=sha256(args.source.read_bytes()).hexdigest(),
                             cases_official=len(rows), assignments=len(cards), audit_cpu_s=process_time() - start,
                             fixture=limits.facts(), summary=summarize(games, limits.table_half_length), games=games))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--ready', type=Path)
    p.add_argument('--profile', choices=('ordinary', 'wide'), default='ordinary')
    p.add_argument('--arm', default='ordinary')
    p.add_argument('--limit', type=int)
    p.add_argument('--attained', action='store_true', help='use stored native TT243 stationary tracer')
    run(p.parse_args())
