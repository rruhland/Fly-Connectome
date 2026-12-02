"""Commission CAD-clear positive stock blade patches from exact native action replays."""

import argparse
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import process_time

import mujoco
import numpy as np

from .tt4_transfer_trial import _hash, _read, _write
from .tt19_so101 import BLADE
from .tt19_view_full_game import digest_json
from .tt29_arm_clearance import ArmClearance
from .tt31_ready import centered
from .tt37_opponent import arena
from .tt256_reachable_opponent import ATLAS, PROFILE, ROOT, INTERIOR

SOURCE = Path('artifacts/tt235_public_early_rallies/full-games.json.gz')
READY = Path('artifacts/tt197_flat_six_learning/protocol.json')
PROBE_CLOCKS = np.arange(.48, .91, .049)
SHADE = .008


class Recorder:
    def __init__(self, live, cad):
        self.live = live
        self.model = live.model
        self.clearance = ArmClearance(cad.model)
        self.shadow = mujoco.MjData(cad.model)
        self.blade = cad.model.geom(BLADE).id
        self.evidence = []
        self.original_aero = live._aerodynamics
        self.original_contact = live._contacts

    def prepare(self, row, card):
        self.release = card['id']
        self.events_sha = digest_json(row['events'])
        self.paid = [d['near_contact']['time'] for d in row['placements']['delivered'] if d['near_landed']]
        self.paid_hits = 0
        self.departure = None
        self.clock = -np.inf
        self.next_probe = 0
        self.event_cursor = 0
        self.row_start = len(self.evidence)
        self.live._aerodynamics = self.before
        self.live._contacts = self.after

    def finish(self, row):
        self.live._aerodynamics = self.original_aero
        self.live._contacts = self.original_contact
        if digest_json(self.live.events) != self.events_sha or self.live.point_placements() != row['placements']:
            # JSON archived vector values are lists; actual native location is a tuple.
            if digest_json(self.live.events) != self.events_sha or digest_json(self.live.point_placements()) != digest_json(row['placements']):
                raise ValueError(f'Native replay or deliveries diverged on {self.release}')
        if self.paid_hits != len(self.paid):
            raise ValueError(f'Missed an actual paid contact on {self.release}: {self.paid_hits} != {len(self.paid)}')
        return dict(release=self.release, controls=len(row['actions']), events_sha256=self.events_sha,
                    earned=len(self.paid), candidates=len(self.evidence)-self.row_start)

    def before(self):
        a = self.live
        self.original_aero()
        if self.departure is not None:
            self.q = a.data.qpos.copy()
            self.p = a.ball.copy()
            self.v = a.velocity.copy()
            self.w = a.spin.copy()
            self.clock = float(a.data.time)
            self.qd = a.data.qvel[a._near_dofs].copy()
            self.ctrl = a.data.ctrl[a._arm_ids[1][2]].copy()

    def observe(self, kind, leg):
        a = self.live
        # Use the authoritative sampled qpos, not the mutable live collision
        # cache. The shadow has identical links and a separate full CAD model.
        self.shadow.qpos[:] = self.q
        nearest = min((v[2] for v in self.clearance.distances(self.shadow, horizon=.025)), default=.025)
        if nearest < SHADE:
            return
        n = self.shadow.geom_xmat[self.blade].reshape(3, 3)[:, 2].copy()
        c = self.shadow.geom_xpos[self.blade].copy()
        if kind == 'earned':
            n *= 1. if (self.p - c) @ n > 0. else -1.
        else:
            n *= 1. if n[1] > 0. else -1.
        # The patch itself remains valid even if a sampled recovery would not
        # have returned that archive ball. Keep both categories visible.
        if n[1] < .38 or abs(c[0]) > .40 or not (-1.75 < c[1] < -1.34 and .86 < c[2] < 1.24):
            return
        radial = float(np.linalg.norm((self.p - c) - ((self.p - c) @ n) * n))
        self.evidence.append(dict(kind=kind, release=self.release, leg=leg,
            time_s=self.clock, lead_s=self.clock-self.departure, blade=c.tolist(), normal=n.tolist(),
            cad_clearance_m=float(nearest), observed_ball=self.p.tolist(), incoming=self.v.tolist(),
            spin=self.w.tolist(), observed_radial_m=radial,
            joints_rad=self.q[a._arm_ids[1][0]].tolist(), joint_velocity_rad_s=self.qd.tolist(),
            initial_servo_reference_rad=self.ctrl.tolist(),
            paddle_native_qpos=self.q[self.model.joint('learner_paddle_free').qposadr[0]:][:7].tolist()))

    def after(self, incoming):
        a = self.live
        self.original_contact(incoming)
        for ev in a.events[self.event_cursor:]:
            if ev['kind'] == 'separation' and ev['collider'] == 'rival_racket' and a._last_hitter == -1:
                self.departure = ev['time']
                self.clock = -np.inf  # no pre-step snapshot belongs to the new leg yet
                self.next_probe = 0
                break
            if ev['kind'] == 'contact' and ev['side'] == 1 and self.departure is not None:
                if any(abs(t - ev['time']) < 1e-8 for t in self.paid):
                    self.paid_hits += 1
                    self.observe('earned', a.rival_returns - 1)
                self.departure = None
                break
        count = len(a.events)
        pending = self.departure is not None and self.next_probe < len(PROBE_CLOCKS)
        if pending and self.clock_available() and self.clock - self.departure >= PROBE_CLOCKS[self.next_probe] - 1e-9:
            self.observe('clock_pose', a.rival_contacts - 1)
            self.next_probe += 1
        self.event_cursor = count

    def clock_available(self):
        return self.clock >= self.departure and abs(self.live.data.time - self.clock - self.live.model.opt.timestep) < 1e-8


def dedup(evidence):
    # Choose one geometric probe in each fixed coarse spatial/orientation/time
    # tile by chronology, not payoff, to keep shot planning bounded.
    visited, witnesses = set(), []
    for e in evidence:
        if e['kind'] == 'clock_pose':
            code = tuple(np.floor(np.r_[np.asarray(e['blade']) / .022, np.asarray(e['normal']) / .20,
                                        e['lead_s'] / .065]).astype(int))
            if code in visited:
                continue
            visited.add(code)
        witnesses.append(e)
    return witnesses


def build(output):
    pairs = _read(SOURCE)['pairs']
    ready = _read(READY)['ready']['center']
    rows = []
    t = process_time()
    with centered(ready), closing(arena()) as a, closing(arena(detail='cad')) as cad:
        recorder = Recorder(a, cad)
        for p in pairs:
            c, r = p['card'], p['arms']['ordinary']
            a.launch(r['shot'], card=c)
            a.partner.reset(seed=c['seed'])
            recorder.prepare(r, c)
            for action in r['actions']:
                a.exchange(action, np.zeros(5))
            rows.append(recorder.finish(r))
            print(c['id'], rows[-1]['earned'], rows[-1]['candidates'], flush=True)
        blade = a.model.geom(BLADE)
        w = dedup(recorder.evidence)
        doc = dict(schema=PROFILE, witnesses=w, sources={str(SOURCE):_hash(SOURCE),str(READY):_hash(READY)},
                   source_releases=[r['release'] for r in rows], replay=rows,
                   counts=dict(Counter(r['kind'] for r in w)),
                   raw_counts=dict(Counter(r['kind'] for r in recorder.evidence)),
                   stock_pivot_xyz=a.data.body('learner_shoulder').xpos.tolist(),
                   ready=ready, blade_radius_m=float(blade.size[0]), blade_half_thickness_m=float(blade.size[1]),
                   ball_radius_m=float(a.model.geom('ball').size[0]), interior_radial_m=INTERIOR,
                   clocks_s=PROBE_CLOCKS.tolist())
    output.parent.mkdir(exist_ok=True, parents=True)
    _write(output, doc)
    print(doc['counts'], process_time() - t, 'cpu s', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ATLAS)
    build(p.parse_args().output)
