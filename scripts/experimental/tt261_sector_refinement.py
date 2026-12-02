"""A bounded same-target second far search after the first TT261 planner abstains."""

import argparse
from contextlib import closing
from itertools import product
from pathlib import Path

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_partner import _clears_table, _flight_approx, _short_trajectory, _trajectory
from .tt29_rally_physics import DRAG, TABLE_TOP, measured_launches
from .tt31_curriculum import card, opening_candidates
from .tt31_ready import centered
from . import tt261_sector_commission as commission
from . import tt261_sector_opponent as base

ROOT = base.ROOT
PROFILE, draw, sector_for, atlas = base.PROFILE, base.draw, base.sector_for, base.atlas
METHOD = 'bounded-same-goal-second-search-v1'
SEARCH = ('right', 'high', 'forward_low')
GEOMETRY = {
    'right': ((.42, .64, .85), (-.055, .045, .16, .26)),
    'high': ((.55, .77, .99), (-.020, .10, .22, .34)),
    'forward_low': ((.24, .42, .60), (-.105, -.035, .045, .135)),
}
LIMIT = 52
LIMIT_PER_WINDOW = 15
PAIR_SEED = 261123026
PROTOCOL = ROOT / 'refined-protocol.json'
EVIDENCE = ROOT / 'refined-stationary.json.gz'


class RefinedPartner(base.SectorPartner):
    """Find more far strokes aimed at the same gate. Never widen or change it."""

    def _plan(self, target, position, velocity, now, *, short_ball=False):
        stroke, note = super()._plan(target, position, velocity, now, short_ball=short_ball)
        sector = self.requests[-1]['sector']
        if stroke is not None or sector not in SEARCH:
            return stroke, note
        stroke, extra = self.second_search(target, position, velocity, now, sector, short_ball=short_ball)
        note['second_search'] = {k:v for k,v in extra.items() if k not in ('solution','certificate')}
        if stroke is not None:
            note.update(extra['solution'], reach_certificate=extra['certificate'])
        return stroke, note

    def second_search(self, target, position, velocity, now, sector, *, short_ball):
        a = self.arena
        path = self.flight.path(a.ball, a.velocity, a.spin, -1, bounced=a._received_bounce, horizon=.95)
        floor = .23 if short_ball else .47
        eligible = ((path[:, 0] >= .12) & (path[:, 2] >= floor) & (path[:, 2] <= a.table_half_length + .35)
                    & (abs(path[:, 1]) < .81) & (path[:, 3] >= .855) & (path[:, 3] < 1.58))
        options = path[eligible]
        trace = dict(method=METHOD, windows=len(options), exact_checks=0, qualified=0,
                     native_legal_bounces=0, same_sector_geometry=0)
        if not len(options):
            return None, trace
        take = np.unique(np.linspace(0, len(options)-1, min(7, len(options))).round().astype(int))
        landing, loft = GEOMETRY[sector]
        choices = np.array(list(product((-.70, -.12, .55), landing, loft,
                                        (-.095, 0., .095), (-.32, .15, .60), (.15, .95, 1.60))))
        reach = np.repeat(options[take], len(choices), axis=0)
        setting = np.tile(choices, (len(take), 1))
        pace_error, advance, angle, bearing, drive_error, brush = setting.T
        p, v = reach[:, 1:4], reach[:, 4:7]
        depth = p[:, 1] - target[1]
        pace = (target[3] + pace_error) * np.exp(DRAG * depth) / .94
        bounce_y = target[1] + advance
        flight_time = np.expm1(DRAG * (p[:, 1] - bounce_y)) / (DRAG * pace)
        decay = DRAG * pace
        launch_z = (TABLE_TOP - p[:, 2] + 9.81 * flight_time / decay) * decay / -np.expm1(-decay * flight_time) - 9.81/decay
        want = np.c_[(target[0] - p[:, 0])*pace/depth, -pace, launch_z]
        change = want-v
        direction = change/np.linalg.norm(change, axis=1, keepdims=True)
        yaw = np.arctan2(direction[:, 0], -direction[:, 1]) + bearing
        pitch = np.arcsin(direction[:, 2]) + angle
        n = np.c_[np.sin(yaw)*np.cos(pitch), -np.cos(yaw)*np.cos(pitch), np.sin(pitch)]
        t = np.c_[-np.sin(yaw)*np.sin(pitch), np.cos(yaw)*np.sin(pitch), np.cos(pitch)]
        speed = np.clip((v*n).sum(axis=1) + np.linalg.norm(change, axis=1)/1.82+drive_error, -1.85, 2.76)
        drive = speed[:,None]*n + brush[:,None]*t
        out_p, out_v, out_w, center, quat = self.impact.solve(reach, n, drive)
        scores = _flight_approx(out_p,out_v,out_w,target)
        scores[(bounce_y >= -.10) | ~np.isfinite(scores)] = np.inf
        ords = np.argsort(scores, kind='stable')
        # Keep a finite share of each depth recipe after the best candidates.
        # Native legal comparison still respects the original receiver gate.
        group = [ords[setting[ords,1] == d] for d in landing]
        fronts = [ords[:24], *[g[:50] for g in group], ords]
        considered = set()
        calls_by_window = np.zeros(len(take),dtype=int)
        best = None
        start_bounces, start_geometry = self.leg_native_bounces, self.leg_geometry
        trajectory = _short_trajectory if short_ball else _trajectory
        for front in fronts:
            for i in front:
                if not np.isfinite(scores[i]) or trace['exact_checks'] >= LIMIT:
                    break
                if i in considered or calls_by_window[i//len(choices)] >= LIMIT_PER_WINDOW:
                    continue
                considered.add(i)
                trial = trajectory(now,reach[i,0],position,velocity,center[i],drive[i],quat[i],target)
                if (trial is None or not _clears_table(trial,a.table_half_length,a.table_half_width)
                        or min(trial.center[1],trial.center[1]+.083*trial.velocity[1]) < .10):
                    continue
                calls_by_window[i//len(choices)] += 1
                trace['exact_checks'] += 1
                j = np.searchsorted(path[:,0], trial.eta-.035)
                departure = self.impact.verify_approach(path[j], trial)
                if departure is None:
                    continue
                old_size = len(self.qualified)
                solved = self._outgoing(*departure, -1.82)
                if len(self.qualified) <= old_size or not len(solved):
                    continue
                trace['qualified'] += 1
                _, _, patch = self.qualified[-1]
                state = np.asarray(patch['state'])
                error = np.linalg.norm((state[1:4]-target[:3])*[7.,9.,8.])
                cost = error + .32*abs(state[5]+target[3]) + .28*patch['radial_m']
                if best is None or cost < best[0]:
                    best = (cost, trial, patch, departure, reach[i,1:4].tolist())
                if trace['qualified'] >= 5 or cost < .125:
                    break
            if trace['qualified'] >= 5 or (best is not None and best[0] < .125):
                break
        trace['native_legal_bounces'] = self.leg_native_bounces-start_bounces
        trace['same_sector_geometry'] = self.leg_geometry-start_geometry
        if best is None:
            return None, trace
        _, shot, proof, leave, xyz = best
        trace['certificate']=proof
        trace['solution']=dict(eta_s=float(shot.eta), strike_xyz=xyz, blade_velocity=shot.velocity.tolist(),
                               expected_receive=proof['state'][1:7], predicted_departure=leave[1].tolist(),
                               predicted_departure_spin=leave[2].tolist())
        return shot, trace


def arena(cards=(), *, protocol='random', **settings):
    a = base.arena(cards,protocol=protocol,**settings)
    a.partner = RefinedPartner(a,support=base.atlas())
    return a


def seal(path):
    pool = measured_launches(path)
    baseline = _read(commission.PLAN)
    earlier = set(c['id'] for c in baseline['cards'])
    earlier |= set(_read(base.INNER)['source_releases'])
    for archive in (commission.PRE_TT256, commission.TT257_PLAN):
        d = _read(archive)
        earlier |= {c['id'] for k in ('cards','assessment','practice') for c in d.get(k,[])}
    eligible = [r['id'] for r in opening_candidates(pool) if r['id'] not in earlier][:256]
    rng = np.random.default_rng(PAIR_SEED)
    ids = rng.choice(eligible,3,replace=False)
    targets = {s:int(rng.integers(1,2**30)) for s in SEARCH}
    tests = []
    for sec in SEARCH:
        for i in ids:
            key = dict(card(int(i),'full',len(tests),targets[sec]), opening='random',
                       profile='reach', commission_sector=sec, reply_seed=int(rng.integers(1,2**30)))
            tests.append(key)
    old = [r for r in baseline['cards'] if r['commission_sector'] in SEARCH]
    d = dict(method=METHOD, implementation=_hash(Path(__file__)), base=_hash(Path(base.__file__)),
             atlas=_hash(base.INNER), sweep=_hash(base.ROUTES), baseline=_hash(commission.PLAN),
             old=old, fresh=tests, launches={i['id']:pool[i['id']] for i in [*old,*tests]},
             new_identical_target_seeds=targets, ready=baseline['ready'], bound=LIMIT,
             scope='Reissue all 12 prior sparse-sector points under the same request with a bounded extra '
                   'same-target search. Then three new measured releases each use the identical seeded '
                   'opening goal within each of the three sectors under both variants. No final '
                   'point contents, shots, gates, sectors, fallback, or learning controls changed.')
    if PROTOCOL.exists() and digest_json(_read(PROTOCOL))!=digest_json(d):
        raise ValueError('A different same-target engineering comparison was already assigned')
    _write(PROTOCOL,d)
    return d


def run(path):
    p = seal(path)
    rows = {}
    for split, build in (('old_refined',arena),('fresh_primary',base.arena),('fresh_refined',arena)):
        results = rows[split] = []
        with centered(p['ready']), closing(build()) as a:
            for c in p['old' if split=='old_refined' else 'fresh']:
                result = commission.point(a,c,p['launches'][c['id']]); results.append(result)
                print(split,c['id'],result['sector'],len(result['trace']),result['terminal'],flush=True)
    _write(EVIDENCE,dict(plan=_hash(PROTOCOL),sets=rows,summary={k:commission.summarize(v) for k,v in rows.items()}))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','run'))
    cli.add_argument('--feeds',type=Path,default=commission.FEEDS)
    args=cli.parse_args()
    (seal if args.stage=='seal' else run)(args.feeds)
