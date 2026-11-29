"""Shrink a private virtual contact patch, then issue only regulation joint paths."""

import argparse
from collections import Counter
from copy import copy
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt118_issued_prefix as fork
from .tt4_transfer_trial import _hash, _read, _write
from .tt37_opponent import draw

mpc, school, course, season = fork.mpc, fork.school, fork.course, fork.season
opt, physics = fork.earlier.opt, fork.physics
ROOT = Path('artifacts/tt124_contact_curriculum')
PLAN, OUT, GAMES = (ROOT / n for n in ('protocol.json', 'forks.json.gz', 'games.json.gz'))
FRESH = Path('artifacts/tt111_fresh_continuation/live-84.json.gz')
FRESH_PLAN = FRESH.with_name('course.json')
CARRY = Path('artifacts/tt107_continued_interception/live.json.gz')
CARRY_FIELDS = CARRY.with_suffix('').with_suffix('.npz')
ROSTER = (8056, 8544, 6765, 9550, 8831)
RELEASES = (10085, 13250, 14347, 13718, 8557, 14546)
RADII = (0., .026, .013, .006, 0.)
WIDTHS = (28, 28, 28, 28, 28)
SALT = 124826
MODES = ('regulation', 'curriculum')


def bigger(model, blade, expansion):
    """Clone only collision dimensions and the conservative broad-phase bounds."""
    if not 0 < expansion <= RADII[1] or model.geom_type[blade] != mujoco.mjtGeom.mjGEOM_CYLINDER:
        raise ValueError('Expected a bounded expansion of the blade face')
    out = copy(model)
    size = out.geom_size[blade]
    size[0] += expansion
    out.geom_rbound[blade] = np.hypot(size[0], size[1])
    out.geom_aabb[blade, 3:5] += expansion
    body = model.geom_bodyid[blade]
    start, count = model.body_bvhadr[body], model.body_bvhnum[body]
    local = model.bvh_nodeid[start:start + count]
    if start < 0 or count < 1 or np.count_nonzero(local == blade) != 1:
        raise ValueError('Compiled blade collision has no unique body-tree leaf')
    # The dilated circular patch lies inside the old cylinder plus a ball of
    # the same radius regardless of the blade/inertial coordinate rotation.
    # Expand its leaf and every internal bound in this two-geom body tree.
    support = np.flatnonzero((local == blade) | (local < 0)) + start
    out.bvh_aabb[support, 3:] += expansion
    return out


class Practice:
    def __init__(self, nominal, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.nominal = nominal
        self.radius = float(nominal.model.geom_size[nominal.ids[1], 0])
        self.clones = {r: bigger(nominal.model, nominal.ids[1], r) for r in RADII if r} if mode == 'curriculum' else {}

    def describe(self, paths, ref, expansion):
        if not expansion:
            return opt.describe(self.nominal, paths, ref)
        # Only the independent native forward model sees this copy. The
        # nominal MjData, learned observations and arena are not edited.
        shadow = copy(self.nominal)
        shadow.model = self.clones[expansion]
        return opt.describe(shadow, paths, ref)


def inside(geometry, encounter, path, radius, gain):
    """A local tangent move preserving the blade plane and its normal."""
    time = encounter[0] / mpc.DT
    if not np.isfinite(encounter).all() or not 3 < time < opt.H - .5:
        return None
    gap = encounter[1:4] - encounter[4:7]
    normal = encounter[7:10]
    tangent = gap - normal * (gap @ normal)
    length = np.linalg.norm(tangent)
    # Do not translate an already central contact. Pull toward a 3.8cm
    # patch to allow for body tracking error and a second continuation step.
    if length <= .040 or length > .25:
        return None
    delta = tangent * min(.050, max(0., length - min(.038, .56 * radius))) / length
    _, _, linear, angular = geometry.pose(encounter[10:15], jacobian=True)
    jac = np.r_[linear, .12 * angular]
    direct = jac.T @ np.linalg.solve(jac @ jac.T + .024 ** 2 * np.eye(6), np.r_[delta, np.zeros(3)])
    eta = np.clip((1. + np.arange(opt.H)) / max(3., time * .77), 0., 1.)
    ramp = eta ** 2 * (3. - 2. * eta)
    return path + ramp[:, None] * np.r_[np.clip(direct, -.22, .22) * gain, 0.]


class Population(opt.Population):
    """Only the contact label source differs. Equal direct proposals and checks."""
    def search(self, engine, geometry, roots, ref, rng, mode):
        roots = np.asarray(roots)
        practice = Practice(engine.predict, mode)
        histories, levels = [], []
        for k, (n, radius) in enumerate(zip(WIDTHS, RADII, strict=True)):
            expanded = radius if mode == 'curriculum' else 0.
            z = rng.normal(size=(n, opt.RANK))  # common random numbers even when elites diverge
            s = np.linspace(.38, .16, len(WIDTHS))[k]
            z *= s * self.prior.spread
            z *= np.where(np.arange(n)[:, None] % 4 == 0, 1.55, .90)
            deviations = self.prior.decode(z)
            candidates = []
            tags = []
            if not histories:
                candidates.extend(roots)
                tags.extend([-1] * len(roots))
                centers = roots
                parent_ids = [-1] * len(centers)
            else:
                old, old_scores, old_feedback, encounters, _, parents, _ = histories[-1]
                favored = opt._elite(old, old_scores, old_feedback, n=6)
                # Exact carry first. Then test contact-plane-preserving inward
                # variants. Both schedules perform these same operations.
                centers = old[favored]
                parent_ids = list(favored)
                candidates.extend(centers)
                tags.extend(favored)
                for j in favored[:4]:
                    for gain in (.48, .94):
                        p = inside(geometry, encounters[j], old[j], practice.radius, gain)
                        if p is not None:
                            candidates.append(p)
                            tags.append(j)
            for i in range(len(candidates), n):
                if not k or i % 5:
                    j = i % len(centers)
                    p = centers[j] + deviations[i]
                    tags.append(parent_ids[j])
                else:
                    p = roots[(i // 5 + k) % len(roots)] + 1.22 * deviations[i]
                    tags.append(-1)
                candidates.append(p)
            proposals = np.asarray(candidates)
            j = np.argmin(np.mean((proposals[:, None] - roots[None]) ** 2, axis=(2, 3)), axis=1)
            offset = np.clip(proposals - roots[j], -.37, .37)
            norm = np.sqrt(np.mean(offset ** 2, axis=(1, 2)))
            paths = self.make(ref, roots[j] + offset * np.minimum(1., .165 / np.maximum(norm, 1e-9))[:, None, None])
            fees = np.full((n, school.T, 17), np.nan)
            # Record native frame work without a second rollout. Feedback and
            # approach have the same contact observations as TT83.
            tap = practice.nominal
            trial = tap.trial

            def traced(*args):
                trial(*args[:-2], fees.ctypes.data, args[-1])

            with patch.object(tap, 'trial', traced):
                u, y, f, at, loss, legal = practice.describe(paths, ref, expanded)
            if not np.isfinite(fees[:, 0, 0]).all():
                raise ValueError('Unexpected missing native first step')
            # Soft pressure toward a real interior contact, not just toward
            # a legal outgoing ball on an oversized rim.
            loss = loss + np.where(legal, 26. * np.maximum(y[:, 12] - .054, 0.), 0.)
            radii = y[legal, 12]
            expanded_only = (f[:, 8] > practice.radius + 1e-5) & (f[:, 1] > .5)
            signatures = [np.round(r, 6).tobytes() for r in u]
            meta = [dict(round=k, row=i, parent=int(j), ancestry=[]) for i, j in enumerate(tags)]
            if k:
                for i, j in enumerate(tags):
                    if j >= 0:
                        previous = parents[j]
                        meta[i]['ancestry'] = previous['ancestry'] + [dict(round=k-1, row=j,
                            legal=bool(histories[-1][-1][j]), expansion_m=levels[-1]['expansion_m'])]
            histories.append((paths, loss, f, at, signatures, meta, legal))
            levels.append(dict(expansion_m=expanded, candidates=n, native_frames=int(np.isfinite(fees[:, :, 0]).sum()),
                               legal=int(legal.sum()), separated=int((f[:, 1] > .5).sum()),
                               virtual_radius_contacts=int(expanded_only.sum()),
                               contact_radii_m=np.round(radii, 7).tolist(),
                               legal_tapes=len({signatures[j] for j in np.flatnonzero(legal)}),
                               goals_sha256=sha256(paths.tobytes()).hexdigest(),
                               nearest_m=float(f[:, 0].min())))
        # Never pool positive labels from a relaxed geometry into the scoring
        # stage. Give the direct control every regulation result it paid for.
        regulation = [h for h, stage in zip(histories, levels, strict=True) if not stage['expansion_m']]
        paths, loss, signature, meta = (np.concatenate([h[k] for h in regulation])
                                         for k in (0, 1, 4, 5))
        order = np.argsort(loss, kind='stable').tolist()
        shortlist, seen = [], set()
        for j in order:
            if signature[j] not in seen:
                shortlist.append(j)
                seen.add(signature[j])
            if len(shortlist) == 9:
                break
        shortlist.extend(j for j in order if j not in shortlist and len(shortlist) < 9)
        ranked, audit = opt.few.rank_paths(engine, paths[shortlist], ref, [meta[j] for j in shortlist])
        secure = [(u, d) for u, d in ranked if d['legal'] and d['robust']]
        result = dict(levels=levels, final=audit, issued=bool(secure), audit_candidates=len(ranked))
        warm = []  # no transfer of a hypothetical return between physical offers
        if secure:
            action, verdict = min(secure, key=lambda p: p[1]['score'])
            result['decision'] = verdict
            return action, warm, result
        return None, warm, result


def seal():
    archived = _read(fork.PLAN)['cases']
    cases = [r for r in archived if r['id'] in ROSTER]
    fresh = _read(FRESH)
    for target in RELEASES:
        i = next(j for j, c in enumerate(fresh['cards']) if c['id'] == target)
        row = fresh['rows'][i]
        offer = row['placements']['delivered'][-1]
        assert not offer['near_landed']
        end = (offer['near_contact'] or {}).get('step', offer['near_bounce']['step'] + 29)
        tick = next(n['tick'] for n in row['searches'] if n.get('p') and -1.08 < n['p'][1] < -.51
                    and offer['far_contact']['step'] + 3 < n['tick'] < end - 7 and not n['legal_trials'])
        cases.append(dict(source=str(FRESH), id=target, i=i, tick=tick, leg=offer['leg'], roster='later-archive',
                          was_legal=False, height=school.projected_height(offer['receive_line']), touched=bool(offer['near_contact'])))
    # New measured releases from the locked chronological stream. There were
    # no ordinary completed plays from this contiguous group when selected.
    games = _read(FRESH_PLAN)['practice'][96:102]
    assert not {c['id'] for c in games} & {c['id'] for c in cases}
    inputs = {Path(c['source']) for c in cases} | {fork.PLAN, fork.CPP, FRESH_PLAN, CARRY, CARRY_FIELDS,
        mpc.BANK, course.PRACTICE, course.OPTIC, season.CARRY, season.CARRY.with_suffix('').with_suffix('.npz'),
        season.fresh.RISK, opt.sensitivity.MODEL, opt.few.MODEL}
    data = dict(schema='tt124-native-contact-continuation-1', files={str(p.relative_to(Path.cwd()) if p.is_absolute() else p): _hash(p)
                for p in sorted(inputs)}, cases=cases, games=games, radii_m=RADII, candidates=WIDTHS,
                seed=SALT, precondition='No protected ordinary robust candidate at the archived fork. Both arms receive the same actual RGB/encoder history and same common first and second direct proposals. Each may issue at most one of its 9 nominal final candidates per fork, requiring a legal nominal result and at least one prescribed optical-error vote in the unmodified plant. No alternate candidate is tried if physical validation fails.',
                advancement='At least two new physically matched, CAD-clean curriculum returns with real TT37 replies, including at least one not rescued by the equal-budget control, and no loss of routine returns. The new full-point schedule is separate and uses one ordinary launch per point, both active carried actuators.',
                evidence='The physical source is only for restore and referee. No past action suffix, measured encounter, release identity or true arena state selects actor moves. The virtual geometry is a copy of the isolated camera-initialized plant and never enters regulation outcomes or motor-bank reward.')
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and _read(PLAN) != _read_roundtrip(data):
        raise ValueError('TT124 assignments changed')
    _write(PLAN, data)
    print([(c['id'], c['tick'], c['roster']) for c in cases], flush=True)


def _read_roundtrip(data):
    import json
    return json.loads(json.dumps(data))


def checked():
    doc = _read(PLAN)
    if any(_hash(Path(p)) != h for p, h in doc['files'].items()):
        raise ValueError('TT124 source receipts differ')
    if doc['radii_m'] != list(RADII) or doc['candidates'] != list(WIDTHS) or doc['seed'] != SALT:
        raise ValueError('TT124 trial schedule differs')
    return doc


def actor_factory(raw, limits, mode='stock', held=()):
    coverage = season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with patch.object(mpc, 'Fragments', lambda b, e: fork.Carried(b, e, practice=[course.PRACTICE], held=set(held))):
        return opt.Player(mpc.BANK, raw, population=Population(opt.MotorPrior(), limits[1], limits[2], limits[0]),
                          bank=None, mode=mode, coverage=coverage, variant='elastic', budget=28)


def resume(actor, path):
    model = path.with_suffix('').with_suffix('.npz')
    data = _read(path)
    with np.load(model) as weights:
        prefix = int(weights['serial']) - len(data['rows'])
    course.resume(actor, model, dict(data, rows=[None] * prefix + data['rows']))


def run_forks(n):
    protocol = checked()
    result = dict(protocol=_hash(PLAN), algorithm=_hash(Path(__file__)), rows=[])
    if OUT.exists():
        old = _read(OUT)
        if any(old[k] != result[k] for k in ('protocol', 'algorithm')):
            raise ValueError('Existing output reflects a different experiment')
        result = old
    sources = {}
    with np.load(mpc.BANK) as bank:
        raw = mpc.DeepField(bank, 'local')
    with school.enabled():
        cad = mpc.arena(width=64, height=48, detail='cad')
        guard = school.CourtClearance(cad.model, articulated=True)
        try:
            for s in protocol['cases'][len(result['rows']):n]:
                started = process_time()
                if s['source'] not in sources:
                    sources[s['source']] = fork.earlier.source(Path(s['source']))
                data = sources[s['source']]
                c, row, tick = data['cards'][s['i']], data['rows'][s['i']], s['tick']
                ready = np.asarray(data['ready'])
                with mpc.centered(ready):
                    a = mpc.arena()
                    cam, rig, *limits = mpc.resources(a)
                    actor = actor_factory(raw, limits)
                    try:
                        resume(actor, CARRY if s['source'] == str(FRESH) else season.CARRY)
                        actor.begin()
                        eye, x, q, ref, _, feature, hist = school.observed_prefix(a, cam, rig, c, row, tick, a._arm_ids[1][2])
                        state = school.State(a)
                        stock = school.physical(a, state, c, row, s, row['actions'][tick:])
                        if stock.get('unmatched') or stock['landed'] != s['was_legal']:
                            raise ValueError('Archived physical score did not reproduce')
                        arms, status, note = {}, 'no RGB estimate', None
                        if x is not None and feature is not None and x[4] < -.9:
                            fork.warm(actor, a, raw, ready, rig, hist, eye, tick, q, ref, row)
                            field, conf = raw.get(x, q)
                            base = ready if field is None else ready + conf * (field - ready)
                            actor._capture = {}
                            season.Player.search(actor, tick, x, q, ref, base)
                            captured = actor._capture
                            actor._capture = None
                            note = actor.notes[-1] if actor.notes and actor.notes[-1]['tick'] == tick else {}
                            status = 'protected' if note.get('robust') else 'no nominal synchronization'
                            if not note.get('robust') and actor.engine.sync():
                                status = 'attempted'
                                extra = [m[1] - ref for m in sorted(captured.values(), key=lambda m: m[0])[:5]]
                                anchors = opt.stock_anchors(raw, actor.engine, ready, x, q, ref, base, extra)
                                for mode in MODES:
                                    u, _, search = actor.population.search(actor.engine, actor.geometry, anchors, ref,
                                                                           np.random.default_rng([SALT, tick]), mode)
                                    physical = None
                                    if u is not None:
                                        tape = np.vstack((u, np.zeros((110-opt.H, 6))))
                                        physical = school.physical(a, state, c, row, s, tape, guard)
                                        if physical.get('landed') and physical['clearance']['penetration_samples']:
                                            raise ValueError('A candidate scored with original CAD penetration')
                                    arms[mode] = dict(search=search, physical=physical)
                                common = [[b['goals_sha256'] for b in p['search']['levels'][:2]] for p in arms.values()]
                                if common[0] != common[1]:
                                    raise ValueError('Matched arms did not share their first two candidate sets')
                        result['rows'].append(dict(case=s, stock=stock, status=status, public=note, arms=arms,
                                                   cpu_s=process_time()-started))
                        _write(OUT, result)
                        print(s['id'], status, [(k, [z['legal'] for z in p['search']['levels']],
                             p['search']['final'], (p['physical'] or {}).get('landed')) for k, p in arms.items()], flush=True)
                    finally:
                        actor.close()
                        cam.renderer._gl_context.make_current()
                        cam.close()
                        a.close()
        finally:
            cad.close()
    result['summary'] = summarize(result['rows'])
    result['complete'] = len(result['rows']) == len(protocol['cases'])
    _write(OUT, result)
    print(result['summary'], flush=True)


def summarize(rows):
    totals = {mode: Counter() for mode in MODES}
    exclusive = 0
    for row in rows:
        stock = row['stock']['landed']
        rescued = {}
        for mode, total in totals.items():
            a = row['arms'].get(mode, {})
            diag = a.get('search', {})
            physical = a.get('physical')
            fits = physical if physical is not None else row['stock']
            real = fits.get('landed') and fits.get('answered') and not fits.get('unmatched')
            attempted = diag.get('levels', [])
            rescued[mode] = not stock and real
            total.update(attempted=bool(attempted), issued=bool(physical), rescued=bool(rescued[mode]),
                         routine_retained=bool(stock and fits.get('landed')), routine_lost=bool(stock and not fits.get('landed')),
                         native_candidates=sum(x['candidates'] for x in attempted) + diag.get('final', {}).get('candidates', 0)
                             + diag.get('final', {}).get('refinement', 0),
                         virtual_radius_contacts=sum(x['virtual_radius_contacts'] for x in attempted))
        exclusive += bool(rescued['curriculum'] and not rescued['regulation'])
    return dict(rows=len(rows), statuses=dict(Counter(x['status'] for x in rows)), totals={k: dict(v) for k, v in totals.items()},
                curriculum_exclusive=exclusive, advances=totals['curriculum']['rescued'] >= 2 and exclusive >= 1
                and totals['curriculum']['routine_lost'] == 0)


def games(feeds):
    protocol = checked()
    result = _read(OUT)
    if not result['complete'] or not result['summary']['advances']:
        raise ValueError('Independent physical transfer gate did not advance')
    ready = np.asarray(_read(mpc.BANK.with_suffix('.json'))['ready'])
    with np.load(mpc.BANK) as bank:
        raw = mpc.DeepField(bank, 'local')
    shots = mpc.measured_launches(feeds)
    saved = dict(protocol=_hash(PLAN), fork=_hash(OUT), rows=[])
    with school.enabled(), mpc.centered(ready):
        a = mpc.arena()
        cam, rig, *limits = mpc.resources(a)
        actors = {}
        try:
            for mode in ('stock', *MODES):
                actor = actors[mode] = actor_factory(raw, limits, mode, held=[c['id'] for c in protocol['games']])
                resume(actor, CARRY)
            for c in protocol['games']:
                arms = {}
                for mode, actor in actors.items():
                    r = mpc.play(a, cam, rig, *limits, ready, c, shots[c['id']], raw, actor, course.OPTIC, 'live', 240)
                    for leg, item in enumerate(r['placements']['requested']):
                        if item['target'] != list(draw(c, leg, 'random', None)[0]):
                            raise ValueError('Standard continuously randomized opponent draw changed')
                    arms[mode] = dict(r, expanded=actor.expanded)
                    print(c['id'], mode, r['score']['learner'], flush=True)
                saved['rows'].append(dict(card=c, arms=arms))
                _write(GAMES, saved)
        finally:
            for actor in actors.values():
                actor.close()
            cam.renderer._gl_context.make_current()
            cam.close()
            a.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('seal', 'forks', 'games'))
    p.add_argument('--n', type=int, default=100)
    p.add_argument('--feeds', type=Path, default=Path('/tmp/tt25-rallies.json'))
    args = p.parse_args()
    if args.mode == 'seal':
        seal()
    elif args.mode == 'forks':
        run_forks(args.n)
    else:
        games(args.feeds)
