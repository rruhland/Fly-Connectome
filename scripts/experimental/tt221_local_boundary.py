"""A chronological two-direction motor experiment on weak ordinary live offers."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt199_joint_feedback as fb
from . import tt199_native_search as base
from . import tt203_full_courses as old_course
from . import tt203_public_effect as echo
from . import tt208_single_stream as old
from . import tt215_local_effect_support as obs
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt37_opponent import draw
from .tt37_opponent_audit import CourtClearance, contact_observer, guarded, verify_clearance
from .tt54_training_speedups import enabled
from .tt84_installation_system import dataset

ROOT = Path('artifacts/tt221_local_boundary')
PLAN, DATA, FROZEN, HELD = [ROOT / n for n in
                          ('protocol.json', 'practice.json.gz', 'frozen.json', 'held.json.gz')]
CAD = ROOT / 'native-proof.json'
TT75 = obs.TT75 / 'fresh-stock.json.gz'
MP = fb.MP
CAP = 240
SEED = 221736092
AMPLITUDE = .19
CONTROLS = 23
DENSE = .67
PRACTICE_N = 44
STAGE = 18
HELD_N = 8
MODES = ('yaw+', 'yaw-', 'lift+', 'lift-')
SOURCE = fb.HELD


def region(p):
    if p is None or not np.isfinite(p).all():
        return None
    x, y, z, vx, vy, vz = p
    if not (-1.10 < y < -.47 and .78 < z < 1.14 and vy < -1.15):
        return None
    v = x + .13 * vx
    return (0 if v < 0 else 1) if .055 < abs(v) < .43 else None


def axes(ik, q, stride):
    """Encoder-local angular signatures, with some supporting grip movement."""
    _, _, J, N = ik.pose(np.asarray(q)[:5], jacobian=True)
    # Relative units before ridge. Vertical cannot ignore the forward swing.
    D = (np.r_[J / .21, N[[0, 2]]]) * (np.asarray(stride)[:5] / .025)
    targets = np.array([[.12, 0., 0., 1., 0.], [0., .24, .18, 0., 1.]])
    directions = np.linalg.solve(D.T @ D + .23 * np.eye(5), D.T @ targets.T).T
    norm = np.max(np.abs(directions), axis=1)
    return directions / np.maximum(norm[:, None], .30), D


def read_roster():
    p = _read(SOURCE)
    rng = np.random.default_rng(SEED)
    older = _read(fb.PLAN)
    used = {r['id'] for r in (*older['practice'], *older['local_check'])}
    used.update(r['card']['id'] for r in older['held_full'])
    for f in (old.PLAN, old_course.PLAN):
        if f.exists():
            prev = _read(f)
            for k in ('practice', 'held', 'cards', 'rows', 'cases'):
                for r in prev.get(k, []):
                    c = r.get('card', r)
                    if 'id' in c:
                        used.add(c['id'])
    groups = defaultdict(list)
    for r in dataset(p, first=True):
        if r['id'] in used:
            continue
        side = 0 if r['x'] < 0 else 1
        kind = ('weak' if not r['stock_landed'] else
                'paid-low' if .055 < abs(r['x']) < .43 and r['height'] <= 1.075 else 'routine')
        groups[kind, side].append(r['i'])
    picked = []
    for kind, counts in (('weak', (12, 14)), ('paid-low', (6, 6)), ('routine', (3, 3))):
        for side, n in enumerate(counts):
            for i in rng.choice(groups[kind, side], size=n, replace=False):
                picked.append((int(i), kind))
    assert len(picked) == PRACTICE_N
    # The ordered pilot is an ordinary subset of the sealed full practice set.
    picked = [picked[i] for i in rng.permutation(len(picked))]
    calibration_ids = {c['id'] for c in _read(TT75)['cards']}
    calibration_ids.update(r['card']['id'] for r in _read(echo.DONORS)['rows'])
    unused = [i for i, c in enumerate(p['cards'])
              if c['id'] not in used | calibration_ids and all(ix != i for ix, role in picked)]
    def row(i, role):
        c = dict(p['cards'][i], seed=int(rng.integers(1, 2**30)),
                 reply_seed=int(rng.integers(1, 2**30)))
        return dict(card=c, shot=p['rows'][i]['shot'], role=role, index=i)
    return ([row(i, role) for i, role in picked],
            [row(int(i), 'unfiltered') for i in rng.choice(unused, HELD_N, replace=False)])


def seal():
    if PLAN.exists():
        raise FileExistsError(PLAN)
    practice, held = read_roster()
    sources = [SOURCE, Path(__file__), Path(obs.__file__), Path(fb.__file__), Path(base.__file__),
               TT75, obs.OUT, obs.TT199, fb.SOURCE, fb.SEASON.CARRY, fb.COURSE.OPTIC, echo.DONORS,
               ROOT / 'inventory.json']
    _write(PLAN, dict(schema='tt221-signed-boundary-1', seed=SEED, cap=CAP,
        sources={str(p): _hash(p) for p in sources}, practice=practice, held=held,
        motors='Two encoder-aligned rates through the full 5-joint stock geometry. Pan/face steering or flexion/face lift with a little forward support. Compare both signs of each. 23 normal-control envelope, limited direct residual .19 against signed .8 physical controls, unchanged gripper. Stop at a robust stock plan. Only the first admitted weak approach is perturbed per point.',
        training='Two independent chronological complete-point stock arenas, frozen base and only their prior rewards. Equal sealed fresh release, seed and eligible opportunity budgets. Two public lateral-motion contexts. Balanced randomized signed interventions per cell; after each four explore draws, the next admitted episode uses the currently learned preference. Only randomized exploration estimates means, and an actual ended episode is required before any update. Neither intervention timing nor class may read launch properties, referee events or future images.',
        credit='Both arms observe real score and a real next reply after the point. Signed arm additionally reads a signed optical motion echo once its post-contact RGB is available. A multi-arc robust-gap observer recovers obscured contacts. Unobservable is unknown, not scored as a bad contact. Both use the same causal sensor schedule and have no fake payoffs. Policy fit uses only finished receipts, never matched outcomes from the other arm. A fitted experimental action needs at least one actual paid and answered prior acquisition to be deployed.',
        early_stop='At 18 complete points per arm require at least 5 distinct physically elicited precontact changes in each and at least 3 observed signed echoes in randomized signed attempts. No point can restart. Stop if authoritative branches cause >=3 exact matched uncompensated losses in routine relative to reward arm in pilot.',
        hold_gate='All 44 practice points each. Require each of 8 region/intervention cells in signed practice at least 2 physically issued exploratory episodes and at least 1 observed public response. Require >=3 for both signs of at least one direction per side, >=4 total actually paid-and-answered eligible signed actions, and >=2 visible missed attempts. Optical added credit must choose a different supported action in at least one region. Require signed routine not worse than reward arm by >1 first-offer actual pay. No gate by fitted proximity.',
        evaluation='Compare signed, reward-only and unaltered stock side by side on all 8 sealed unseen ordinary points, frozen and no exploration, including no-delivery and routine. Require total signed higher than both by >=3, signed wins on >=2 actual points against stock, and an actual common incoming stock miss converted into legal+answered by signed. A CAD replay of every reported rescued tape is required for promotion.'))


def checked():
    p = _read(PLAN)
    if any(_hash(Path(k)) != h for k, h in p['sources'].items()):
        raise ValueError('Sealed inputs changed')
    return p


class Bandit:
    """Two local buckets. Estimate controlled signs without admitting own exploits as data."""
    def __init__(self, signed):
        self.signed = signed
        self.count = [0, 0]
        self.data = [[[] for _ in MODES] for _ in range(2)]

    def current(self, region):
        scores = []
        for events in self.data[region]:
            r = [p[0] for p in events]
            e = [p[1] for p in events if p[1] is not None]
            # Shrunken, separate outcome and echo estimates. Missing observations
            # neither inject an echo reward nor penalize physical payment.
            score = (sum(r) + 2 * .42) / (len(r) + 2)
            signal = (sum(e) + 2 * .28) / (len(e) + 2)
            scores.append(score + (DENSE * (signal - .28) if self.signed else 0.))
        return scores

    def best(self, i):
        values = self.current(i)
        credible = [k for k, v in enumerate(self.data[i])
                    if len(v) >= 2 and any(r >= 1.4 and n >= 4 for r, e, n in v) and values[k] > .48]
        return max(credible, key=lambda k: values[k]) if credible else None

    def assign(self, cell, mode):
        if mode == 'stock':
            return None, False
        if mode == 'held':
            return self.best(cell), False
        n = self.count[cell]
        self.count[cell] += 1
        if n % 5 == 4:
            return self.best(cell), False
        schedule = np.random.default_rng(np.random.SeedSequence([SEED, cell, n // 5])).permutation(4)
        return int(schedule[n % 5]), True

    def update(self, a, reward, observation, issued):
        if a is None:
            return None
        i, k, collect = a['cell'], a['option'], a['explore']
        before = self.current(i)
        if collect and k is not None:
            # Intention-to-treat: an assigned option remains an actual
            # completed outcome even when the late reliable gate kept it out.
            self.data[i][k].append((reward, observation if issued >= 4 else None, issued))
        return dict(before=before, after=self.current(i), chosen=self.best(i), issued=issued,
                    true_paid_answer_reward=reward, camera_echo=observation)

    def state(self):
        return dict(signed=self.signed, counts=self.count, data=self.data,
                    best=[self.best(i) for i in range(2)])


class Actor(fb.Feedback):
    def begin(self):
        super().begin()
        self.admitted = None
        self.q = None
        self.x = None
        self.phase_protected = False
        self.authority = []
        self.hist.choose = self.choose

    def step(self, tick, eye, x, q, ref, goal):
        self.current, self.x, self.q = tick, x, q
        if x is not None and x[4] > .9:
            self.phase_protected = False
        return super().step(tick, eye, x, q, ref, goal)

    def choose(self, theta, feat, g, cmd, protected):
        c = region(self.x)
        if protected:
            self.phase_protected = True
        if (self.admitted is None and c is not None and feat is not None and self.notes
                and self.notes[-1]['tick'] == self.current and not self.phase_protected
                and old.opportunity(self.notes[-1])):
            decision, explore = self.agent.assign(c, self.mode)
            self.admitted = dict(cell=c, option=decision, explore=explore, tick=self.current,
                                 public_ball=self.x.tolist(), encoders=self.q.tolist())
        a = self.admitted
        if a is None or a['option'] is None:
            return cmd.copy()
        dt = self.current - a['tick']
        if dt < 0 or dt >= CONTROLS or g <= 0. or feat is None or protected:
            if protected:
                a['stopped'] = True
            return cmd.copy()
        if a.get('stopped'):
            return cmd.copy()
        k = a['option']
        z, _ = axes(self.ik, self.q, self.limits[0])
        envelope = g * min(1., (dt + 1) / 4, (CONTROLS - dt) / 4)
        change = AMPLITUDE * envelope * (1 if k % 2 == 0 else -1) * z[k // 2]
        got = np.clip(cmd + change, -.8, .8)
        self.authority.append(dict(tick=self.current, delta=(got - cmd).tolist()))
        return got


class Tap:
    """Extra frames are write-only outcome observations, not fed back to optics."""
    def __init__(self, actor, camera, rig, observed):
        self.actor, self.camera, self.rig, self.ordinary = actor, camera, rig, observed
        self.pts = deque(maxlen=96)
        self.encoders = deque(maxlen=96)
        self.pinned = []
        self.poses = []
        self.photos = 0

    def __call__(self, eye, tick, frames, q):
        x = self.ordinary(eye, tick, frames, q)
        t = tick * MP.DT
        admission = self.actor.admitted
        burst = admission is not None and tick - admission['tick'] <= 35
        if admission is None or burst:
            pictures = frames if frames is not None else (self.camera.capture() if burst else None)
            self.photos += pictures is not None
            p = echo.detect(pictures, self.rig) if pictures is not None else None
            if p is not None:
                self.pts.append((t, p))
            self.encoders.append((t, np.asarray(q).copy()))
        if admission is not None and tick - admission['tick'] <= 35:
            self.pinned = list(self.pts)
            self.poses = list(self.encoders)
        return x

    def label(self):
        if not self.pinned or self.actor.admitted is None:
            return None, None
        root = self.actor.admitted['tick'] * MP.DT
        selected = [(t, p) for t, p in self.pinned if root - .17 <= t <= root + .58]
        onset = None
        for j in range(3, len(selected)):
            t, p = selected[j]
            ta, pa = selected[j - 3]
            if not (.036 <= t - ta <= .11 and -.99 < p[1] < -.73 and p[2] > .81):
                continue
            if (p[1] - pa[1]) / (t - ta) < -1.1:
                onset = t
                break
        if onset is None:
            return None, None
        poses = [(t, self.actor.ik.pose(q[:5])[0]) for t, q in self.poses
                 if onset - .07 <= t <= onset + .51]
        win = [(t, p) for t, p in selected if onset - .07 <= t <= onset + .51]
        got = obs.censored_impulse(win, poses, onset, segment=.126)
        if got is None:
            got = echo.public_impulse(win, poses, onset)
        if got is not None:
            return got, 'observed deflection'
        # Match TT208's definition of a visibly unbroken through-flight.
        watcher = echo.Burst(self.rig, self.actor.ik)
        watcher.start, watcher.path, watcher.poses = onset, win, poses
        return watcher.report()


def trial(a, actor, raw, cam, rig, row, agent, mode, donors=None):
    c = row['card']
    actor.agent, actor.mode, actor.theta = agent, mode, np.zeros(fb.SHAPE)
    if cam.renderer._gl_context:
        cam.renderer._gl_context.make_current()
    tap = Tap(actor, cam, rig, MP.observed)
    with patch.object(MP, 'observed', tap) if mode == 'practice' else patch.object(MP, 'observed', MP.observed):
        play = MP.play(a, cam, rig, *actor.limits, actor.ready, c, row['shot'],
                       raw, actor, fb.COURSE.OPTIC, 'frozen', CAP)
    if play['memory']['before'] != play['memory']['after']:
        raise ValueError('Changed frozen ordinary motor would confound interventions')
    for j, z in enumerate(play['placements']['requested']):
        if z['draw'] != 'random' or z['target'] != list(draw(c, j, 'random', None)[0]):
            raise ValueError('Changed continuously randomized opponent')
    ad = actor.admitted
    play.update(admitted=ad, receipt=None, feedback=None, optical_photos=tap.photos)
    if ad is None or mode != 'practice':
        return play
    t = ad['tick'] * MP.DT
    leg = next((j for j, o in reversed(list(enumerate(play['placements']['delivered'])))
                if o['far_contact']['time'] < t), None)
    if leg is None:
        return play
    q = play['placements']['delivered'][leg]
    next_leg = play['placements']['delivered'][leg + 1:leg + 2]
    paid, answered = bool(q['near_landed']), bool(q['near_landed'] and next_leg and next_leg[0]['near_bounce'])
    cut = obs.contact_time(q)
    actual = [r for r in actor.features_log if r['changed'] and t <= r['tick'] * MP.DT < cut]
    measurement, kind = tap.label()
    observed = echo.by_pv(measurement, donors) if measurement is not None else None
    play['receipt'] = dict(leg=leg, paid=paid, answered=answered, contact=bool(q['near_contact']),
                           issued=len(actual), issued_tape=actual, observed=observed, kind=kind,
                           departure=measurement, authority=actor.authority)
    play['optical_lesson'] = dict(stereo=[[t, p.tolist()] for t, p in tap.pinned],
                                  encoders=[[t, q.tolist()] for t, q in tap.poses])
    play['feedback'] = agent.update(ad, float(paid) + .4 * float(answered), observed, len(actual))
    return play


def close(a, actor, cam):
    actor.close()
    if cam.renderer._gl_context:
        cam.renderer._gl_context.make_current()
    cam.close()
    a.close()


def resources(ready, roster):
    a = MP.arena()
    with patch.object(fb, 'Feedback', Actor):
        actor, raw, cam, rig = base.resources(a, ready, roster)
    actor.ik = MP.BladeIK(a)
    return a, actor, raw, cam, rig


def actual_opportunity(x):
    return x is not None and x['issued'] >= 4


def paired_class(a, b):
    ca, cb = a['admitted'], b['admitted']
    if ca is None or cb is None:
        return ca == cb
    if any(ca[k] != cb[k] for k in ('tick', 'cell', 'encoders', 'public_ball', 'explore')):
        return False
    if ca['explore'] and ca['option'] != cb['option']:
        return False
    first = ca['tick']
    return (a['actions'][:first] == b['actions'][:first] and
            [e for e in a['events'] if e['time'] <= first * MP.DT] ==
            [e for e in b['events'] if e['time'] <= first * MP.DT])


def practice_metrics(rows, models):
    out = {}
    for tag in ('reward', 'signed'):
        d = Counter()
        bins = [[Counter() for _ in MODES] for _ in range(2)]
        for row in rows:
            p = row['arms'][tag]
            d['whole_score'] += p['score']['learner']
            r, ad = p['receipt'], p['admitted']
            if not actual_opportunity(r):
                continue
            d['affected'] += 1
            d['paid_answered'] += bool(r['paid'] and r['answered'])
            if not ad['explore']:
                continue
            d['explore'] += 1
            d['observed'] += r['observed'] is not None
            d['visual_miss'] += (not r['paid'] and r['observed'] is not None)
            b = bins[ad['cell']][ad['option']]
            b['issued'] += 1
            b['observed'] += r['observed'] is not None
            b['paid_answered'] += bool(r['paid'] and r['answered'])
        out[tag] = dict(**d, bins=[[dict(x) for x in group] for group in bins],
                        preferred=models[tag].state()['best'])
    losses, wins = 0, 0
    for row in rows:
        if row['role'] != 'routine':
            continue
        a, b = (base.offered(row['arms'][k]['placements']) for k in ('reward', 'signed'))
        losses += a['paid'] and not b['paid']
        wins += b['paid'] and not a['paid']
    out['signed_routine_net'] = wins - losses
    out['initial_viability'] = (min(out[k].get('affected', 0) for k in ('reward', 'signed')) >= 5
                                and out['signed'].get('observed', 0) >= 3 and losses - wins < 3)
    bins = out['signed']['bins']
    out['held_viability'] = (
        out['initial_viability'] and losses - wins <= 1 and out['signed'].get('paid_answered', 0) >= 4 and
        out['signed'].get('visual_miss', 0) >= 2 and
        all(x.get('issued', 0) >= 2 and x.get('observed', 0) >= 1 for xx in bins for x in xx) and
        all(any(min(xx[i].get('issued', 0), xx[i+1].get('issued', 0)) >= 3 for i in (0, 2)) for xx in bins) and
        out['signed']['preferred'] != out['reward']['preferred'] and any(k is not None for k in out['signed']['preferred']))
    return out


def reconstruct(rows):
    agents = {k: Bandit(k == 'signed') for k in ('reward', 'signed')}
    for row in rows:
        for tag, m in agents.items():
            d = row['arms'][tag]
            ad = d['admitted']
            if ad is None:
                continue
            if m.assign(ad['cell'], 'practice') != (ad['option'], ad['explore']):
                raise ValueError('Online treatment history mismatch')
            r = d['receipt']
            if r is None:
                continue
            got = m.update(ad, float(r['paid']) + .4 * float(r['answered']), r['observed'], r['issued'])
            if got != d['feedback']:
                raise RuntimeError('Stored stream does not reconstruct')
    return agents


def practice():
    p = checked()
    roster = p['practice']
    state = (_read(DATA) if DATA.exists() else
             dict(protocol=_hash(PLAN), rows=[], pending=None, complete=False))
    if state['protocol'] != _hash(PLAN) or state['pending']:
        raise RuntimeError('Interrupted actual assigned point. Do not rewind.')
    if state['complete']:
        return
    if len(state['rows']) >= STAGE and not state['metrics']['initial_viability']:
        return
    prior = reconstruct(state['rows'])
    ready = _read(fb.SOURCE)['ready']
    donors = echo.donations({r['card']['id'] for r in roster + p['held']})
    both = ('reward', 'signed')
    with enabled(), MP.centered(ready):
        envs = {tag: resources(ready, [x['card'] for x in roster + p['held']]) for tag in both}
        try:
            for i, row in enumerate(roster[len(state['rows']):], len(state['rows'])):
                state['pending'] = row['card']['id']
                _write(DATA, state)
                arms = {}
                for tag in (both if i % 2 == 0 else both[::-1]):
                    arms[tag] = trial(*envs[tag], row, prior[tag], 'practice', donors)
                if not paired_class(arms['reward'], arms['signed']):
                    raise RuntimeError('Practice differed before the first admitted action')
                state['rows'].append(dict(card=row['card'], role=row['role'], arms=arms))
                state['pending'] = None
                state['metrics'] = practice_metrics(state['rows'], prior)
                _write(DATA, state)
                print('TT221 practice', i + 1, row['card']['id'], row['role'], [
                    (arms[k]['score']['learner'], arms[k]['admitted'],
                     None if arms[k]['receipt'] is None else (
                          arms[k]['receipt']['issued'], arms[k]['receipt']['observed'])) for k in both], flush=True)
                if i + 1 == STAGE:
                    print('TT221 pilot', state['metrics'], flush=True)
                    if not state['metrics']['initial_viability']:
                        state['stopped'] = 'initial physical/sensor/routine gate'
                        _write(DATA, state)
                        return
        finally:
            for a, actor, raw, cam, rig in envs.values():
                close(a, actor, cam)
    state['complete'] = True
    _write(DATA, state)
    frozen = dict(protocol=_hash(PLAN), practice=_hash(DATA), metrics=state['metrics'],
                  weights={k: v.state() for k, v in prior.items()})
    _write(FROZEN, frozen)
    print('TT221 frozen', frozen['metrics'], flush=True)


def assessment():
    p = checked()
    w = _read(FROZEN)
    if w['protocol'] != _hash(PLAN) or w['practice'] != _hash(DATA) or not w['metrics']['held_viability']:
        raise ValueError('Practice does not establish conditional signed authority')
    ready = _read(fb.SOURCE)['ready']
    rating = dict(protocol=_hash(PLAN), weights=_hash(FROZEN), rows=[])
    if HELD.exists():
        rating = _read(HELD)
        if rating['weights'] != _hash(FROZEN) or rating.get('pending'):
            raise RuntimeError('Held assessment changed or interrupted. No retry.')
    agent = reconstruct(_read(DATA)['rows'])
    agent['stock'] = Bandit(False)
    order = ('stock', 'reward', 'signed')
    with enabled(), MP.centered(ready):
        env = resources(ready, [r['card'] for r in p['practice'] + p['held']])
        try:
            for j, row in enumerate(p['held'][len(rating['rows']):], len(rating['rows'])):
                arms = {}
                rating['pending'] = row['card']['id']
                _write(HELD, rating)
                for tag in order[j % 3:] + order[:j % 3]:
                    arms[tag] = trial(*env, row, agent[tag], 'stock' if tag == 'stock' else 'held')
                print('TT221 held', row['card']['id'], [arms[k]['score']['learner'] for k in order], flush=True)
                rating['rows'].append(dict(card=row['card'], arms=arms))
                rating.pop('pending')
                _write(HELD, rating)
        finally:
            close(*env[:2], env[3])
    totals = {k: sum(r['arms'][k]['score']['learner'] for r in rating['rows']) for k in order}
    fixed, wins = [], 0
    for r in rating['rows']:
        a, b = (r['arms'][k] for k in ('stock', 'signed'))
        wins += int(b['score']['learner'] > a['score']['learner'])
        for j, (oa, ob) in enumerate(zip(a['placements']['delivered'], b['placements']['delivered'])):
            if any(oa[k] != ob[k] for k in ('far_contact', 'near_bounce')):
                continue
            after = b['placements']['delivered'][j + 1:j + 2]
            answered = bool(after and after[0]['near_bounce'])
            if not oa['near_landed'] and ob['near_landed'] and answered:
                fixed.append(dict(release=r['card']['id'], leg=j, fixed=True))
    rating.update(complete=True, scores=totals, wins_against_stock=wins, matched_answered_rescues=fixed,
                  qualifies_for_cad=bool(fixed and wins >= 2 and totals['signed'] >= max(totals['reward'], totals['stock']) + 3))
    _write(HELD, rating)


def verify():
    checked()
    rating = _read(HELD)
    if not rating['qualifies_for_cad']:
        raise ValueError('No qualified complete point rescue')
    focus = {w['release'] for w in rating['matched_answered_rescues']}
    evidence = []
    with enabled(cameras=False), MP.centered(_read(fb.SOURCE)['ready']):
        a = MP.arena(width=64, height=48)
        cad = MP.arena(width=64, height=48, detail='cad')
        clearance = CourtClearance(cad.model, articulated=True)
        try:
            for row in rating['rows']:
                c = row['card']
                if c['id'] not in focus:
                    continue
                for arm, p in row['arms'].items():
                    a.launch(p['shot'], card=c)
                    a.partner.reset(seed=c['seed'])
                    guarded(a, clearance)
                    hits = []
                    with contact_observer(a, hits):
                        for command in p['actions']:
                            a.exchange(command, MP.FAR_COMMAND)
                    if (digest_json(a.events) != digest_json(p['events']) or
                            digest_json(a.point_placements()) != digest_json(p['placements'])):
                        raise ValueError('Failed exact CAD verification of actual whole tape')
                    verify_clearance(a)
                    evidence.append(dict(release=c['id'], arm=arm, cad=a.clearance_result(), hits=hits,
                                         events_sha256=digest_json(a.events), actual_paid=p['score']['learner']))
        finally:
            cad.close()
            a.close()
    _write(CAD, dict(assessment=_hash(HELD), exact=True, rows=evidence))


def inventory():
    a = _read(SOURCE)
    ro, held = read_roster()
    o = _read(obs.OUT)
    possible = Counter()
    for p in ro:
        r = a['rows'][p['index']]
        keys = [
            n for n in r['searches']
            if r['placements']['delivered'][0]['far_contact']['time'] < MP.DT * n['tick']
        ]
        if any(n['tick'] < 130 and old.opportunity(n) for n in keys):
            possible[p['role']] += 1
    raw, other = (_read(obs.TT75 / f'fresh-{k}.json.gz') for k in ('stock', 'dense'))
    with MP.centered(raw['ready']):
        env = MP.arena()
        try:
            ik = MP.BladeIK(env)
            act = env._arm_ids[1][2]
            stride = env._joint_increments[act] * env.control_dt / env.model.opt.timestep
            sampled = []
            for phase in (0, 1):
                s, n = deepcopy(raw), deepcopy(other)
                for r in [*s['rows'], *n['rows']]:
                    f = r['forward_observer']
                    f['public_points'] = [x for x in f['public_points'] if round(120 * x['time']) % 2 == phase]
                got = obs.tracks(s, n, ik, lambda xy, poses, onset:
                                 obs.censored_impulse(xy, poses, onset, segment=.126))
                aud = obs.assess(got['rows'])
                sampled.append(dict(phase=phase, counts=got['counts'],
                                    audit=aud.get('public_outgoing_audit'),
                                    contrast=aud.get('native_only_audit')))
            rows = {x['release']: x for x in o['TT75_censored']['rows']}
            yaw, lift, cross, actual = [], [], [], []
            for c, a, b in zip(raw['cards'], raw['rows'], other['rows'], strict=True):
                row = rows.get(c['id'])
                if not row:
                    continue
                k = row['first_diff']
                ar = {p['tick']: p for p in a['forward_observer']['decisions']}
                br = {p['tick']: p for p in b['forward_observer']['decisions']}
                for j in range(k, min(k + 10, len(a['actions']), len(b['actions']))):
                    if j not in ar or j not in br:
                        continue
                    qs = np.array(ar[j]['encoders'])
                    dirs, D = axes(ik, qs, stride)
                    cmd = np.array(a['actions'][j])[:5]
                    actual.append(((D @ (np.array(br[j]['encoders'])[:5] - qs[:5]))[[3, 4]]).tolist())
                    out = []
                    for d in dirs:
                        lo, hi = [np.clip(cmd + s * AMPLITUDE * d, -.8, .8) for s in (-1, 1)]
                        out.append(hi - lo)
                    yaw.append((D @ out[0])[3])
                    lift.append((D @ out[1])[4])
                    cross.append(float(np.dot(out[0], out[1]) / np.linalg.norm(out[0]) / np.linalg.norm(out[1])))
        finally:
            env.close()
    out = dict(course={'practice': len(ro), 'held': len(held)}, old_weak_note_capacity=dict(possible),
               observation_archive=o['TT75_censored']['counts'], sensor_60hz=sampled)
    out['encoder_axis_calibration'] = dict(n=len(cross), median_yaw_action_projection=float(np.median(yaw)),
                                          median_lift_action_projection=float(np.median(lift)),
                                          median_abs_axis_cosine=float(np.median(np.abs(cross))),
                                          historical_motion_in_same_task_axes_p90=np.quantile(np.abs(actual), .9, axis=0).tolist())
    _write(ROOT / 'inventory.json', out)
    print(out, flush=True)


def run():
    practice()
    if FROZEN.exists() and _read(FROZEN)['metrics']['held_viability']:
        assessment()
        if _read(HELD)['qualifies_for_cad']:
            verify()


if __name__ == '__main__':
    args = ArgumentParser(description=__doc__)
    args.add_argument('stage', choices=('inventory', 'seal', 'practice', 'assessment', 'verify', 'run'))
    globals()[args.parse_args().stage]()
