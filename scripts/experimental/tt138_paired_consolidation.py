"""Let paired physical experience protect or admit a local learned joint prior."""

import argparse
from collections import Counter, deque
from pathlib import Path
from time import process_time

import numpy as np

from . import tt118_issued_prefix as replay
from . import tt123_continual_transfer as held
from . import tt124_contact_curriculum as curriculum
from . import tt124_regulation_season as expanded
from . import tt49_cumulative_memory as history
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt138_paired_consolidation')
PLAN = ROOT / 'protocol.json'
BANK = ROOT / 'vouchers.npz'
PROBE = ROOT / 'crossmatch.json'
mpc, school, course = replay.mpc, replay.school, replay.course
TT111 = curriculum.FRESH_PLAN.parent
RELEASE_RADIUS = .95
TWO_RELEASE_RADIUS = 1.32
VETO_MARGIN = .19
NOVEL_RAD = .027
ROSTER = (('early', TT111 / 'before.json.gz', TT111 / 'live-24.json.gz', 0, 24),
          ('late', TT111 / 'live-192.json.gz', expanded.OUT, 120, 72))


def source_pairs():
    for key, source, following, shift, count in ROSTER:
        old, new = _read(source), _read(following)
        cards = old['cards'][shift:shift+count]
        cards1 = new['cards'][:count] if 'cards' in new else _read(expanded.PLAN)['cards']
        if cards != cards1 or min(len(old['rows'])-shift, len(new['rows'])) < count:
            raise ValueError('Paired actual histories differ')
        yield key, cards, old, new, shift


def first_difference(a, b):
    return next((j for j, (x, y) in enumerate(zip(a['actions'], b['actions'])) if x != y), None)


def achieved(row, offer):
    if not offer['near_landed']:
        return 0
    upcoming = row['placements']['delivered']
    leg = offer['leg'] + 1
    if leg >= len(upcoming) or not (upcoming[leg].get('far_contact') and upcoming[leg].get('near_bounce')):
        return None
    return 1 + int(upcoming[leg]['near_landed'])


def contrast(card, first, second):
    if first['shot'] != second['shot']:
        raise ValueError('An episode used different measured openings')
    split = first_difference(first, second)
    if split is None:
        return None, 'identical action prefix'
    for a, b in zip(first['placements']['delivered'], second['placements']['delivered']):
        if not all(a.get(k) and a[k] == b.get(k) for k in ('far_contact', 'near_bounce')):
            continue
        ends = [(x['near_contact'] or x['near_bounce'])['step'] + 20 * (x['near_contact'] is None) for x in (a, b)]
        if not a['far_contact']['step'] + 3 <= split < min(ends):
            continue
        grade = [achieved(first, a), achieved(second, b)]
        cut = dict(id=card['id'], split=split, leg=a['leg'], offered=a['far_contact']['step'], grades=grade)
        if None in grade:
            return cut, 'censored'
        return cut, 'equal' if grade[0] == grade[1] else 'favor recent' if grade[1] > grade[0] else 'protect old'
    return None, 'no first-divergence paired offer'


def seal():
    cards = _read(held.PLAN)['assessment']
    hold_ids = {r['id'] for r in cards}
    roster, counts = [], {}
    for source, c, old, recent, shift in source_pairs():
        count = Counter()
        for j, (card, a, b) in enumerate(zip(c, old['rows'][shift:], recent['rows'], strict=True)):
            if card['id'] in hold_ids:
                raise ValueError('Held release in physical qualification')
            witness, kind = contrast(card, a, b)
            count[kind] += 1
            if kind in ('favor recent', 'protect old'):
                roster.append(dict(witness, source=source, i=j, sign=1 if kind == 'favor recent' else -1))
        counts[source] = dict(count)
    sources = {p for _, a, b, _, _ in ROSTER for p in (a, b)} | {expanded.PLAN, held.PLAN, mpc.BANK, course.OPTIC}
    document = dict(schema='tt138-paired-local-write-1', files={str(p): _hash(p) for p in sorted(sources)},
        counts=counts, pairs=roster, held=cards, release_radius=RELEASE_RADIUS,
        second_release_radius=TWO_RELEASE_RADIUS, veto_margin=VETO_MARGIN, novelty_rad=NOVEL_RAD,
        question='At the first changed issued command, both physical histories have the same prefix and same far strike and near bounce. Score the current legal return plus the next one if genuine opponent reply and bounce were supplied. Do not reward a branch with an opponent fault or infer from late unmatched balls. The later variant can earn exactly one reserved local proposal slot only with support from a second separate paired release and distance past unfavorable vouchers. When unsupported, the original candidate list is unchanged down to bit identity. The wrapper never directly issues the archived trajectory.',
        stop='Leave entire releases out of the short public history qualification. Advance only if at least two favorable releases can be identified at original available search clocks and the count of falsely supported unfavorable releases is at most half the favorable ones. Use the fixed TT123 releases only as held whole games, never in this fitting screen. No playbacks of held future actor outcomes to decide a policy threshold.')
    ROOT.mkdir(exist_ok=True, parents=True)
    if PLAN.exists() and _read(PLAN) != document:
        raise ValueError('Prospective paired consolidation assignments changed')
    _write(PLAN, document)
    print('paid comparisons', counts, 'contrasts', len(roster), flush=True)


def checked():
    p = _read(PLAN)
    if any(_hash(Path(k)) != v for k,v in p['files'].items()):
        raise ValueError('Locked pairs or camera model changed')
    return p


def integrated(reference, tape, stride, lo, hi):
    goals = []
    for u in tape:
        reference = np.clip(reference + stride * u, lo, hi)
        goals.append(reference.copy())
    return mpc.tail(np.asarray(goals), mpc.HORIZON)


def collect():
    p = checked()
    paired = {key: (cards, d, later, shift) for key, cards, d, later, shift in source_pairs()}
    records, states, goals, groups, marks, clocks = [], [], [], [], [], []
    with school.enabled():
        for j, case in enumerate(p['pairs']):
            started = process_time()
            cards, old, new, shift = paired[case['source']]
            i, split = case['i'], case['split']
            r, t, card = old['rows'][i+shift], new['rows'][i], cards[i]
            ready = np.asarray(old['ready'])
            if r['actions'][:split] != t['actions'][:split]:
                raise ValueError('Unexpected pre-decision action')
            with mpc.centered(ready):
                a = mpc.arena()
                cam, rig, stride, lo, hi = mpc.resources(a)
                try:
                    eye, x, q, ref, _, feature, history = school.observed_prefix(a, cam, rig, card, r, split, a._arm_ids[1][2])
                    tracker = mpc.Vision(rig, a.control_dt, raw=True)
                    tracker.eye = mpc.LearnedOptics(tracker.eye, course.OPTIC)
                    samples = []
                    for tick, image, joints, reference in history:
                        c = mpc.observed(tracker, tick, image, joints)
                        if split-7 <= tick:
                            samples.append((tick, c, joints, reference))
                    samples.append((split, x, q, ref))
                    count = 0
                    old_search = {o['tick'] for o in r['searches']}
                    new_search = {o['tick'] for o in t['searches']}
                    for tick, obs, q0, r0 in samples:
                        searchable = tick in old_search or tick in new_search
                        if obs is None or obs[4] >= -.9 or not -.52 > obs[1] > -1.18 or obs[2] <= .77:
                            continue
                        command0 = integrated(r0, np.asarray(r['actions'][tick:tick+mpc.HORIZON]), stride, lo, hi) - r0
                        command1 = integrated(r0, np.asarray(t['actions'][tick:tick+mpc.HORIZON]), stride, lo, hi) - r0
                        if np.sqrt(np.mean((command0-command1)**2)) < NOVEL_RAD:
                            continue
                        states.append(mpc.query(obs,q0,r0))
                        goals.append(command1)
                        groups.append(j)
                        marks.append(case['sign'])
                        clocks.append((tick, searchable))
                        count += 1
                    records.append(dict(case=case, usable_rows=count, cpu_s=process_time()-started))
                    print(case['id'], case['sign'], count, round(records[-1]['cpu_s'], 2), flush=True)
                finally:
                    cam.renderer._gl_context.make_current()
                    cam.close()
                    a.close()
    np.savez_compressed(BANK, states=np.asarray(states).reshape(-1, len(mpc.OPEN_NORM)), goal=np.asarray(goals).reshape(-1, mpc.HORIZON, 6),
                        group=np.asarray(groups, dtype=int), sign=np.asarray(marks,dtype=int), clock=np.asarray(clocks,dtype=int).reshape(-1,2),
                        release=np.asarray([p['pairs'][j]['id'] for j in groups], dtype=int), protocol=_hash(PLAN))
    _write(ROOT / 'sensors.json', dict(protocol=_hash(PLAN), bank=_hash(BANK), physical=records))


class Vouchers:
    def __init__(self, path=BANK):
        with np.load(path) as z:
            if str(z['protocol']) != _hash(PLAN):
                raise ValueError('Voucher samples do not belong to the paired study')
            self.states, self.goal, self.group, self.sign, self.release, self.clock = (
                z[k].copy() for k in ('states','goal','group','sign','release','clock'))

    def qualify(self, x, exclude=None):
        d = np.linalg.norm(self.states-x, axis=1)
        mask = np.ones(len(d), dtype=bool) if exclude is None else self.release != exclude
        order = np.argsort(np.where(mask & (self.sign == 1), d, np.inf), kind='stable')
        near = [k for k in order if mask[k] and self.sign[k] == 1 and d[k] <= TWO_RELEASE_RADIUS]
        if not near:
            return None, 'outside recent support'
        i = near[0]
        if d[i] > RELEASE_RADIUS or not any(self.release[k] != self.release[i] for k in near[1:]):
            return None, 'no independent nearby substantial support'
        veto = float(np.min(d[mask & (self.sign == -1)], initial=np.inf))
        if veto <= d[i] + VETO_MARGIN:
            return None, 'paired unfavorable context nearby'
        return i, 'supported'


def crossmatch():
    p, bank = checked(), Vouchers()
    hits, traces = {}, []
    samples = zip(bank.states, bank.group, bank.sign, bank.clock, bank.release, strict=True)
    for tick_index, (key, j, score, clock, release) in enumerate(samples):
        if not clock[1]:
            continue
        receipt = hits.setdefault(int(release), dict(sign=int(score), tested=0, routed=0))
        receipt['tested'] += 1
        i, why = bank.qualify(key, int(release))
        receipt['routed'] += int(i is not None)
        trace = dict(group=int(j), reason=why, time=int(clock[0]), destination=None if i is None else int(bank.release[i]))
        if i is not None:
            distance = np.linalg.norm(bank.states[i] - key)
            trace.update(distance=float(distance), tape_rms_rad=float(np.sqrt(np.mean((bank.goal[i]-bank.goal[tick_index])**2))))
        traces.append(trace)
    let = sum(v['sign'] > 0 and v['routed'] > 0 for v in hits.values())
    veto = sum(v['sign'] < 0 and v['routed'] > 0 for v in hits.values())
    result = dict(protocol=_hash(PLAN), bank=_hash(BANK), releases=hits, traces=traces, favorable=let, unfavorable=veto,
                  advances=let>=2 and veto*2<=let)
    _write(PROBE, result)
    print('favorable', let, 'unfavorable', veto, 'advances', result['advances'], flush=True)


def substitute(slate, correction, ref, low, high, limit):
    """Preserve the full input on abstention and every slot but the last on intervention."""
    if correction is None or len(slate) != limit:
        return slate
    target = np.clip(ref + correction, low, high)
    if any(np.sqrt(np.mean((target - o[0])**2)) < NOVEL_RAD for o in slate):
        return slate
    return [*slate[:-1], (target, True)]


def behavioral_parity():
    """Compare literal ordered proposals, not simulated acceptance or returns."""
    checked()
    bank = Vouchers()
    old, latest = held.SOURCES['pre96'], held.SOURCES['post288']
    ready = np.asarray(_read(mpc.BANK.with_suffix('.json'))['ready'])
    with mpc.centered(ready):
        clinic = mpc.OpticalClinic(body=True)
        try:
            priors = course.Carried(mpc.BANK, clinic, practice=[course.PRACTICE], held=set())
            old_bank = deque(history.load_rows(old), maxlen=768)
            new_bank = deque(history.load_rows(latest), maxlen=768)
            axes = clinic.actuators
            lo, hi = clinic.twin._joint_low[axes], clinic.twin._joint_high[axes]
            rows = []
            key_of = lambda item: (item[0].tobytes(), item[1])
            for ix in np.flatnonzero(bank.clock[:,1]):
                encoded = bank.states[ix] * mpc.OPEN_NORM
                x = encoded[:6]
                q = np.r_[encoded[6:11], ready[-1]]
                r = np.r_[q[:5]+encoded[11:16], ready[-1]]
                priors.online = old_bank
                left = priors.priors(x,q,r,7)
                priors.online = new_bank
                right = priors.priors(x,q,r,7)
                dest, reason = bank.qualify(bank.states[ix], int(bank.release[ix]))
                merged = substitute(left, None if dest is None else bank.goal[dest], r, lo, hi, 7)
                same = list(map(key_of,left)) == list(map(key_of,merged))
                if dest is None and not same:
                    raise ValueError('Abstaining gate changed a legacy motion')
                if list(map(key_of,left[:-1])) != list(map(key_of,merged[:-1])):
                    raise ValueError('An admitted route escaped the one-slot budget')
                if not left or not right:
                    raise ValueError('The ordinary slate unexpectedly lacks a movement')
                rows.append(dict(release=int(bank.release[ix]), sign=int(bank.sign[ix]), tick=int(bank.clock[ix,0]),
                      reason=reason, substituted=not same, old_count=len(left), latest_count=len(right),
                      same_top=key_of(left[0])==key_of(right[0]), old_top_rms_rad=float(np.sqrt(np.mean((left[0][0]-right[0][0])**2))),
                      identical_between_banks=len(set(map(key_of,left)) & set(map(key_of,right))),
                      retarget_relative_rms_rad=None if dest is None else float(np.sqrt(np.mean((bank.goal[dest]-bank.goal[ix])**2)))))
        finally:
            clinic.twin.close()
    doc = dict(protocol=_hash(PLAN), sensor_bank=_hash(BANK), legacy_training_checkpoint=_hash(old),
               latest_training_checkpoint=_hash(latest), rows=rows,
               old_latest_top_identical=sum(x['same_top'] for x in rows), attempts=len(rows),
               abstaining_identity=sum(x['reason'] != 'supported' and not x['substituted'] for x in rows),
               supported_substitutions=sum(x['substituted'] for x in rows))
    _write(ROOT / 'behavioral-parity.json', doc)
    print({k:v for k,v in doc.items() if k not in ('rows','protocol','sensor_bank')}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('seal','collect','crossmatch','parity'))
    args = p.parse_args()
    {'seal':seal, 'collect':collect, 'crossmatch':crossmatch, 'parity':behavioral_parity}[args.mode]()
