"""Test the TT124 regulation-only positive control on six new normal points."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt124_contact_curriculum as tt
from .tt31_curriculum import card, opening_candidates
from .tt37_opponent_audit import contact_observer, guarded, verify_clearance
from .tt40_long_low import same_trace

PLAN = tt.ROOT / 'regulation.protocol.json'
OUT = tt.ROOT / 'regulation.games.json.gz'
VERIFIED = tt.ROOT / 'regulation.replay.json'
COUNT = 6
SEED = 12420261129
MODES = ('stock', 'regulation')


class TimedPopulation(tt.Population):
    def search(self, *args):
        start = process_time()
        action, warm, note = super().search(*args)
        note['cpu_s'] = process_time() - start
        return action, warm, note


def seal(feeds):
    old = tt.checked()
    prior = tt._read(tt.CARRY.with_name('protocol.json'))
    fresh = tt._read(tt.FRESH_PLAN)
    sensitivity = tt._read(tt.opt.sensitivity.MODEL)
    excluded = set(prior['training_releases']) | set(fresh['exclude'])
    excluded.update(c['id'] for c in (*fresh['practice'], *old['cases'], *old['games'], *prior['practice']))
    excluded.update(v['id'] for v in sensitivity['observations'] if 'entry' in v)
    with np.load(tt.opt.few.MODEL) as f:
        excluded.update(f['ids'].tolist())
    for p in (tt.mpc.BANK, tt.course.PRACTICE):
        excluded.update(r['card']['id'] for r in tt._read(p.with_suffix('.json'))['practice'])
    launches = tt.mpc.measured_launches(feeds)
    eligible = sorted(s['id'] for s in opening_candidates(launches) if s['id'] not in excluded)
    if len(eligible) < COUNT:
        raise ValueError('Too few release-disjoint, standard eligible measured openings')
    rng = np.random.default_rng(SEED)
    roster = [dict(card(int(i), 'full', j, int(rng.integers(1, 2**30))), profile='reach', opening='random',
                   reply_seed=int(rng.integers(1, 2**30))) for j, i in enumerate(rng.choice(eligible, COUNT, replace=False))]
    plan = dict(schema='tt124-regulation-full-points-1', source=tt._hash(tt.PLAN), fork=tt._hash(tt.OUT),
                starting=tt._hash(tt.CARRY_FIELDS), feeds=tt._hash(feeds), cards=roster, eligible=len(eligible), excluded=sorted(excluded),
                rule='Six new prospectively ordered releases without any score or playability filter. Both actors start with the same TT107 memory and keep learning online from actual legal landings only. One physical measured launch per point. Same TT37 opponent and continuous draw stream per pair. Every launch counts. The added search is gated by an inbound public estimate and the absence of a perturbation-supported original joint candidate. No virtual geometry and no actor access to the case ID, true future shot or hidden arena state.')
    if PLAN.exists() and tt._read(PLAN) != plan:
        raise ValueError('New request would change prospectively fixed games')
    tt._write(PLAN, plan)
    print('sealed normal games', [c['id'] for c in roster], 'from', len(eligible), 'eligible measured recordings', flush=True)


def compare(a, b):
    same, changes = 0, []
    for left, right in zip(a['placements']['delivered'], b['placements']['delivered']):
        if not all(left.get(k) and right.get(k) and same_trace(left[k], right[k]) for k in ('far_contact', 'near_bounce')):
            continue
        same += 1
        if left['near_landed'] != right['near_landed']:
            changes.append(dict(leg=left['leg'], stock=left['near_landed'], regulation=right['near_landed']))
    return dict(identical_offers=same, changes=changes)


def tally(rows):
    total = {m: Counter() for m in MODES}
    for pair in rows:
        for mode, r in pair['arms'].items():
            count = r['score']['learner']
            latest = total[mode]
            latest.update(own=count, far=r['score']['opponent'], zero=not count, games=1,
                          windows=len(r['extra_search']), issued=sum(s['issued'] for s in r['extra_search']),
                          total_cpu_s=r['runtime_cpu_s'], extra_cpu_s=sum(s['cpu_s'] for s in r['extra_search']),
                          learning_updates=r['planner'].get('updates', 0))
            latest['longest'] = max(latest['longest'], count)
    changes = [r for x in rows for r in x['matching']['changes']]
    return dict(modes={m: dict(v) for m, v in total.items()}, identical_offers=sum(r['matching']['identical_offers'] for r in rows),
                matched_rescues=sum(r['regulation'] for r in changes), matched_losses=sum(r['stock'] for r in changes))


def run(feeds):
    plan = tt._read(PLAN)
    if (plan['source'] != tt._hash(tt.PLAN) or plan['fork'] != tt._hash(tt.OUT)
            or plan['starting'] != tt._hash(tt.CARRY_FIELDS) or plan['feeds'] != tt._hash(feeds)):
        raise ValueError('Assigned source differs')
    if OUT.exists():
        saved = tt._read(OUT)
        if saved['protocol'] != tt._hash(PLAN):
            raise ValueError('Assigned sequence differs')
    else:
        saved = dict(protocol=tt._hash(PLAN), rows=[])
    ready = np.asarray(tt._read(tt.mpc.BANK.with_suffix('.json'))['ready'])
    with np.load(tt.mpc.BANK) as f:
        raw = tt.mpc.DeepField(f, 'local')
    shots = tt.mpc.measured_launches(feeds)
    with tt.school.enabled(), tt.mpc.centered(ready), patch.object(tt.opt, 'RNG', tt.SALT), patch.object(tt, 'Population', TimedPopulation):
        arena = tt.mpc.arena()
        camera, rig, *limits = tt.mpc.resources(arena)
        actors = {}
        try:
            for m in MODES:
                actor = actors[m] = tt.actor_factory(raw, limits, m, held=[c['id'] for c in plan['cards']])
                tt.resume(actor, tt.CARRY)
                if saved['rows']:
                    path = OUT.with_name(f'regulation-{m}-{len(saved["rows"])}.npz')
                    signature = saved['rows'][-1]['checkpoint'][m]
                    if tt._hash(path) != signature:
                        raise ValueError('Cannot continue exact learned state')
                    tt.course.resume(actor, path, dict(checkpoint_sha256=signature,
                                     rows=[None] * actor.serial + [pair['arms'][m] for pair in saved['rows']]))
            for c in plan['cards'][len(saved['rows']):]:
                arms, checkpoints = {}, {}
                for m, actor in actors.items():
                    receipt = tt.mpc.play(arena, camera, rig, *limits, ready, c, shots[c['id']], raw,
                                          actor, tt.course.OPTIC, 'live', 240)
                    if any(x['target'] != list(tt.draw(c, k, 'random', None)[0])
                           for k, x in enumerate(receipt['placements']['requested'])):
                        raise ValueError('Standard independently drawn TT37 target differs')
                    arms[m] = dict(receipt, extra_search=actor.expanded)
                    path = OUT.with_name(f'regulation-{m}-{len(saved["rows"])+1}.npz')
                    checkpoints[m] = tt.course.save(actor, path)
                    print(c['id'], m, receipt['score']['learner'], 'searches', len(actor.expanded),
                          'issued', sum(s['issued'] for s in actor.expanded), 'cpu', round(receipt['runtime_cpu_s'], 2), flush=True)
                saved['rows'].append(dict(card=c, arms=arms, matching=compare(arms['stock'], arms['regulation']), checkpoint=checkpoints))
                saved['summary'] = tally(saved['rows'])
                saved['complete'] = len(saved['rows']) == len(plan['cards'])
                tt._write(OUT, saved)
        finally:
            for actor in actors.values():
                actor.close()
            camera.renderer._gl_context.make_current()
            camera.close()
            arena.close()
    print(saved['summary'], flush=True)


def verify():
    """Check every action-divergent pair (plus the first pair) at full CAD."""
    plan, result = tt._read(PLAN), tt._read(OUT)
    if not result['complete'] or result['protocol'] != tt._hash(PLAN):
        raise ValueError('Whole-point evidence must finish the sealed course')
    ready = np.asarray(tt._read(tt.mpc.BANK.with_suffix('.json'))['ready'])
    checks = []
    digest = tt.school.digest_json
    with tt.mpc.centered(ready):
        a = tt.mpc.arena(width=64, height=48)
        cad = tt.mpc.arena(width=64, height=48, detail='cad')
        clear = tt.school.CourtClearance(cad.model, articulated=True)
        try:
            for i, pair in enumerate(result['rows']):
                c = plan['cards'][i]
                if pair['card'] != c:
                    raise ValueError('Game provenance differs')
                old, new = [pair['arms'][m] for m in MODES]
                if i and old['actions'] == new['actions']:
                    if digest(old['events']) != digest(new['events']):
                        raise ValueError('Equal tapes have different referee receipts')
                    continue
                item = dict(id=c['id'], identical_tape=old['actions'] == new['actions'], arms={})
                for k, r in pair['arms'].items():
                    a.launch(r['shot'], card=c)
                    a.partner.reset(seed=c['seed'])
                    guarded(a, clear)
                    contacts = []
                    with contact_observer(a, contacts):
                        for u in r['actions']:
                            a.exchange(np.asarray(u), tt.mpc.FAR_COMMAND)
                    verify_clearance(a)
                    check = a.clearance_result()
                    if (check['penetration_samples'] or digest(a.events) != digest(r['events'])
                            or digest(a.point_placements()) != digest(r['placements'])):
                        raise ValueError('Original CAD or referee failed on a changed normal point')
                    item['arms'][k] = dict(controls=len(r['actions']), contacts=len(contacts),
                        events_sha256=digest(a.events), action_sha256=digest(r['actions']),
                        complete=a.events[-1]['kind'] == 'point', clearance=check)
                checks.append(item)
        finally:
            a.close()
            cad.close()
    tt._write(VERIFIED, dict(source=tt._hash(OUT), replays=checks))
    print([(x['id'], x['identical_tape'], [a['clearance']['samples'] for a in x['arms'].values()]) for x in checks], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('seal', 'run', 'verify'))
    p.add_argument('--feeds', type=Path, default=Path('/tmp/tt25-rallies.json'))
    args = p.parse_args()
    if args.mode == 'verify':
        verify()
    else:
        (seal if args.mode == 'seal' else run)(args.feeds)
