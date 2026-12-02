"""Let an already selected two-vote stock motion reach its predicted contact."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from contextlib import nullcontext
from math import ceil, isfinite
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt381_joint_height_opponent as t
from .tt381_joint_height_report import ledger, summary
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path('artifacts/tt384_robust_lease')
PLAN = ROOT / 'protocol.json'
G, MP = t.G, t.G.MP
ROLES = ('ordinary', 'mixed')


@dataclass(frozen=True)
class Plan:
    goals: np.ndarray
    start: int
    stop: int
    lease: int
    source: str


class Lease:
    """Keep the stock search and rank intact. Change only the executed lease."""

    def __init__(self, actor, stride, lower, upper):
        self.actor = actor
        self.step = actor.step
        self.stride = stride
        self.lower = lower
        self.upper = upper
        self.plan = None
        self.records = []
        self.counts = Counter()

    def wire(self, wanted, ref):
        return np.clip((np.clip(wanted, self.lower, self.upper) - ref) / self.stride, -.8, .8)

    def __call__(self, tick, eye, x, q, ref, base):
        a = self.actor
        before = len(a.notes)
        selected = self.step(tick, eye, x, q, ref, base)
        if x is not None and x[4] > .9:
            self.plan = None
            return selected
        note = a.notes[-1] if len(a.notes) > before else {}
        if note.get('robust') == 2 and note.get('chosen') and a.tick == tick and a.best is not None:
            delay = note['contact_delay_s'] / MP.DT
            # stop is exclusive, so a contact forecast at 7.25 clocks owns
            # clock 8 as well. Keep at most the already screened sequence.
            if isfinite(delay) and delay > 0:
                stop = tick + min(len(a.best), ceil(delay - 1e-8) + 1)
                self.plan = Plan(a.best, tick, stop, a.lease, note['chosen'])
                self.counts['two_vote_commitments'] += 1
            else:
                self.plan = None
            return selected
        p = self.plan
        if p is None or tick >= p.stop:
            self.plan = None
            return selected
        if a.best is p.goals and tick - p.start < p.lease:
            return selected  # The stock action was already using this plan.
        kept = p.goals[tick - p.start]
        old_u, new_u = self.wire(selected, ref), self.wire(kept, ref)
        changed = old_u.astype('<f8').tobytes() != new_u.astype('<f8').tobytes()
        if changed:
            a.best, a.tick, a.lease = p.goals, p.start, p.lease
        category = ('weak_' + str(note['robust']) if note.get('chosen') else
                    'preparation' if note.get('prepare') else 'empty_search' if note else 'between_searches')
        self.counts[category] += 1
        self.counts['changed_controls'] += changed
        self.records.append(dict(tick=tick, origin=p.start, stop=p.stop, source=p.source,
                                 category=category, changed=changed, local_stock_u=old_u.tolist(),
                                 preserved_u=new_u.tolist()))
        return kept


def tape(role, *, stock=False):
    return (t.ROOT if stock else ROOT) / f'{role}.json.gz'


def seal():
    old = t.seal()
    sub = t.ROOT / 'active-plan.json'
    paths = [t.PLAN, sub, t.ROOT / 'commission.json', t.SOURCE, G.weights(t.SOURCE),
             G.COURSE.OPTIC, MP.BANK, Path(MP.__file__), Path(__file__)]
    for role in ROLES:
        paths.extend((tape(role, stock=True), G.weights(tape(role, stock=True))))
    d = dict(schema='tt384-complete-two-vote-commitment-v1',
             pins={str(f): _hash(f) for f in paths},
             starts=[c['id'] for c in old['full_active']['assessment']],
             treatment='Take no new actions from memory and introduce no new candidates. Stock search still runs at every '
                       'scheduled replan. Once stock selects a nominally legal two-vote plan, continue its exact original '
                       'joint targets through the rounded-up forecasted contact clock inclusive, bounded by the already '
                       'screened 21 controls. Only another selected two-vote plan, visible outbound vy > .9, '
                       'or expiry releases it. A weak pick or empty/preparation search may '
                       'therefore be overruled. No forced replacement, extra search, tracker change or hidden input.',
             assay='Both complete TT381 eight-game measured decks, with exactly the stock seeds, live powered far law, '
                   'unmodified actuator rails and frozen, identical six-game near bank. Reuse sealed TT381 stock tapes. '
                   'Record all issued changed and identical games, real misses, far-answer failures, and exact scored '
                   'same-arrival gains or losses separately from altered reply trajectories. Reused evaluation, not fresh.',
             decision='Do not promote or tune this pilot without a same-arrival legal return with a powered answer, no '
                      'same-arrival lost paid return, a positive complete paired total without its largest pair effect, '
                      'and a mixed median no worse than stock. Report both laws separately regardless.')
    ROOT.mkdir(exist_ok=True, parents=True)
    if PLAN.exists():
        if _read(PLAN) != d:
            raise ValueError('TT384 assigned stock inputs or treatment changed')
    else:
        _write(PLAN, d)
    return old


def run(role):
    d = seal()['full_active']
    sub = t.ROOT / 'active-plan.json'
    dest = tape(role)
    select = t.draw if role == 'mixed' else t.unaltered
    orig = MP.play

    def shots(f):
        if Path(f) != G.FEEDS:
            raise ValueError('Changed measured opening source')
        return {int(k): v for k, v in d['shots'].items()}

    def play(*args, **kwargs):
        arena, card, actor = args[0], args[7], args[10]
        lease = Lease(actor, *args[3:6])
        with patch.object(actor, 'step', lease):
            r = orig(*args, **kwargs)
        req = r['placements']['requested']
        invitations = [dict(leg=q['leg'], mode=select(card, q['leg'])) for q in req]
        for q, tag in zip(req, invitations, strict=True):
            if q['portfolio'] != t.portfolio(card, q['leg'], tag['mode']):
                raise ValueError('Changed random powered route law')
        for event in lease.records:
            wire = np.asarray(r['actions'][event['tick']], dtype='<f8').tobytes()
            if wire != np.asarray(event['preserved_u'], dtype='<f8').tobytes():
                raise ValueError('A local lease was not the actual issued command')
        r['tt384'] = dict(plan=_hash(PLAN), counts=dict(lease.counts), overrides=lease.records)
        r['tt381'] = dict(role=role, invitations=invitations,
                          upper_search=getattr(arena.partner, 'high_log', []))
        return r

    if dest.exists() and any(r['tt384']['plan'] != _hash(PLAN) for r in _read(dest)['rows']):
        raise ValueError('Only one unchanged treatment may resume')
    with (t.coach(select, Counter()) if role == 'mixed' else nullcontext(),
          patch.object(G, 'checked', lambda: d), patch.object(G, 'FORKS', ()),
          patch.object(G, 'CAP', d['cap']), patch.object(MP, 'measured_launches', shots),
          patch.object(MP, 'play', play), patch.object(G.active, 'Trace', t.Trace),
          t.h.old.base.native.driver.enabled()):
        G.evaluate(role=f'tt384-{role}', plan=sub, path=dest, source=t.SOURCE, draw_count=t.N)
    return t.h.finished(dest, t.N)


def actions(r):
    return np.asarray(r['actions'], dtype='<f8')


def compare(card, a, b):
    aa, bb = actions(a), actions(b)
    n = min(len(aa), len(bb))
    p = np.flatnonzero(np.any(aa[:n].view('<u8') != bb[:n].view('<u8'), axis=1))
    tick = int(p[0]) if len(p) else (n if len(aa) != len(bb) else None)
    overrides = b['tt384']['overrides']
    changed = next((q['tick'] for q in overrides if q['changed']), None)
    if changed != tick:
        raise ValueError('First different physical command is not the logged lease intervention')
    if tick is None and (a['events'] != b['events'] or a['placements'] != b['placements']):
        raise ValueError('Identical motion did not give identical physical point')
    if tick is not None:
        for r in (a, b):
            if not r['events']:
                raise ValueError('Missing physical referee tape')
        cutoff = tick * MP.DT + 1e-9
        if [e for e in a['events'] if e['time'] <= cutoff] != [e for e in b['events'] if e['time'] <= cutoff]:
            raise ValueError('Physical tape diverged before the first changed command')
    old, new = ([dict(x, arrival=t.h.arrival(r['events'], x)) for x in r['placements']['delivered']]
                for r in (a, b))
    exact = []
    for x, y in zip(old, new):
        if x['leg'] != y['leg'] or x['arrival'] != y['arrival']:
            continue
        leg = x['leg']
        exact.append(dict(leg=leg, arrival=x['arrival'], touched=[x['near_contact'] is not None,
                          y['near_contact'] is not None], paid=[bool(x['near_landed']), bool(y['near_landed'])],
                          answered=[bool(x['near_landed'] and any(u['leg'] == leg + 1 for u in old)),
                                    bool(y['near_landed'] and any(u['leg'] == leg + 1 for u in new))]))
    return dict(id=card['id'], score=[a['score']['learner'], b['score']['learner']], first_changed=tick,
                counts=b['tt384']['counts'], exact=exact,
                ends=[a['tt287']['physical_terminal'], b['tt287']['physical_terminal']])


def report():
    d = seal()['full_active']; out = {}
    for role in ROLES:
        fa, fb = tape(role, stock=True), tape(role)
        a, b = (t.h.finished(f, t.N) for f in (fa, fb))
        for doc in (a, b):
            if doc['cards'] != d['assessment'] or doc['carry_sha256'] != _hash(t.SOURCE) or doc['mode'] != 'frozen':
                raise ValueError('Different compared assignment or checkpoint')
        with np.load(G.weights(t.SOURCE)) as bank, np.load(G.weights(fb)) as exit_bank:
            if any(not np.array_equal(bank[k], exit_bank[k]) for k in ('states', 'goals', 'tags')):
                raise ValueError('Different measured motor memory')
        pairs = [compare(c, x, y) for c, x, y in zip(a['cards'], a['rows'], b['rows'], strict=True)]
        delta = [y - x for p in pairs for x, y in [p['score']]]
        counts = Counter()
        for row in pairs:
            counts.update(row['counts'])
        grades = [dict(id=p['id'], **q) for p in pairs for q in p['exact'] if q['paid'][0] != q['paid'][1]]
        out[role] = dict(tapes=[_hash(f) for f in (fa, fb)], pairs=pairs,
                         labels=[summary([ledger(c, r) for c, r in zip(doc['cards'], doc['rows'], strict=True)])
                                 for doc in (a, b)], total_delta=sum(delta),
                         without_largest=sum(delta) - max(delta, key=abs),
                         games_with_action_change=sum(p['first_changed'] is not None for p in pairs),
                         override_counts=counts, same_arrival_outcome_changes=grades)
        print('TT384', role, [p['score'] for p in pairs], counts, grades, flush=True)
    _write(ROOT / 'results.json', dict(protocol=_hash(PLAN), panels=out))
    return out


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=(*ROLES, 'seal', 'report'))
    stage = cli.parse_args().stage
    (seal if stage == 'seal' else report if stage == 'report' else lambda: run(stage))()
