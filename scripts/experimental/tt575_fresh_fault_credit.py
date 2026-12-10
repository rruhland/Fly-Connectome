"""Fresh single-stream native test of updating on a current arm fault."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from unittest.mock import patch

import fcntl
import numpy as np

from . import tt562_rehearsal_course as R, tt571_consolidation as C
from . import tt571_online as O, tt571_public_online as P, tt571_retained_online as K
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT = Path('artifacts/tt575_fresh_fault_credit')
PLAN = ROOT / 'protocol.json'
RESULT = ROOT / 'results.json'
RETENTION = ROOT / 'retention-results.json'
ROLES = ('all', 'paid', 'frozen')
UPDATED = ROLES[:2]
N = 24
ALLOCATION_SEED = 5751471
MOTOR_SEED = 5750943


def check():
    p = _read(PLAN)
    if any(_hash(Path(f)) != v for f, v in p['pins'].items()):
        raise ValueError('A sealed fresh experiment source changed')
    return p


def seal():
    if PLAN.exists():
        return check()
    source = C.A.check()
    with P.public_execution():
        O.check()
    with patch.multiple(R, ROOT=ROOT, NEW={'practice': N}, SEED=ALLOCATION_SEED):
        decks, n = R.fresh_decks()
    d = decks['practice']
    ids = [c['id'] for c in d['assessment']] + d['continuation_ids']
    if len(ids) != len(set(ids)) or len(set(d['fingerprints'].values())) != len(ids):
        raise ValueError('Fresh measured starts and continuation reserve must be disjoint')
    earlier = [v for x in source['deck'].values()
               for v in [*x['continuation_ids'], *(c['id'] for c in x['assessment'])]]
    old_ids = [v['id'] for v in source['retention']]
    if set(ids) & set(earlier + old_ids):
        raise ValueError('Fresh measured course overlaps an earlier release')
    earlier_fp = {h for x in source['deck'].values() for h in x['fingerprints'].values()}
    if earlier_fp & set(d['fingerprints'].values()):
        raise ValueError('Fresh measured course overlaps prior physical flights')
    paths = [Path(__file__), Path(R.__file__), Path(C.__file__), Path(O.__file__),
             Path(P.__file__), Path(K.__file__), C.MODEL, C.EXAM, C.A.PLAN, P.PLAN,
             *[C.dest('retention', i, role)
               for i in range(len(old_ids)) for role in ('tt553', 'balanced')]]
    p = dict(schema='tt575-prospective-replication-of-public-current-fault-credit',
             n_registry_files=n, deck=d, allocation_seed=ALLOCATION_SEED,
             motor_seed=MOTOR_SEED, original_retained_labels=old_ids,
             pins={str(f): _hash(f) for f in paths},
             sampling='Fresh chronological roster of 24 unused measured physical releases, allocated '
                      'by deterministic permutation without looking at game outcomes. Compact and '
                      'lateral alternate. Sixteen distinct unplayed carry reserves. The normal '
                      'whole-streak physical referee decides next point, no-feed, and arm loss. '
                      'No reseeding, reordering, resetting state inside a stream, or replacement.',
             intervention='Each arm starts from the literal TT571 balanced motor and value checkpoint. '
                          'The same public optical feature, direct-law choices, eligible random tickets '
                          'and signed motor rails apply to each. All and paid carry updates across full '
                          'chronological streaks. Frozen explores with the same tickets but never '
                          'updates. Physically divergent strokes may cause genuinely different later inputs.',
             credit='TT571 strict-public own legal-award timestamps and official terminal reason/time '
                    'plus actually issued optical windows. All uses every assignable current score; '
                    'paid skips only current legal=0. Both retain the original following-score target on '
                    'legal labels, including following=0. No hidden referee events, contact, physics, '
                    'future measurements or unstored counterfactuals enter either actor or online updater.',
             retention='For each online arm use its literal final actual public weights. No exploration '
                       'or learning on all original 12 TT571 older whole-game assignments. Compare both '
                       'against exactly played unchanged TT553 and balanced pre-course initializer. '
                       'No older output affects the adaptation course.')
    ROOT.mkdir(exist_ok=True)
    _write(PLAN, p)
    print('TT575 sealed', _hash(PLAN), 'fresh', ids[:N], 'carry', ids[N:], 'old', old_ids,
          'registry files', n, flush=True)
    return p


def base():
    return _read(C.MODEL)['groups']['balanced']


class Paid(O.Experience):
    def update(self, feedback):
        super().update([d for d in feedback if d['legal']])


def file(role, i):
    return ROOT / f'{role}-{i:02}.json.gz'


@contextmanager
def exclusive(name):
    with (ROOT / f'.{name}.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def play(role, core):
    p = check()
    model = base()
    cls = Paid if role == 'paid' else O.Experience
    seed = np.random.default_rng(p['motor_seed']).integers(1, 2**30, size=N)
    with exclusive(role):
        C.A.S.C.worker([core])
        state = cls(model).dump()
        # Native referee and continuous streams are untouched. Adapt only the save path,
        # protocol, strict public settlement, and which observed current labels update.
        with patch.multiple(O, PLAN=PLAN, file=lambda _, i: file(role, i),
                            Experience=cls, settle=P.settle):
            for i, ticket in enumerate(seed):
                state = O.stream(p['deck'], i, 'frozen' if role == 'frozen' else 'carried',
                                 model, state, int(ticket))


def measure(z):
    pts = z['points']
    v = [a for q in pts for a in rally_outcomes(q['events'])]
    return dict(score=z['returns'], opening=v[0]['legal'] if v else None,
                powered=sum(a['powered'] for a in v),
                unbroken=max(len(q['counted_times']) for q in pts),
                changed=sum(q['changed'] for q in pts))


def summary(rows):
    a = [q['score'] for q in rows]
    return dict(scores=a, total=sum(a), median=median(a), zeros=a.count(0), best=max(a),
                powered=sum(q['powered'] for q in rows),
                best_unbroken=max(q['unbroken'] for q in rows),
                opening_faults=sum(q['opening'] is False for q in rows),
                no_playable_openings=sum(q['opening'] is None for q in rows))


def compare(rows, challenger, control):
    pairs = [q[challenger]['score'] - q[control]['score'] for q in rows]
    return dict(longer=sum(d > 0 for d in pairs), shorter=sum(d < 0 for d in pairs),
                tied=pairs.count(0), deltas=pairs,
                missed_previously_paid_opening=sum(q[control]['opening'] is True
                                                   and q[challenger]['opening'] is False for q in rows),
                repaired_opening=sum(q[control]['opening'] is False
                                     and q[challenger]['opening'] is True for q in rows))


def report():
    p = check()
    m = base()
    start = O.Experience(m).dump()
    prior = {r: start for r in ROLES}
    deck = p['deck']
    rows = []
    native_initial = []
    for i, card in enumerate(deck['assessment']):
        out = {}
        for r in ROLES:
            f = file(r, i)
            z = _read(f)
            if not z['complete'] or z['start'] != prior[r] or z['protocol'] != _hash(PLAN):
                raise ValueError(f'Incomplete or unsealed chronological history {r}/{i}')
            C.A.S.match.verify_stream(z, deck, i)
            cls = Paid if r == 'paid' else O.Experience
            history = cls(m, z['start'])
            labels = []
            for pt in z['points']:
                xy, ambiguous = P.settle(pt)
                if (xy, ambiguous) != (pt['score_feedback'], pt['ambiguous']):
                    raise ValueError('Public-only score evidence does not reproduce')
                if r != 'frozen':
                    history.update(xy)
                labels.extend(xy)
            if history.dump() != z['current']:
                raise ValueError('Actual point-end state transition does not reproduce')
            prior[r] = z['current']
            if not i:
                first = z['points'][0]
                native_initial.append([first[k] for k in ('actions', 'events', 'placements', 'windows')])
            ws = [w for pt in z['points'] for w in pt['windows']]
            out[r] = dict(**measure(z), sha256=_hash(f), points=len(z['points']),
                          physical_s=sum(pt['physical_s'] for pt in z['points']),
                          cpu_s=sum(pt['point_cpu_s'] for pt in z['points']),
                          explored=sum(w['explore'] for w in ws),
                          eligible=sum(bool(w['available']) for w in ws),
                          choices={k: sum(w['mode'] == k for w in ws) for k in C.A.MODES},
                          labels=len(labels), direct_faults=sum(not d['legal'] for d in labels),
                          paid_with_next_fault=sum(d['legal'] == 1. and d['following'] == 0. for d in labels),
                          updates=z['current']['used'] - z['start']['used'])
        rows.append(dict(index=i, id=card['id'], width=card['exposure'], **out))
    if not all(v == native_initial[0] for v in native_initial[1:]):
        raise ValueError('Matched actors diverged before the first public update')
    totals = {}
    for r in ROLES:
        x = [q[r] for q in rows]
        totals[r] = dict(**summary(x), prefix=[sum(y['score'] for y in x[:i]) for i in (6, 12, 18, 24)],
                         **{k: sum(q[k] for q in x) for k in ('updates', 'direct_faults',
                             'paid_with_next_fault', 'labels', 'explored', 'cpu_s')})
    paired = [dict(challenger=a, control=b, **compare(rows, a, b))
              for a, b in (('all', 'paid'), ('all', 'frozen'), ('paid', 'frozen'))]
    _write(RESULT, dict(protocol=_hash(PLAN), rows=rows, total=totals, first_point_exact=True, paired=paired,
                        final_checkpoint={r: _hash(file(r, N - 1)) for r in ROLES}))
    print('TT575 fresh', totals, paired, flush=True)


def older(role, i):
    return ROOT / f'old-{role}-{i:02}.json.gz'


def endpoint(role, path=None):
    f = file(role, N - 1) if path is None else path
    z = _read(f)
    if not z['complete'] or z['index'] != N - 1 or z['protocol'] != _hash(PLAN):
        raise ValueError(f'Retention requires literal settled chronological endpoint {role}')
    return O.Experience(base(), z['current']), _hash(f)


def retention(role, core):
    p = check()
    old = C.A.check()
    state, name = endpoint(role)
    m = base()
    with exclusive(f'old-{role}'):
        C.A.S.C.worker([core])
        for i, wanted in enumerate(p['original_retained_labels']):
            d, k, release = C.context(old, 'retention', i)
            if release != wanted:
                raise ValueError('Changed old whole-streak assignment')
            dest = older(role, i)
            z = _read(dest) if dest.exists() else dict(role=role, endpoint=name, index=i,
                    protocol=_hash(PLAN), points=[], returns=0, complete=False)
            if z['endpoint'] != name or z['protocol'] != _hash(PLAN):
                raise ValueError('Changed after-course old test endpoint')
            if not z.get('censored'):
                C.A.S.match.verify_stream(z, d, k)
            while not (z['complete'] or z.get('censored')):
                j = len(z['points'])
                c, shot = C.A.S.match.serve(d, k, j)
                q = C.episode(c, shot, j, z['returns'], K.NoProbe(m, state))
                z['points'].append(q)
                if q['reason'] == 'timeout':
                    z['censored'] = True
                    _write(dest, z)
                    break
                z.update(returns=q['closing_count'], complete=q['reason'] == 'arm_fault')
                C.A.S.match.verify_stream(z, d, k)
                _write(dest, z)
            if z.get('censored'):
                raise ValueError('Old physical timeout retained with no imputed score')
            print('TT575 old', role, i, release, z['returns'], flush=True)


def retention_report():
    p = check()
    old = C.A.check()
    names = {r: endpoint(r)[1] for r in UPDATED}
    rows = []
    for i, wanted in enumerate(p['original_retained_labels']):
        d, k, release = C.context(old, 'retention', i)
        out = {}
        for r in (*UPDATED, 'balanced', 'tt553'):
            f = older(r, i) if r in UPDATED else C.dest('retention', i, r)
            z = _read(f)
            if (not z['complete'] or release != wanted
                    or (r in UPDATED and (z['endpoint'] != names[r] or z['protocol'] != _hash(PLAN)))):
                raise ValueError('Older retention did not use settled assigned runs')
            C.A.S.match.verify_stream(z, d, k)
            out[r] = dict(**measure(z), sha256=_hash(f))
        rows.append(dict(index=i, id=wanted, **out))
    totals = {r: summary([v[r] for v in rows]) for r in (*UPDATED, 'balanced', 'tt553')}
    comp = [dict(challenger=a, control=b, **compare(rows, a, b))
            for a in UPDATED for b in ('balanced', 'tt553')]
    _write(RETENTION, dict(protocol=_hash(PLAN), final_checkpoint=names, rows=rows,
                           total=totals, comparisons=comp))
    print('TT575 retention', totals, comp, flush=True)


if __name__ == '__main__':
    a = ArgumentParser(description=__doc__)
    a.add_argument('stage', choices=('seal', 'play', 'report', 'retention', 'retention_report'))
    a.add_argument('--core', type=int, default=3)
    a.add_argument('--role', choices=ROLES, default='all')
    q = a.parse_args()
    if q.stage in ('play', 'retention'):
        if q.stage == 'retention' and q.role not in UPDATED:
            a.error('The frozen arm has no new endpoint')
        globals()[q.stage](q.role, q.core)
    else:
        globals()[q.stage]()
