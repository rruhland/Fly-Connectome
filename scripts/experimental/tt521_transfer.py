"""Complete natural-receipt reference-architecture transfer, without case selection."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch
import os

from . import tt516_tilt_trials as T
from . import tt521_native_comparison as development
from . import tt521_shadow_reference as shadow
from . import tt524_snapshot_cache as snapshots
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = development.ROOT / 'natural-transfer'
PLAN = ROOT / 'protocol.json'
DEVELOPMENT = {8657, 3043, 5562, 8618, 12979}


def seal():
    if PLAN.exists():
        return check()
    development.check()
    cases = [c for c in _read(T.RULE)['cases']
             if c['key'].startswith('stock/') and c['id'] not in DEVELOPMENT]
    pins = [Path(__file__), Path(shadow.__file__), Path(T.__file__),
            Path(snapshots.__file__), T.RULE, T.C.CORPUS,
            development.PLAN, development.ROOT / 'native-results.json']
    for c in cases:
        if c['has_cue']:
            pins.append(T.get_case(c))
    p = dict(schema='tt521_complete_remaining_natural_architecture_transfer_v1',
             cases=cases, dose=.04, excluded_development_releases=sorted(DEVELOPMENT),
             pins={str(f): _hash(f) for f in pins}, core=1, niceness=6,
             comparisons=['stock_zero', 'unchanged_coupled_+.04', 'shadow_reference_+.04'],
             scope='All remaining natural TT516 nominated receipts, not chosen by alternative outcome. '
                   'Seven reached original held receipts are distinct from fifteen old primitive-practice receipts. '
                   'None of these releases trained the TT521 reference architecture. One unreached nomination stays in coverage. '
                   'This is architecture transfer on historical draws, not a new-release motor-learning exam.',
             replay='Reconstruct exact actual stock prefix; all three suffixes physically executed. '
                    'Stock and coupled public/actions/events/placements must exactly reproduce the pinned actual TT516 branches. '
                    'Cache is optional verified native prefix reuse, never an actor input.',
             cutoff='Original TT516 240-control suffix bound, stop at natural terminal or settled next own reward. '
                    'Unresolved target is censored, never a miss. Next outcome is downstream continuation, '
                    'because changed target action can change the next incoming ball.',
             fresh_full16_gate='All invoked target outcomes resolved and same incoming verified; at least two '
                    'new shadow legal+answered rescues, at most one paid target loss, positive net target gain, '
                    'and shadow target total at least unchanged coupled target total. No dose, radius or gate fitting. '
                    'Report original-held subset separately. Otherwise leave all sixteen fresh full streaks unopened.',
             full16_if_pass='Use the existing TT516 assessment roster, all sixteen, not score-selected. '
                    'Fixed public receive trigger and +.04; ordinary/coupled/shadow full original continuous points. '
                    'No new readout learning or simulator at deployment.')
    ROOT.mkdir(parents=True, exist_ok=True)
    _write(PLAN, p)
    return p


def check():
    p = _read(PLAN)
    for f, h in p['pins'].items():
        if _hash(Path(f)) != h:
            raise ValueError(f'TT521 transfer pin changed: {f}')
    return p


def paid(b):
    return bool(b['target'] and b['target']['legal'])


def powered(b):
    return bool(b['target'] and b['target']['powered'])


def report(p):
    rows = [_read(ROOT / f"case-{c['index']:02d}.json.gz")['summary']
            for c in p['cases'] if (ROOT / f"case-{c['index']:02d}.json.gz").exists()]
    active = [r for r in rows if 'roles' in r]
    groups = {}
    for name, rs in [('all', active), ('original_held', [r for r in active if r['role'] == 'independent_hold']),
                     ('old_primitive_practice', [r for r in active if r['role'] == 'practice'])]:
        totals = {role: sum(r['roles'][role]['legal'] for r in rs) for role in ('stock', 'coupled', 'shadow')}
        gains = [r['id'] for r in rs if not r['roles']['stock']['legal'] and r['roles']['shadow']['legal']
                 and r['roles']['shadow']['powered']]
        losses = [r['id'] for r in rs if r['roles']['stock']['legal'] and not r['roles']['shadow']['legal']]
        groups[name] = dict(n=len(rs), target_legal=totals, answered_rescue_ids=gains, paid_loss_ids=losses,
            next_legal={role: sum(r['roles'][role]['next_legal'] for r in rs) for role in totals})
    g = groups['all']
    complete = len(rows) == len(p['cases'])
    resolved = all(r['resolved_targets'] and r['same_actual_incoming'] for r in active)
    go = (complete and resolved and len(g['answered_rescue_ids']) >= 2 and len(g['paid_loss_ids']) <= 1
          and g['target_legal']['shadow'] > g['target_legal']['stock']
          and g['target_legal']['shadow'] >= g['target_legal']['coupled'])
    out = dict(protocol_sha256=_hash(PLAN), complete=complete, invoked_targets_resolved=resolved,
               fresh_full16_gate_passed=go, groups=groups, rows=rows,
               native_prefix_cpu_s=sum(r.get('prefix_cpu_s', 0.) for r in rows),
               native_suffix_cpu_s=sum(r.get('suffix_cpu_s', 0.) for r in rows))
    _write(ROOT / 'results.json', out)
    return out


def native():
    p = check()
    os.sched_setaffinity(0, {p['core']})
    os.nice(max(0, p['niceness'] - os.getpriority(os.PRIO_PROCESS, 0)))
    wall, cpu = monotonic(), process_time()
    T.C.worker((p['core'],))
    cache = snapshots.Cache()
    corpus = {w['key']: w for w in _read(T.C.CORPUS)['rows']}
    for c in p['cases']:
        dest = ROOT / f"case-{c['index']:02d}.json.gz"
        if dest.exists():
            continue
        if not c['has_cue']:
            _write(dest, dict(case=c, summary=dict(**c, missing='no_actual_offer_or_public_cue')))
            report(p)
            continue
        w = corpus[c['key']]
        old = _read(T.get_case(c))
        with patch.object(T.M.C.core, 'draw', T.family_law(w)), T.C.NEAR.local.partner.enabled([]):
            before = process_time()
            s = cache.prepare(w, c)
            prefix_cpu = process_time() - before
            branches = {}
            for role, amount in [('stock', 0.), ('coupled', .04), ('shadow', .04)]:
                if role == 'shadow':
                    with patch.object(T.tilt, 'clone', shadow.clone):
                        b = T.branch(w, c, s, amount)
                else:
                    b = T.branch(w, c, s, amount)
                if role != 'shadow':
                    expected = next(a for a in old['branches'] if a['amount'] == amount)
                    if any(digest_json(b[k]) != digest_json(expected[k]) for k in ('public', 'events', 'placements')):
                        raise ValueError(f'Historical actual comparator changed: {c["key"]}/{role}')
                branches[role] = b
                _write(ROOT / f"branch-{c['index']:02d}-{role}.json.gz", dict(case=c, branch=b))
                print('TT521 transfer', c['id'], c['leg'], c['role'], c['kind'], role,
                      b['target'], 'next', b['next_own'], flush=True)
        summary = dict(**c, roles={r: dict(legal=paid(b), powered=powered(b),
            next_legal=bool(b['next_own'] and b['next_own']['legal']),
            next_resolved=bool(b['next_own'] and b['next_own']['reward'] is not None),
            touched=b['touched'], target=b['target']) for r, b in branches.items()},
            same_actual_incoming=all(b['incoming'] is not None and b['incoming'] == b['expected'] for b in branches.values()),
            resolved_targets=all(b['target'] and b['target']['reward'] is not None for b in branches.values()),
            shadow_vs_stock=T.compare(branches['stock'], branches['shadow']),
            coupled_vs_stock=T.compare(branches['stock'], branches['coupled']),
            prefix_cpu_s=prefix_cpu, suffix_cpu_s=sum(b['cpu_s'] for b in branches.values()))
        _write(dest, dict(case=c, summary=summary, branches=branches))
        print('TT521 cumulative', report(p)['groups'], flush=True)
    out = report(p)
    _write(ROOT / 'attempt-clock.json', dict(cpu_s=process_time()-cpu, wall_s=monotonic()-wall,
                                             completed=out['complete']))
    print('TT521 final gate', out['fresh_full16_gate_passed'], out['groups'], flush=True)


if __name__ == '__main__':
    a = ArgumentParser(description=__doc__)
    a.add_argument('stage', choices=('seal', 'native', 'report'))
    args = a.parse_args()
    if args.stage == 'seal':
        p = seal()
        print(_hash(PLAN), [(c['id'], c['leg'], c['kind'], c['role']) for c in p['cases']])
    elif args.stage == 'report':
        print(report(check()))
    else:
        native()
