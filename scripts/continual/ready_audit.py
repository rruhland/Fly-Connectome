"""CL804. Fixed-history recovery and hold accounting. No simulator imports."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import ceil, dist, floor, isclose
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter, process_time

ROOT = Path('artifacts/cl804_ready_audit')
PIN = '2d35bab87867ad124d1b07f486fda19aac1c510e'
PANELS = ('cl803_ready_replication', 'cl802_learned_ready')
ROLES = ('reset', 'online', 'frozen')
AXES = ('pan', 'shoulder', 'elbow', 'wrist', 'roll')
TICK = 360/4096


def peak(x):
    return max(map(abs, x))


def ready(q, bound=.35):
    return len(q) >= 5 and all(peak(r) < bound for r in q[-5:])


def return_steps(target):
    """Minimum parallel writes to reach the exact reference, ignoring mechanics."""
    return ceil(peak(target)/(2*TICK))


def reversals(q):
    n = 0
    for axis in zip(*q):
        signs = [b > a for a, b in zip(axis, axis[1:]) if 30*abs(b-a) > 3]
        n += sum(a != b for a, b in zip(signs, signs[1:]))
    return n


def verify_unwind(row, steps):
    """Check the final no-request pitch receipts, including JS half-up rounding."""
    if not steps:
        return
    tr = row['trace']
    stop = next(i for i, t in enumerate(tr) if t['stopped'])
    for i in range(stop-steps, stop):
        assert tr[i]['readout'] is None
        for k in (1, 2, 3):
            origin = row['prefix']['origin'][k]
            old = (tr[i-1]['issued'][k]-origin)/TICK
            requested = floor(.75*old+.5)
            limited = max(old-8, min(old+8, requested))
            assert tr[i]['issued'][k] == origin+limited*TICK


def measure(row):
    tr = row['trace']
    assert [t['i'] for t in tr] == list(range(-15, 60))
    origin = row['prefix']['origin']
    def relative(field):
        return [[x-y for x, y in zip(t[field], origin, strict=True)] for t in tr]
    q, u = relative('measured'), relative('issued')
    start = next((j for j, t in enumerate(tr) if t['started']), None)
    stop = next((j for j, t in enumerate(tr) if t['stopped']), None)
    end = row['end'] or 'open'
    follow = None if stop is None else len(q)-1-stop
    path = [dist(a, b) for a, b in zip(q, q[1:])]
    hits = row['contacts']
    out = dict(seed=row['seed'], offer=row['offer'], end=end, terminal=end != 'open',
               active=sum(h['speed'] > .05 and h['rise'] >= .045 for h in hits),
               last_hit=hits[-1]['time'] if hits else None, started=start is not None,
               expired=stop is not None, follow=follow, enough=follow is not None and follow >= 6,
               ready=ready(q), loose=ready(q, 1.5), original=ready([t['measured'] for t in tr]),
               max5=max(map(peak, q[-5:])), last4_path=sum(path[-4:]),
               final_target=u[-1], final_position=q[-1], target_error=peak(u[-1]),
               local_steps=return_steps(u[-1]), original_steps=return_steps(tr[-1]['issued']))
    if start is not None:
        ids = range(start, min(len(path), stop if stop is not None else len(path)))
        holds = [j for j in ids if u[j] == u[j-1]]
        out.update(before_path=sum(path[j] for j in ids), holds=len(holds),
                   held_path=sum(path[j] for j in holds))
    if stop is not None:
        assert start is not None and stop > start
        assert all(t['stopped'] and t['issued'] == tr[stop-1]['issued'] for t in tr[stop:])
        last = next((j for j in reversed(range(start, stop)) if tr[j]['readout']), None)
        out.update(stop_i=tr[stop]['i'], held_ready=peak(u[-1]) < .35,
                   axes=[k for k, x in zip(AXES, u[-1], strict=True) if abs(x) >= .35],
                   idle_reads=None if last is None else stop-last-1,
                   after_path=sum(path[stop:]), after_reversals=reversals(q[stop:]),
                   toward=peak(q[stop])-peak(q[-1]), at_expiry=peak(q[stop]),
                   at200=ready(q[stop:stop+7]) if follow >= 6 else None,
                   path200=sum(path[stop:stop+6]) if follow >= 6 else None)
    return out


def summarize(rows):
    def count(k):
        return sum(bool(r.get(k)) for r in rows)
    def med(k):
        x = [r[k] for r in rows if r.get(k) is not None]
        return median(x) if x else None
    fields = ('last_hit', 'max5', 'last4_path', 'local_steps', 'original_steps', 'before_path',
              'holds', 'held_path', 'after_path', 'after_reversals', 'toward', 'at_expiry',
              'follow', 'idle_reads', 'path200', 'target_error')
    return dict(n=len(rows), ready=count('ready'), loose=count('loose'), original=count('original'),
                expired=count('expired'), enough=count('enough'), at200=count('at200'),
                held_ready=count('held_ready'), toward=sum(r.get('toward', 0) > 1.e-8 for r in rows),
                any_reversal=sum(r.get('after_reversals', 0) > 0 for r in rows),
                zero_idle=sum(r.get('idle_reads') == 0 for r in rows),
                unwind_checks=sum(r.get('idle_reads') or 0 for r in rows),
                quiet_far=sum(not r['ready'] and r['last4_path'] < .01 for r in rows),
                before_held_total=sum(r.get('held_path', 0.) for r in rows),
                local_max=max((r['local_steps'] for r in rows), default=None),
                original_max=max((r['original_steps'] for r in rows), default=None),
                local_budget=sum(r['local_steps'] + 16 <= 30 for r in rows),
                original_budget=sum(r['original_steps'] + 16 <= 30 for r in rows),
                axes=dict(Counter(k for r in rows for k in r.get('axes', []))),
                median={k: med(k) for k in fields})


def breakdown(rows):
    subsets = dict(all=rows, ended=[r for r in rows if r['terminal']],
                   expired=[r for r in rows if r['expired']],
                   short=[r for r in rows if r['expired'] and not r['enough']],
                   enough=[r for r in rows if r['enough']],
                   unresolved=[r for r in rows if r['started'] and not r['expired']],
                   missed=[r for r in rows if not r['started']])
    for k in ('edge', 'settled', 'open'):
        subsets[k] = [r for r in rows if r['end'] == k]
    return {k: summarize(g) for k, g in subsets.items()}


def compare(rows):
    pairs = list(zip(rows['reset'], rows['online'], strict=True))
    assert all(a['seed'] == b['seed'] for a, b in pairs)
    def changes(g, flag):
        return dict(n=len(g), reset=sum(a[flag] for a, b in g), online=sum(b[flag] for a, b in g),
                    gained=[b['seed'] for a, b in g if not a[flag] and b[flag]],
                    displaced=[b['seed'] for a, b in g if a[flag] and not b[flag]])
    data = dict(all=changes(pairs, 'ready'))
    for key in ('terminal', 'expired', 'enough'):
        for n in range(3):
            group = [(a, b) for a, b in pairs if a[key]+b[key] == n]
            data[f'{key}_{n}'] = changes(group, 'ready')
            if n == 2 and key == 'enough':
                data['matched_200ms'] = changes(group, 'at200')
            if n == 2 and key == 'expired':
                data['matched_limiting'] = changes(group, 'held_ready')
    for k in ('edge', 'settled', 'open'):
        data[k] = changes([(a, b) for a, b in pairs if a['end'] == b['end'] == k], 'ready')
    transitions = Counter((a['end'], b['end']) for a, b in pairs)
    data['end_transitions'] = {a+'_'+b: n for (a,b), n in transitions.items()}
    return data


def panel(name):
    root = Path('artifacts')/name
    report = json.loads(subprocess.check_output(['git', 'show', f'{PIN}:{root}/results.json']))
    rows = {k: [] for k in ROLES}
    hashes = {}
    for group in range(4):
        for role in ROLES:
            path = root/f'{role}-{group}.json.gz'
            raw = path.read_bytes()
            hashes[str(path)] = sha256(raw).hexdigest()
            if hashes[str(path)] != report['hashes'][str(path)]:
                raise ValueError(f'Input changed: {path}')
            data = json.loads(gzip.decompress(raw))
            if role == 'reset':
                baseline = data
            assert data[0]['trace'] == baseline[0]['trace']
            assert sum(r['level'] is None for r in data) == 1
            for r, ref in zip(data, baseline, strict=True):
                assert r['seed'] == ref['seed'] and r['role'] == role
                if r['level'] is None:
                    assert r['memory'] == r['after']
                    assert all(not t['started'] and t['issued'] == r['prefix']['origin'] for t in r['trace'])
                    continue
                if r['offer'] == 0:
                    continue
                a = measure(r)
                verify_unwind(r, a.get('idle_reads'))
                check = next(v for v in report['groups'][role] if v['seed'] == a['seed'])
                assert a['ready'] == check['ready'] and a['expired'] == (check['stopped'] is not None)
                if a['expired']:
                    assert isclose(a['after_path'], check['travel'], abs_tol=1.e-9)
                rows[role].append(a)
    scores = {role: breakdown(g) for role, g in rows.items()}
    for role, s in scores.items():
        original = report['later']['scores'][role]
        assert s['all']['n'] == 24 and s['all']['ready'] == original['near_end']
        assert s['ended']['ready'] == original['terminal_ready']
    return dict(hashes=hashes, scores=scores, changes=compare(rows), rows=rows)


def audit():
    return dict(pin=PIN, panels={name: panel(name) for name in PANELS})


if __name__ == '__main__':
    start, wall = process_time(), perf_counter()
    data = audit()
    (ROOT/'results.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    print('CPU seconds', process_time()-start, 'wall seconds', perf_counter()-wall)
