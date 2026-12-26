"""CL1617. Contrast timing on matched openings without access to a simulator."""
from hashlib import sha256
from itertools import combinations, groupby
from math import dist
from pathlib import Path
from statistics import median
from time import process_time
import gzip
import json

from .recovery_forks import ROOT, SHIFTS


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def first_difference(a, b):
    """Only compare while both public histories continue."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def mask_split(a, b):
    if a is None or b is None:
        return False
    return any(dist(x, y) >= 2. for x, y in zip(a, b, strict=True))


def stamps(row):
    obs = row['obs']
    req = row['requests']
    payouts = [i for i, o in enumerate(obs) if o[0]]
    credit = payouts[1]
    early = req[0]['recovery'] + 4
    first = next((t for t in range(credit, len(obs))
                  if obs[t][1] is not None and obs[t][1][4] < -.85), None)
    return dict(recovery=early, receipt=credit, inward=first,
                cue=req[1]['tick'] if len(req)>1 else None)


def detail(row):
    events = row['events']
    payload = json.dumps(events, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()
    assert sha256(payload).hexdigest() == row['verified']
    paid = [e for e in events if e['kind']=='legal_return']
    assert [e['side'] for e in paid] == [1, -1, 1, -1, 1][:len(paid)]
    far = [e for e in paid if e['side']==-1]
    near = [e for e in events if e['kind']=='contact' and e['side']==1]
    assert len(near) >= 1 and len(far) >= 1
    touched = len(far)==2 and any(e['time']>far[1]['time'] for e in near)
    assert len(paid)<5 or touched
    rival = next((r for r in row['opponent'] if r['leg']==1), None)
    cue = row['requests'][1] if len(row['requests'])>1 else None
    return dict(shift=row['shift'], stamps=stamps(row), seed=row['card']['reply_seed'],
                opponent=rival, delivered=len(far)==2, legal=len(paid)==5, hit=touched,
                bounce=far[1]['location'][:2] if len(far)==2 else None,
                forecast=cue['choice']['f'] if cue else None)


def pair(a, b):
    fa = {r['t']:r for r in a['frames']}
    fb = {r['t']:r for r in b['frames']}
    shared = sorted(fa.keys() & fb.keys())
    rgb = next((t for t in shared if fa[t]['digest']!=fb[t]['digest']), None)
    mask = next((t for t in shared if mask_split(fa[t]['centers'], fb[t]['centers'])), None)
    x = first_difference(a['obs'], b['obs'])
    u = first_difference(a['actions'], b['actions'])
    if u is not None:
        assert x is not None and x <= u
    sa, sb = stamps(a), stamps(b)
    earlier = {k:min(sa[k], sb[k]) if None not in (sa[k], sb[k]) else None for k in sa}
    differing = [] if x is None else [name for name, u1, u2 in zip(
        ('receipt','ball','encoder','reference'), a['obs'][x], b['obs'][x], strict=True)
        if u1 != u2]
    cropped = None if mask is None else fa[mask]['crop'] and fb[mask]['crop']
    return dict(shifts=[a['shift'], b['shift']], earlier=earlier, rgb=rgb, mask=mask,
                first_channels=differing, both_cropped=cropped,
                delayed=None if mask is None else mask+2, player=x, command=u)


def group(rows):
    assert [r['shift'] for r in rows] == list(SHIFTS[:len(rows)])
    assert len({r['card']['id'] for r in rows})==1
    assert len({r['card']['reply_seed'] for r in rows})==len(rows)
    cases = [detail(r) for r in rows]
    pairs = [pair(a, b) for a, b in combinations(rows, 2)]
    def spread(k):
        v = [c[k] for c in cases if c[k] is not None]
        return [max(x)-min(x) for x in zip(*v, strict=True)] if v else None
    won = {c['shift'] for c in cases if c['legal']}
    missed = {c['shift'] for c in cases if c['delivered'] and not c['hit']}
    assert not (won & missed)
    def eligible(p):
        s = set(p['shifts'])
        t = p['earlier']['recovery']
        return bool(won & s and missed & s and (p['player'] is None or p['player']>t))
    return dict(uid=rows[0]['card']['id'], cases=cases, pairs=pairs, eligible=any(map(eligible,pairs)),
                bounce_span=spread('bounce'), forecast_span=spread('forecast'))


def summary(rows):
    groups = [group(list(block)) for _, block in groupby(rows, key=lambda r:r['i'])]
    pairs = [p for g in groups for p in g['pairs']]
    timing = {}
    for deadline in ('recovery', 'receipt', 'inward', 'cue'):
        known = [p for p in pairs if p['earlier'][deadline] is not None]
        timing[deadline] = dict(n=len(known), **{
            k:sum(p[k] is not None and p[k]<=p['earlier'][deadline] for p in known)
            for k in ('rgb', 'mask', 'delayed', 'player', 'command')})
    branches = [c for g in groups for c in g['cases']]
    counts = dict(openings=len(groups), branches=len(branches), pairs=len(pairs),
                  delivered=sum(c['delivered'] for c in branches),
                  no_contact=sum(c['delivered'] and not c['hit'] for c in branches),
                  legal=sum(c['legal'] for c in branches),
                  original_legal=sum(c['legal'] and not c['shift'] for c in branches),
                  fallback=sum(c['opponent']['selected_index'] not in (None, 0)
                               for c in branches if c['opponent'] is not None),
                  mixed=sum(len({c['legal'] for c in g['cases'] if c['delivered']})==2
                            for g in groups))
    def ranges(data):
        values = list(data)
        return [min(values), median(values), max(values)] if values else None
    leads = dict(
        receipt_to_first_input=ranges(p['player']-p['earlier']['receipt']
                                      for p in pairs if p['player'] is not None),
        delayed_mask_to_input=ranges(p['player']-p['delayed'] for p in pairs
                                     if p['player'] is not None and p['delayed'] is not None),
        input_to_command=ranges(p['command']-p['player'] for p in pairs
                                if p['command'] is not None))
    return dict(groups=groups, timing=timing, counts=counts, leads=leads,
                eligible=sum(g['eligible'] for g in groups))


def main():
    source = ROOT/'trials.json.gz'
    with gzip.open(source, 'rt') as f:
        d = json.load(f)
    assert all(digest(k)==v for k,v in d['pins'].items())
    stats = summary(d['rows'])
    files = (Path(__file__), source)
    stats.update(pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files},
                 native_cpu=d['cpu'], score_cpu=process_time())
    path = ROOT/'results.json'
    path.write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
    print(stats['timing'], stats['eligible'])


if __name__ == '__main__':
    main()
