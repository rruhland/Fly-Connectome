"""CL960. Replay, check counterfactual prefixes, compare matched releases."""
from pathlib import Path
from statistics import median
from time import process_time
import json

from . import rebound_cross as run
from .rebound_cross import ROOT, ROLES, source, job, trial, prior
from .body_recheck import score


def verify(g):
    with run.experiment():
        return score.verify(g)


def prefix(a, b):
    assert all(a[k] == b[k] for k in ('prefix','sign','angle','seed','estimate','mode','flex','swap','offer'))
    if a['level'] is None:
        assert b['level'] is None and a['trace'] == b['trace']
        return
    assert {a['level'], b['level']} == {.74, .83}
    left, right = a['contacts'][0], b['contacts'][0]
    assert all(left[k] == right[k] for k in ('speed','radius','time','z'))
    for x, y in zip(a['trace'], b['trace'], strict=True):
        if x['i']/30 >= left['time']:
            break
        assert x == y


def loss(low, high, tape):
    if low['gate'] is None:
        return dict(reason='gate')
    for j, ok in enumerate(high['active']):
        if not ok or sum(high['active'][:j]) != j-1 or any(not v for v in low['active'][1:j]):
            continue
        if j >= len(low['active']):
            return dict(hit=j+1, reason=low['end'] or 'cutoff')
        if not low['active'][j]:
            v, rise, radius, t = low['contacts'][j]
            previous = low['contacts'][j-1][3]
            window = [s for s in tape['trace'] if previous <= s['i']/30 < t]
            views = [s for s in window if s['obs']['shaft']]
            reads = [s for s in window if s.get('readout') and s['effect']['n'] == j and not s['effect']['cue']]
            return dict(hit=j+1, reason='down' if v<=0 else 'slow' if v<=50 else 'rise',
                        speed=v, rise=rise, radius=radius, interval=1000*(t-previous),
                        views=len(views), confirmed=len(reads), lead=1000*(t-reads[0]['i']/30) if reads else None)
    return dict(reason='no earlier break')


def grade(groups):
    pairs = []
    for lo, hi in zip(groups['low'], groups['high'], strict=True):
        assert lo['seed'] == hi['seed'] and lo['level']==.74 and hi['level']==.83
        a, b = [sum(x['active']) for x in (lo, hi)]
        pairs.append(dict(seed=lo['seed'], group=lo['group'], flex=lo['flex'], low=a, high=b, delta=b-a))
    net = sum(r['delta'] for r in pairs)
    omit = [net-sum(r['delta'] for r in pairs if r['group']==g) for g in range(4)]
    tools = [sum(r['delta'] for r in pairs if r['flex']==f) for f in (False, True)]
    scores = {k: score.audit.full.summary(rows) for k, rows in groups.items()}
    early = {}
    for k, rows in groups.items():
        records = []
        for i in range(4):
            d = [r['contacts'] for r in rows if r['gate'] is not None and len(r['contacts'])>i]
            intervals = [1000*(v[i+1][3]-v[i][3]) for v in d if len(v)>i+1]
            records.append(dict(n=len(d), speed=median(v[i][0] for v in d), rise=median(v[i][1] for v in d),
                                intervals=len(intervals), next_ms=median(intervals)))
        early[k] = records
    return dict(scores=scores, pairs=pairs, net=net, omit=omit, tools=tools,
                early=early, passed=min(*omit,*tools)>0)


def main():
    start = process_time()
    digest = score.base.digest
    archive = source.ROOT/'results.json'
    files = {Path(__file__), Path(run.__file__), Path(trial.__file__), Path(source.__file__),
             Path(job.__file__), Path(score.__file__), ROOT/'PROTOCOL.md', archive, source.CAL, prior.STATE}
    old = json.loads(archive.read_text())
    assert all(digest(k)==v for k,v in old['pins'].items())
    raw = {}
    for g in range(4):
        a, b = [p/f'part-{g}.json.gz' for p in (source.ROOT, ROOT)]
        files.update((a,b))
        recorded = [r for r in job.sim.play.read(a) if r['role']=='reset']
        for ref, row in zip(recorded, job.sim.play.read(b), strict=True):
            prefix(ref, row)
            if row['level'] is not None:
                raw[row['seed']] = ref if ref['level']==.74 else row
    live, waits, holds, cpu = score.base.collect(ROLES, verify, job.room.ROOMS)
    assert len(live['broad'])==16 and len(waits['broad'])==4
    groups = dict(low=[], high=[])
    for ref, row in zip(old['groups']['reset'], live['broad'], strict=True):
        for r in (ref, row):
            groups['low' if r['level']==.74 else 'high'].append(r)
    assert not any(r['allowed'] or r['wrote'] for r in waits['broad'])
    result = grade(groups)
    for p, lo, hi in zip(result['pairs'], groups['low'], groups['high'], strict=True):
        p['loss'] = loss(lo, hi, raw[p['seed']])
    result.update(groups=groups, waits=waits, holds=holds, cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')
    print(result['scores'], result['omit'], result['tools'], result['early'], result['cpu'])
    print([(r['seed'],r['low'],r['high'],r['loss']['reason']) for r in result['pairs']])


if __name__ == '__main__':
    main()
