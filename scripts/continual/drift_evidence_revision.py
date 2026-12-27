"""CL1695 follow-up. Offline ceilings only. Never select an action in play."""
import gzip
import json
from pathlib import Path
from time import process_time

from .drift_evidence_score import AXES, ROOT, PANELS, digest

LOCK = '1dff3170397896a5eb81d4925415146a04f5609c103191d743202901fe0739ec'
SIGNALS = ('any', 'all', 'fall', 'raw', 'stable', 'independent', 'stableIndependent')


def revision_time(row, grade):
    start = next(m['gate']['read'] for m in row['detections'] if m['gate']['verified'])
    trace = row['trace'][16:16+grade['stop']]
    j = next((j for j,r in enumerate(trace) if r['choice'] and r['effect']['n']==1
              and r['effect']['request'] and r['effect']['ratio'] is not None), len(trace))
    assert j == grade['start']
    if j == len(trace):
        return None
    return 1000*(trace[j]['obs']['now']-start)


def available(cue, when):
    if not cue or when is None or cue['read'] > when+1.e-6:
        return None
    return dict(lead=when-cue['read'], fall=cue['forecasts']['fall'],
                raw=cue['forecasts']['raw'], stable=cue['stable'],
                tolerance=.10*abs(cue['forecasts']['fall'])/cue['width'])


def partition(signal, cue, i):
    if signal == 'any':
        return i
    if signal == 'all':
        return 0
    if not cue or (signal in ('stable','stableIndependent') and not cue['stable']):
        return None
    if signal in ('stableIndependent','independent'):
        return i
    v = cue['raw' if signal == 'raw' else 'fall']
    return None if v == 0. else (1 if v>0. else -1)


def bound(outcomes, groups):
    packs = {}
    for r,k in zip(outcomes, groups, strict=True):
        packs.setdefault(k,[]).append(r)
    total = nominal = 0
    gains = []
    for key, rows in packs.items():
        indices = range(1 if key is None else len(rows[0]['floor']))
        allowed = [j for j in indices if all(r[k][j] >= r[k][0] for r in rows for k in ('floor','n'))]
        def score(j):
            return tuple(sum(r[k][j] for r in rows) for k in ('floor','n'))
        j = max(allowed,key=score)
        robust, normal = score(j)
        total += robust
        nominal += normal
        gains.extend(r['seed'] for r in rows if r['floor'][j] > r['floor'][0])
    return dict(robust=total, nominal=nominal, robustGains=gains)


def main():
    plan = ROOT/'REVISION.md'
    assert digest(plan.read_bytes())==LOCK
    path = ROOT/'results.json'
    data = json.loads(path.read_bytes())
    pins = data['pins']
    axes = json.loads(AXES.read_bytes())['rows']
    access = AXES.parent/'results.json'
    grades = json.loads(access.read_bytes())['rows']['revision']
    films = []
    for g in range(4):
        f = ROOT.parent/f"{PANELS['signed']}{g}.json.gz"
        films.extend(json.loads(gzip.decompress(f.read_bytes()))[:-1])
    files = [path, Path(__file__), plan, access]
    pins.update({str(f.resolve().relative_to(Path.cwd())):digest(f.read_bytes()) for f in files})
    assert all(digest(Path(f).read_bytes())==v for f,v in pins.items() if ':' not in f)
    rows, outcomes = [], []
    for r,a,h,z in zip(data['rows']['signed'], axes, grades, films, strict=True):
        assert r['id']==a['seed']==h['seed']==z['seed']
        when = revision_time(z,h)
        rows.append(dict(id=r['id'], revision=when, one=available(r['one'],when),
                         two=available(r['two'],when)))
        outcomes.append(dict(seed=r['id'], **a['revision']))
    counts, limits = {}, {}
    for stage in ('one','two'):
        seen = [r[stage] for r in rows if r[stage]]
        counts[stage] = dict(seen=len(seen),stable=sum(c['stable'] for c in seen))
        limits[stage] = {k: bound(outcomes,[partition(k,r[stage],r['id']) for r in rows]) for k in SIGNALS}
    flips = [r['id'] for r in rows if r['one'] and r['two'] and r['one']['fall']*r['two']['fall']<0]
    base = bound(outcomes,[None]*len(outcomes))
    result = dict(rows=rows, counts=counts, flips=flips, base=base, limits=limits, pins=pins, cpu=process_time())
    print(counts,flips,base,limits)
    with (ROOT/'revision.json').open('x') as f:
        json.dump(result,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
