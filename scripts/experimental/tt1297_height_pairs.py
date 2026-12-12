"""Prospective accuracy test after a table-only switch on the coupled drive."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import tt1295_coupled_shift as A
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1297_height_pairs')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(A.PLAN)
    files = [Path(__file__),Path(A.__file__),A.PLAN,A.ROOT/'wrist.json',
             A.ROOT/'wrist-carry.json.gz',A.ROOT/'wrist-frozen.json.gz']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.pop('seed')
    p.update(seeds=list(range(1297121201,1297121205)),arms=['carry','frozen'],views=['wrist'],cap=420,
        target_m=float(A.W.RISE),method='TT1295 suggested height tracking after seeing '
        'the outcome. Test four unseen release vectors on that same profile, wrist-only. '
        'Reload TT1290 table history, zero previous bounce updates before every release. '
        'Native command reissue, equal seed per pair, same learned model initially. '
        'Primary outcome per pair is mean absolute error in awarded rise relative '
        'to requested .12 m on first min(15, count1, count2) flights. '
        'Count missing pairs as nonimprovement. Require equal first-contact and '
        'first flight before learning. Also report duration and total awards. '
        'Trials within a release are correlated. No survival tiebreak by counts.',
        gate='Seek at least 3/4 pairs with >=10 comparable flights and lower error '
        'online, >=25% lower average of the four paired errors, no loss in '
        'number of full survivals. Small repeat on a single synthetic setting.')
    _write(PLAN,p)


def run(index,slot):
    p = _read(PLAN)
    dest = ROOT/str(index)
    dest.mkdir(exist_ok=True)
    plan = dest/'protocol.json'
    _write(plan,dict(p,seed=p['seeds'][int(index)]))
    with patch.multiple(A,ROOT=dest,PLAN=plan):
        A.run('wrist',slot)


def flights(d):
    events = d['trial']['events']
    b = [e for e in events if e['kind']=='bounce']
    assert len(b)==d['trial']['score']==len(d['proof']['verified'])
    assert d['trial']['motor']['goals_and_force_sha256']==d['proof']['trace']
    return b


def report():
    p = _read(PLAN)
    result = []
    for i,seed in enumerate(p['seeds']):
        dest = ROOT/str(i)
        assert _read(dest/'protocol.json')==dict(p,seed=seed)
        rows = _read(dest/'wrist.json')['rows']
        samples = []
        for arm,r in zip(p['arms'],rows,strict=True):
            f = dest/f'wrist-{arm}.json.gz'
            assert _hash(f)==r['digest']
            d = _read(f)
            assert d['protocol']==_hash(dest/'protocol.json') and d['trial']['seed']==seed
            assert d['before']==_read(A.END)['end']
            samples.append(d)
        a,b = map(flights,samples)
        assert samples[0]['trial']['events'][:2]==samples[1]['trial']['events'][:2]
        n = min(len(a),len(b),15)
        if n:
            assert a[0]==b[0]
        errors = [float(np.mean([abs(e['rise']-p['target_m'])*1000 for e in group[:n]]))
                  if n else None for group in (a,b)]
        result.append(dict(seed=seed,n=n,mae_mm=errors,score=[len(a),len(b)],
            ticks=[s['trial']['ticks'] for s in samples],source=_hash(dest/'wrist.json')))
    usable = [r for r in result if r['n']]
    wins = sum(r['n']>=10 and r['mae_mm'][0]<r['mae_mm'][1] for r in usable)
    avg = np.mean([v['mae_mm'] for v in usable],axis=0).tolist() if usable else None
    survivors = [sum(r['ticks'][i]==p['cap'] for r in result) for i in range(2)]
    passed = wins>=3 and len(usable)==4 and avg[0]<=.75*avg[1] and survivors[0]>=survivors[1]
    print(result,avg,survivors,passed)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),pairs=result,average_mm=avg,
        wins=wins,survivors=survivors,passed=passed))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
