"""Localize avoidable risk on three full fixed-drive rosters without choosing any new thresholds."""
from pathlib import Path
import sys
from collections import Counter
from statistics import median
import numpy as np
from . import tt733_clock_games as G
from .tt4_transfer_trial import _read,_write,_hash

K,M,C = G.K,G.M,G.C
ROOT = Path('artifacts/tt734_failure_budget')
PLAN = ROOT/'protocol.json'
PANELS = (M.ROOT,K.V.ROOT,C.ROOT)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__),Path(M.__file__),K.V.ROOT/'risk.json',K.ROOT/'summary.json']
    for root in PANELS:
        f = root/'summary.json'
        files.append(f)
        for i,h in enumerate(_read(f)['results']['drive']['files']):
            p = root/f'drive-{i:02}.json.gz'
            assert _hash(p)==h
            files.append(p)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Reconstruct TT710 public risk flags on the three TT708 drive rosters. Mutually '
        'exclusive long (>8.5), predicted rim (>=60 mm), other TT710 outside, and ordinary. '
        'Check rim including long separately. Report openings vs later receipts. All game scores, '
        'timing audit and first two panels already seen. This is a descriptive budget estimate. '
        'Estimate reductions for a constant per-receipt hazard model only. Compare the first '
        'three receipts to later and measure the hindsight union of the three distinct TT731 '
        'opening policies ignoring reset, which uses the same first decision as frozen.',
        gate='Focus next on unified practice if TT710 outside still locates >=80% of fixed drive '
        'faults within <=35% of TT731 offers and the hindsight opening-policy union median <30. '
        'Otherwise re-examine hazard structure. No prescription of privileged evaluation labels.'))


def flags(x):
    radius,width,_,_,t = M.SCALE*np.array(x)
    rim = radius>=.06
    outside = rim or abs(width)>.2 or t<5 or t>8
    group = 'long' if t>8.5 else 'rim_other' if rim else 'outside_other' if outside else 'inside'
    return group,bool(rim),bool(outside)


def stats(rows):
    n = len(rows)
    f = sum(a['failure'] for a in rows)
    return dict(n=n,faults=f,first=sum(a['first'] for a in rows),zeros=sum(a['first'] and a['failure'] for a in rows))


def study(root,model):
    rows = []
    for i in range(24):
        s = _read(root/f'drive-{i:02}.json.gz')
        count = 0
        for p in s['points']:
            for w,c in zip(p['windows'],p['credit'],strict=True):
                assert w['t']==c['onset']
                k,drive = model.read(*(np.array(w[a]) for a in ('x','q','prev','ref')))
                assert drive.tolist()==w['drive']
                if 'context' in c['eligibility']:
                    np.testing.assert_array_equal(k,c['eligibility']['context'])
                g,r,o = flags(k)
                rows.append(dict(group=g,rim=r,outside=o,first=count==0,early=count<3,failure=not c['legal']))
                count += 1
        assert count==s['returns']+1 and s['complete']
    return rows


def summary(rows):
    out = {k:stats([r for r in rows if r['group']==k]) for k in ('long','rim_other','outside_other','inside')}
    out.update({k:stats([r for r in rows if r[k]]) for k in ('rim','outside','first','early')})
    out['later'] = stats([r for r in rows if not r['early']])
    out['all'] = stats(rows)
    return out


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    with np.load(M.BANK) as data:
        model = M.Model(data)
    panels = [study(r,model) for r in PANELS]
    by = [summary(rows) for rows in panels]
    prior = _read(K.V.ROOT/'risk.json')['panels']
    for r,group in zip(PANELS[:2],by[:2],strict=True):
        for k in ('rim','outside','all'):
            old = prior[r.name]['groups'][k]
            assert old==dict(n=group[k]['n'],faults=group[k]['faults'],openings=group[k]['first'],zeros=group[k]['zeros'])
    z = _read(C.ROOT/'summary.json')['results']
    best = np.max([z[k]['scores'] for k in ('drive','carry','frozen')],axis=0).tolist()
    group = by[-1]['outside']
    total = summary(sum(panels,[]))
    target = 1.-.5**(1./30.)
    reduction = 1.-target*total['all']['n']/total['all']['faults']
    out = dict(panels=by,combined=total,hindsight=best,median=median(best),hazard_target=target,
               reduction=reduction,focus=group['n']<=.35*by[-1]['all']['n'] and group['faults']>=.8*24 and median(best)<30)
    print(by[-1],total,median(best),out['focus'])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=out))


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()
