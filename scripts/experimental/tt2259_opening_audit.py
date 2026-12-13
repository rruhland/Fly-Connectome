"""Preserve the exact TT2258 subset and report the unmatched start separately."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)

import numpy as np
from . import tt2258_first_reply as study
from .tt4_transfer_trial import _read,_write,_hash

SUMMARY = study.ROOT/'summary.json'


def receive(g):
    pt, = g['points']
    end = next(i for i,e in enumerate(pt['events']) if e['kind']=='legal_return' and e['side']==-1)
    return pt['events'][:end+1]


def result(g):
    if g['returns']:
        return 'legal'
    pt, = g['points']
    touched = any(e['kind']=='contact' and e['side']==1 for e in pt['events'])
    return next(e['reason'] for e in pt['events'] if e['kind']=='point') if touched else 'miss'


def report():
    deck = study.S.checked()
    assert all(_hash(Path(k))==v for k,v in _read(study.PLAN)['pins'].items())
    rows = []
    for i in range(study.G.N):
        g,w = _read(study.path(i)),_read(study.audit.path(i))
        assert g['protocol']==_hash(study.PLAN) and g['before']==w['before']
        assert g['hardware']==w['hardware'] and g['fit']==w['fit']
        a,p = study.audit.prior.audit.audit(g,deck,1)
        b,q = study.audit.prior.audit.audit(w,deck,float('inf'))
        assert p['shot']==q['shot'] and p['card']==q['card']
        diffs = {}
        for e,h in zip(receive(g),receive(w),strict=True):
            assert e.keys()==h.keys()
            for k,v in e.items():
                if v!=h[k]:
                    assert k in ('ball','velocity','spin')
                    diffs[k] = max(diffs.get(k,0.),float(np.max(abs(np.subtract(v,h[k])))))
        assert (a==b)==(not diffs)
        t = receive(g)[-1]['step']
        errors = []
        for k in range(t-6,t+5):
            r,s = p['trace'][k],q['trace'][k]
            x,y = r['estimates']['common134'],s['estimates']['retained']
            if x is not None and y is not None:
                errors.append([np.linalg.norm(np.subtract(u[:3],v['evaluation'][:3]))*1000
                               for u,v in [(x,r),(y,s)]])
        rows.append(dict(id=deck['assessment'][i]['id'],wrist=result(w),hybrid=result(g),
                         exact=a==b,differences=diffs,source=_hash(study.path(i)),
                         ticks=len(errors),median_mm=np.median(errors,axis=0).tolist() if errors else None,
                         commands=len(p['actions'])))
    exact = [r for r in rows if r['exact']]
    saved = sum(r['hybrid']=='legal' and r['wrist']!='legal' for r in exact)
    lost = sum(r['hybrid']!='legal' and r['wrist']=='legal' for r in exact)
    return dict(script=_hash(Path(__file__)),plan=_hash(study.PLAN),games=rows,
                commands=sum(r['commands'] for r in rows),exact=len(exact),saved=saved,
                lost=lost,passed=len(exact)==len(rows) and saved>=3 and lost==0)


if __name__=='__main__':
    s = report()
    _write(SUMMARY,s)
    print([(x['id'],x['wrist'],x['hybrid'],x['median_mm']) for x in s['games']],s['commands'])
