"""Audit wrist registration changes against matched historical arm states."""
from pathlib import Path
import sys

if __name__=='__main__':
    sys.setrecursionlimit(5000)

from statistics import median
from . import tt2256_wrist_cross as cross
from .tt4_transfer_trial import _read,_write,_hash

A = cross.A
S,G = A.S,A.G
prior = A.scores.prior
SUMMARY = cross.ROOT/'summary.json'


def path(i):
    return cross.ROOT/f'game-{i}.json.gz'


def audit(g,deck):
    opening,_ = prior.audit.audit(g,deck,float('inf'))
    onsets,turns = [],[]
    for pt in g['points']:
        last = 0
        for event in pt['events']:
            if event['kind']!='legal_return' or event['side']!=-1:
                continue
            t = event['step']
            turns.append(t)
            # Evaluation on a fixed pre-contact interval. Never feed the grade back.
            for k in range(max(last,t-6),min(t+5,len(pt['trace']))):
                r = pt['trace'][k]
                x = r['estimates']['retained']
                if x is not None:
                    onsets.append(1000*sum((a-b)**2 for a,b in zip(x[:3],r['evaluation'][:3]))**.5)
            last = t+5
    assert len(turns)==g['returns']+1
    return opening,onsets


def report():
    deck = S.checked()
    assert all(_hash(Path(k))==h for k,h in _read(cross.PLAN)['pins'].items())
    calibration = cross.calibrate()
    assert calibration==_read(cross.ROOT/'fit.json') and calibration['checkpoint']==_read(cross.FIT)
    rows = []
    for i in range(G.N):
        g,b = _read(path(i)),_read(S.path(i))
        assert g['protocol']==_hash(cross.PLAN) and g['fit']==_hash(cross.FIT)
        assert g['index']==b['index']==i
        assert g['before']==b['before']==G.panel.digest_json(S.start(i))
        assert g['hardware']==b['hardware']
        assert g['points'][-1]['reason']=='arm_fault'
        assert all(r['rgb']==pt['rgb'] for r,pt in zip(g['records'],g['points'],strict=True))
        opening,errs = audit(g,deck)
        ref,base = audit(b,deck)
        assert opening==ref
        rows.append(dict(id=deck['assessment'][i]['id'],old=b['returns'],new=g['returns'],
                         source=_hash(path(i)),change=prior.divergence(g,b),
                         commands=sum(len(p['actions']) for p in g['points']),
                         angle=g['evaluation_only_angle_deg'],
                         game_mm=median(errs) if errs else None,
                         prior_game_mm=median(base) if base else None))
    def stats(key):
        v = [r[key] for r in rows]
        return dict(scores=v,total=sum(v),median=median(v),zero=v.count(0))
    a,b = stats('old'),stats('new')
    return dict(script=_hash(Path(__file__)),plan=_hash(cross.PLAN),games=rows,
                commands=sum(r['commands'] for r in rows),old=a,new=b,
                passed=b['median']>a['median'] and b['zero']<a['zero'])


if __name__=='__main__':
    result = report()
    _write(SUMMARY,result)
    print(result)
