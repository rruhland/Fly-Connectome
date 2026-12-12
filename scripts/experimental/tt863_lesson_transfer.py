"""Do two physically transferred feedback lessons work away from TT850?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt858_feedback_exchange as F
from .tt4_transfer_trial import _read,_write,_hash

S,A,E,T,X = F.S,F.A,F.E,F.T,F.X
L = X.W.L
ROOT = Path('artifacts/tt863_lesson_transfer')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (F,X,X.M,X.M.D,E,T,L,F.N)]
    files += [Path(__file__),F.PLAN,F.ROOT/'summary.json',F.ROOT/'resume.json',T.MODEL,L.PLAN]
    cases = []
    for n,group in enumerate(_read(L.PLAN)['sources']):
        for i,f in enumerate(group):
            files.append(Path(f))
            q = next(p for p in _read(Path(f))['points'] if p['credit'])
            if (q['credit'][0]['eligibility'] or {}).get('action')==1:
                z = L.view(q['windows'][0]['ticks'][10]['x'])[2]
                cases.append(dict(n=n,i=i,f=f,paid=q['credit'][0]['legal'],low=bool(z<L.CUT)))
    assert len(cases)==16
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=cases,method='From 96 TT806 and TT811 development games take all '
        '16 first deliveries that triggered TT754. Includes all three misses. '
        'Test TT858 compensated lessons 1 and 2, both from 3006. TT830 optical '
        'height below 1.01 uses lesson 2, else 1. Determined from successes on '
        'TT850 three faults and ten controls, no overlap with these launches. '
        'Original recorded motion to +10, live feedback for ten commands, '
        'independent native reissue. No current game updates. Historical '
        'failures and prior teacher difficulties known. Compare both constant '
        'choices and the opposite rule, plus baseline.',
        gate='For wider study require >=1 rescue, zero spoils by height choice. '
        'Otherwise stop this two-lesson rule. Report physical oracle separately.'))
    print(len(cases))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    deltas = [v[18:28,:5] for v,_ in E.bank(2)[2][1:3]]
    with np.load(T.MODEL) as f:
        ab = T.F.B.dynamics(f['w'])
    rows = []
    S.C.worker([1])
    S.M.WORLD[0][0].max_steps = 1000000
    t = process_time()
    with X.J.context(),patch.object(S.M.C.core,'draw',A.DRAW),patch.object(F,'MODES',['trace']):
        m = X.M.D.Motor()
        for c in p['cases']:
            with S.C.NEAR.local.partner.enabled([]),patch.object(X,'path',lambda *_:Path(c['f'])):
                r = F.trial(c['n'],c['i'],m,deltas,ab)
            assert r['base']['legal']==c['paid']
            a,b = [v['legal'] for v in r['results']['trace']]
            r.update(low=c['low'],legal=[c['paid'],a,b,b if c['low'] else a,a if c['low'] else b,a or b or c['paid']])
            rows.append(r)
            print(c['n'],c['i'],r['legal'],flush=True)
    f = ROOT/'rows.json.gz'
    _write(f,rows)
    z = np.array([r['legal'] for r in rows],int)
    diff = z-z[:,0:1]
    won,lost = [(diff==s).sum(0).tolist() for s in (1,-1)]
    print(won,lost)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=_hash(f),won=won,lost=lost,
                                   cpu=process_time()-t,advance=won[3]>0 and not lost[3]))


if __name__=='__main__':
    globals()[sys.argv[1]]()
