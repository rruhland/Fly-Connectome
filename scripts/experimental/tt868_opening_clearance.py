"""Native validation of the learned clearance alarms on TT850 openings."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt867_clearance_transfer as V
from .tt4_transfer_trial import _read,_write,_hash

X,H,N = V.X,V.H,V.H.N
S,A,O = N.W.S,N.W.A,N.W.O
ROOT = Path('artifacts/tt868_opening_clearance')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(V.ROOT/'summary.json')
    assert s['advance']
    rows = [r for r in s['rows'] if r['first'] and r['expected'] is not None
            and r['expected']<H.H.CUT and r['radius']<.07]
    assert len(rows)==4
    files = [Path(v.__file__) for v in (V,H,N,N.W,X,X.M,S,A,O,N.W.V.N)]
    files += [Path(__file__),V.PLAN,V.ROOT/'summary.json',H.PLAN,N.PLAN,X.PLAN]
    files += [X.path(r['n'],r['i'],'trio') for r in rows]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        rows=rows,method='All four TT867 learned opening alerts. Unchanged TT835 '
        '12 cm lift and reverse against TT850 actual movement on native '
        'physics from +10. TT836 fit from TT830 fixed, no further training. '
        'Reissue every proposal with matching arrival. Diagnostic only.',
        gate='Require both faults rescued and both legal controls preserved, '
        'more legal than reverse to pursue this as opening protection. '
        'Otherwise do not extend to more game states on this signal alone.'))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    S.C.worker([4])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    rows = []
    t0 = process_time()
    with X.J.context(),patch.object(S.M.C.core,'draw',A.DRAW):
        m = X.M.Motor()
        for r in p['rows']:
            with S.C.NEAR.local.partner.enabled([]):
                q = _read(X.path(r['n'],r['i'],'trio'))['points'][r['j']]
                a.launch(q['shot'],card=q['card'])
                a.partner.reset(seed=q['card']['seed'])
                w = q['windows'][0]
                for u in q['actions'][:w['t']+10]:
                    end,cap,_ = O.advance(a,u)
                    assert not end and not cap
                assert a.joints.tolist()==w['ticks'][10]['q']
                m.policy.read(0,w['ticks'][0]['x'])
                b = N.branch(m,q,0)
                assert b['first'] and b['radius']==r['radius'] and b['net']==r['base']
                rows.append(dict(assignment=r['assignment'],first=True,branch=b,
                    legal=[v['legal'] for v in b['results']],net=[v['net'] for v in b['results']]))
                print(r['assignment'],rows[-1]['legal'],rows[-1]['net'],flush=True)
    stats = N.stats(rows)
    ok = stats['legal'][1]==4 and stats['legal'][2]<4
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=stats,cpu=process_time()-t0,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
