"""Compare memory for paddle centering during two longer wrist-only releases."""
from pathlib import Path
from unittest.mock import patch
from dataclasses import asdict
import sys
import numpy as np
from . import tt1831_wrist_audit as A, tt1842_latest_flight as T
from .tt4_transfer_trial import _read,_write,_hash

W,L = A.W,T.L
ROOT = Path('artifacts/tt1832_wrist_memory')
PLAN = ROOT/'protocol.json'
JOBS = [(1832121201,'D'),(1832121202,'F')]
PROFILES = {key:W.PROFILES[key] for seed,key in JOBS}


def design():
    ROOT.mkdir()
    p = W.check()
    for f in (Path(__file__),Path(T.__file__),Path(A.__file__),A.ROOT/'summary.json',W.PLAN):
        p['pins'][str(f.resolve().relative_to(Path.cwd()))] = _hash(f)
    p.update(arms=['drift','latest'],cap=900,jobs=JOBS,seeds=[a for a,b in JOBS],
             profiles=[b for a,b in JOBS],physics={k:asdict(v) for k,v in PROFILES.items()},
             method='Two new wrist-only releases on D and F after TT1830, the '
             'two settings on which the frozen player failed. Compare TT1840 '
             'with TT1842 dropping tilt memory. Up to 15 s, no prior drop '
             'practice. Measure ten and thirty consecutive awards and mean '
             'absolute y error on shared contacts from 3 through last shared '
             'award. Seek both 30 and lower error on both with carry. Count '
             'survival advantage only if a control actually fails earlier. Also measure hybrid on F.')
    _write(PLAN,p)


def run(slot,i):
    # Both controllers use the same downward request floor. Substitute the
    # latest-flight control in the non-drift arm of the wrist runner.
    with (patch.multiple(W,ROOT=ROOT,PLAN=PLAN,JOBS=JOBS,PROFILES=PROFILES),
          patch.object(W.P.T,'Measured',T.Latest)):
        W.run(slot,i)


def audit():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    rows = []
    for seed,key in JOBS:
        # TT1830 also evaluates hybrid on F, retained as a diagnostic.
        for view in (['wrist','hybrid'] if key=='F' else ['wrist']):
            a,d = A.sample(sys.modules[__name__],p,seed,key,view,'drift',L.Drift)
            b,t = A.sample(sys.modules[__name__],p,seed,key,view,'latest',T.Latest)
            diff = A.compare(a,b)
            assert d['updates'][:1]==t['updates'][:1]
            if diff is not None:
                assert d['updates'][1]['tick']<diff
            n = min(d['count'],t['count'])
            for z,r in ((a,d),(b,t)):
                hits = [e for e in z['trial']['events'] if e['kind']=='contact']
                errors = [abs(e['impact'][1]-e['center'][1]-L.offset()) for e in hits[2:n]]
                r['mae_mm'] = float(1000*np.mean(errors)) if errors else None
            print(key,view,d['count'],t['count'],d['mae_mm'],t['mae_mm'])
            rows.append(dict(seed=seed,key=key,view=view,diff=diff,drift=d,latest=t))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
