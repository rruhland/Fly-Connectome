"""Separate directional and magnitude errors after measured interior strikes."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1820_rapid_failures as A, tt253_native_bounce as N, tt1780_depth_cuts as C
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1825_departure_limits')
PLAN = ROOT/'protocol.json'
ANGLE = [0,-4,4,-8,8,-12,12]
GAIN = [0,.25,.50,.75,1.,1.25,1.5]


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(A.__file__),Path(N.__file__),Path(N.__file__).with_suffix('.cpp'),
             A.ROOT/'summary.json',A.Q.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        angle=ANGLE,gain=GAIN,method='For TT1820 interior contacts, hold departure '
        'location and spin fixed. Adjust elevation of the ball velocity impulse '
        'holding its yaw and size or increase its size along the original direction '
        'or both. Rotate court 180 degrees to use TT253 native no-net bounce kernel. '
        'Check unchanged awards against real receipts, separate unmatched. '
        'Focus on own-half losses identified in TT1820. Diagnostic sensitivity '
        'only. No claims of feasible movements or scoring improvement.'))


def velocities(incoming,out):
    change = np.array(out)-incoming
    unit = change/np.linalg.norm(change)
    horizontal = np.hypot(*unit[:2])
    slope = np.arctan2(unit[2],horizontal)
    angle = slope+np.deg2rad(ANGLE)
    direction = np.column_stack((np.cos(angle)[:,None]*unit[:2]/horizontal,np.sin(angle)))
    return incoming+direction[:,None,:]*(np.linalg.norm(change)+np.array(GAIN))[:,None]


def table(rows):
    matched = [r for r in rows if r['paid']==r['trial'][0][0]]
    y = np.array([r['trial'] for r in matched],bool)
    return dict(n=len(rows),matched=len(y),pitch=int(y[:,:,0].any(1).sum()),
                speed=int(y[:,0].any(1).sum()),either=int((y[:,:,0].any(1)|y[:,0].any(1)).sum()),
                joint=int(y.any((1,2)).sum()),totals=y.sum(0).tolist())


def run(slot):
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    P = C.Z.P
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    turn = np.array([-1.,-1.,1.])
    records = {r['prefix']:r for r in _read(A.ROOT/'summary.json')['rows'] if r['contact']=='inside'}
    rows = []
    with P.T.course(a),C.D.PANELS['tt1366'].enabled(a),P.S.C.NEAR.local.partner.enabled([]):
        for panel,i,f in _read(A.Q.PLAN)['sources']:
            for p in _read(Path(f))['points']:
                for r in A.Q.B.point_rows(p,i,str(panel)):
                    v = records.get(r['prefix'])
                    if v is None:
                        continue
                    h = p['placements']['delivered'][r['leg']]['near_contact']
                    s = next(e for e in p['events'] if e['time']>=h['time'] and e.get('collider')=='learner_racket')
                    vs = velocities(np.array(v['incoming']),v['exit'])
                    np.testing.assert_allclose(vs[0,0],v['exit'],atol=1.e-12)
                    def valid(u):
                        raw = (turn*s['ball'],turn*u,turn*s['spin'])
                        return N.bounce(a.partner.flight,raw,half_width=a.table_half_width,
                                        half_length=a.table_half_length) is not None
                    y = [[valid(u) for u in group] for group in vs]
                    rows.append(dict(prefix=r['prefix'],launch=r['launch'],paid=v['paid'],
                                terminal=v['terminal'],trial=y))
    assert len(rows)==len(records)
    stats = {label:table(part) for label,part in (
        ('win',[r for r in rows if r['paid']]),
        ('short',[r for r in rows if r['terminal']=='own_half']),
        ('other',[r for r in rows if not r['paid'] and r['terminal']!='own_half']))}
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,rows=rows))
    print(stats)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
