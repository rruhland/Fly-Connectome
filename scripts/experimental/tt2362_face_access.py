"""Screen low face opportunities along each actual incoming TT2260 path."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2361_gap_audit as U, tt2242_late_window as L
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2362_face_access')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'windows.npz'
T,S = U.T,U.S


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (L,L.S,L.B.H,L.B.H.native,U)]
    files += [Path(__file__),L.PLAN,U.ROOT/'summary.json',L.S.body.MODEL]
    _write(PLAN,dict(pins={**_read(U.ROOT/'summary.json')['pins'],**S.W.T.G.B.A.pins(files)},
        method='On TT2361 input ids, run the TT2242 screen from actual table '
        'separation. Use measured onset joint positions for travel and roll. '
        'Test the latest time at geometry, travel, drive, ramp and away from '
        'stops. Compare actual same-shot contact access from TT2361. No '
        'geometry hit or speed estimate counts as a native award. No teacher '
        'state enters the direct learner.'))


def path(flight,r,p,w):
    delivery = p['placements']['delivered'][r['leg']]
    e = next(e for e in p['events'] if e['time']>=delivery['near_bounce']['time']
             and e.get('collider')=='table' and e['kind']=='separation')
    v = flight.path(*(e[k] for k in ('ball','velocity','spin')),1,bounced=True,horizon=.65)
    v[:,0] += e['time']-w['t']/60
    return v[(v[:,0]>=0.)&(v[:,2]>=-1.82)]


def run(slot):
    design()
    a,m,_ = S.L.setup(int(slot))
    arm = L.S.body.Arm()
    bank = L.S.sample(arm,*m.limits[1:,:5])
    tree = L.cKDTree(bank[1])
    flight = L.B.H.native.NativeBallFlight(a)
    data = []
    for group,_,r,p,w in T.C.D.B.V.records():
        if group!='practice':
            break
        trace = np.r_[np.zeros(6),w['ticks'][0]['q'][:5]][None]
        v = path(flight,r,p,w)
        hits = L.positions(v,bank,tree,arm,trace,m.limits)
        result = L.screen(hits,trace,m.limits,arm)
        data.append(dict(result=result,prefix=r['prefix'],q=trace[0,6:],samples=len(hits)))
        print(len(data)-1,len(hits),np.round(result[:,0]*60,2),flush=True)
    np.savez_compressed(DATA,limits=m.limits,**{k:np.stack([r[k] for r in data]) for k in data[0]})


def report():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    rows = _read(U.ROOT/'summary.json')['rows']
    obs = T.public()
    with np.load(DATA) as f:
        result = f['result']
        assert f['prefix'].tolist()==[o['prefix'] for o in obs]
        q,limits = f['q'],f['limits']
    have = np.isfinite(result[:,:,0])
    assert have.shape==(14,5) and np.all(have[:,:-1]>=have[:,1:])
    ok = have[:,3]
    v = result[ok,3]
    assert np.all(v[:,-1]>=v[:,-2]) and np.all(v[:,18]<=.065)
    assert np.all(abs(v[:,7:12]-q[ok])<=L.S.SPEED*v[:,:1])
    assert np.all(limits[1,:5]<=v[:,7:12]) and np.all(limits[2,:5]>=v[:,7:12])
    for i,r in enumerate(rows):
        r['window'] = [float(t*60-r['rise']) if np.isfinite(t) else None for t in result[i,:,0]]
    stats = {}
    for k,flag in [('covered',True),('gap',False)]:
        ids = [r['i'] for r in rows if r['covered']==flag]
        stats[k] = dict(zip(L.FIELDS,have[ids].sum(0).tolist()))
    return dict(plan=_hash(PLAN),data=_hash(DATA),rows=rows,stats=stats)


if __name__=='__main__':
    run(sys.argv[1])
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'])
