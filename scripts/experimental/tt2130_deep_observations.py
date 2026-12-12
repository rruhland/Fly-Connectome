"""How far ahead of a deep interception is the improved optical forecast available?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2107_timed_transfer as U, tt29_partner_fast as native
from .tt4_transfer_trial import _hash,_read,_write

B,L,T,K,W,D = U.B,U.L,U.T,U.K,U.B.W,U.D
ROOT = Path('artifacts/tt2130_deep_observations')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'forecasts.npz'
OFFSETS = [0,4,6,8,10,11,12,13]
N = 31


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(U.__file__),Path(B.__file__),Path(W.V.__file__),
             Path(native.__file__),Path(native.__file__).with_suffix('.cpp'),
             U.P.DATA,U.P.PLAN,B.PLAN,B.C.ROOT/'summary.json',B.Z.ROOT/'summary.json']
    pins = {**_read(B.PLAN)['pins'],**W.T.G.B.A.pins(paths)}
    _write(PLAN,dict(pins=pins,offsets=OFFSETS,
        method='All 49 optically detected deep approaches from TT2104. Measure '
        'position and time at y=-1.53 m with the arm absent, using a native '
        'isolated flight after actual separation as diagnostic reference. '
        'Compare TT1730 first-packet and later camera predictions and a small '
        'linear bias correction trained on 31 prior alerts only. Use no packet '
        'after an actual arm hit. Keep held 12 and six separate. Report '
        'lead relative to the original arm contact and reference line.',
        gate='Look for at least 20 percent lower median combined error versus '
        'corrected onset on 18 with median three full controls of lead to '
        'the virtual plane. Report both groups and 90th percentile.'))


def target(flight,r,p,w):
    d = p['placements']['delivered'][r['leg']]
    after = next(e for e in p['events'] if e['time']>=d['near_bounce']['time']
        and e.get('collider')=='table' and e['kind']=='separation')
    path = flight.path(*(after[k] for k in ('ball','velocity','spin')),1,bounced=True,horizon=.45)
    j = np.searchsorted(-path[:,2],1.53)
    assert 0<j<len(path)
    a,b = path[j-1:j+1]
    v = a+(b-a)*((-1.53-a[2])/(b[2]-a[2]))
    first = d.get('near_contact')
    hit = first['time']*60-w['t'] if first else np.nan
    return np.r_[v[1],v[3],(after['time']+v[0])*60-w['t'],v[4:7],hit]


def estimate(x,j):
    f = W.V.flight(x)
    return np.r_[f[:2],f[2]*60+j,f[3:]]


def features(a,b):
    # Predict a residual to the newer observation, using the older estimate
    # to characterize a packet that straddles a bounce.
    return np.c_[np.ones(len(a)),(a-[0.,1.,16.,0.,-4.,1.])/[.15,.06,2.,.7,.8,.6],
                 (b-a)/[.03,.06,1.,.4,.5,.8]]


def correct(a,b,y):
    x = features(a,b)
    weights = np.linalg.solve(x[:N].T@x[:N]+2.*np.eye(x.shape[1]),x[:N].T@(y[:N]-b[:N]))
    return b+x@weights


def run():
    design()
    a,m,_ = L.setup(0)
    train,test = B.packets(m)
    flight = native.NativeBallFlight(a)
    labels,packets = [],[]
    with np.load(U.P.DATA) as f:
        keys = f['prefixes']
    for key,(r,p,w,c,latch) in zip(keys,train+test,strict=True):
        assert key==r['prefix']
        label = target(flight,r,p,w)
        assert np.isnan(label[-1]) or label[-1]>max(OFFSETS)
        labels.append(label)
        packets.append([w['ticks'][j]['x'] for j in OFFSETS])
    np.savez_compressed(DATA,labels=labels,packets=np.array(packets,dtype=float))
    s = report()
    _write(ROOT/'summary.json',s)
    for j,r in s['rows'].items():
        print(j,r['all'],r['fourth']['median'],r['later']['median'])
    print(s['passed'])


def report():
    with np.load(DATA) as d:
        y,packets = d['labels'],d['packets']
    assert np.isfinite(packets).all()
    rows = {}
    for k,j in enumerate(OFFSETS):
        v = np.stack([estimate(x,j) for x in packets[:,k]])
        if not k:
            onset = v.copy()
        pred = correct(onset,v,y[:,:6])
        def stats(ids):
            z = y[ids,:3]
            def miss(p):
                return np.linalg.norm((p[ids,:3]-z)*[1000,1000,65],axis=1)
            err = miss(pred)
            return dict(n=len(z),raw=float(np.median(miss(v))),median=float(np.median(err)),
                p90=float(np.percentile(err,90)),lead=float(np.median(z[:,2])-j),
                contact_lead=float(np.nanmedian(y[ids,-1])-j),
                components=np.median(abs(pred[ids,:3]-z)*[1000,1000,1],axis=0).tolist())
        rows[str(j)] = dict(all=stats(slice(N,None)),fourth=stats(slice(N,-6)),later=stats(slice(-6,None)))
    passed = [int(k) for k,v in rows.items() if v['all']['lead']>=3
              and v['all']['median']<=.8*rows['0']['all']['median']]
    return dict(plan=_hash(PLAN),data=_hash(DATA),rows=rows,passed=passed)


if __name__=='__main__':
    run()
