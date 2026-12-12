"""Static contact geometry for low, deep and ordinary incoming flights."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from scipy.stats import qmc
from . import tt2015_switch_coverage as M
from .tt4_transfer_trial import _hash,_read,_write
D,W,C = M.C.D,M.W,M.C
ROOT = Path('artifacts/tt2030_face_access')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'poses.npz'
LIMITS = Path('artifacts/tt1822_low_swing/trials-0.npz')


def records():
    for path in [g.ROOT/'summary.json' for g in W.GROUPS[3:]]+[C.H.ROOT/'prior/summary.json']:
        for r in _read(path)['rows']:
            p = D.read(Path(r['f']))['points'][r['point']]
            k = r['leg']
            b = p['placements']['delivered'][k]['near_bounce']
            s = next(e for e in p['events'] if e['time']>=b['time'] and
                     e.get('collider')=='table' and e['kind']=='separation')
            yield r,p,p['windows'][k],s


def design():
    ROOT.mkdir()
    s = M.ROOT/'summary.json'
    files = [Path(__file__),s,LIMITS,W.V.R.MODEL,Path(W.V.R.__file__),Path(M.__file__)]
    _write(PLAN,dict(pins=W.T.G.B.A.pins(files),method='All 87 TT2015 arrivals. Search '
        'static poses drawn near the current arm branch and both wrist polarities. '
        'Project a desired central return impulse onto the feasible wrist plane. '
        'Approximate incoming flight from actual table separation with gravity and '
        'weak drag. For each pose find first plane crossing and radial offset. '
        'Compare overlap within 65 mm vs 76 mm and normal within 8 degrees of one '
        'reference impulse. Also check target slew budget from the onset reference. '
        'No actuator dynamics, timing guarantee or feasibility proof. Diagnostic only.'))


def dot(a,b):
    return (a*b).sum(-1)


def unit(a):
    return a/np.maximum(1.e-8,np.linalg.norm(a,axis=-1,keepdims=True))


def flight(ball,v,t):
    z = t/(1+.06*np.linalg.norm(v)*t)
    x = ball+v*z[:,None]
    x[:,2] -= 4.905*t*t
    vel = v/(1+.06*np.linalg.norm(v)*t[:,None])**2
    vel[:,2] -= 9.81*t
    return x,vel


def aim(x,vel):
    # A nominal half-second flight to the opponent's middle.
    out = ([0.,.70,.78]-x)/.53+[0.,.35,2.60]
    return unit(out-vel)


def sample(arm,limits):
    stride,lo,hi = limits[:,:5]
    z = qmc.Sobol(4,seed=20301212).random_base2(16)
    q = np.zeros((len(z),5))
    q[:,0] = (z[:,0]*2-1)*1.75
    q[:,1:3] = lo[1:3]+np.where(z[:,1:3]<.15,0.,((z[:,1:3]-.15)/.85)**2)*1.
    q[:,3] = .20+z[:,3]*(hi[3]-.20)
    basis = W.V.R.basis(q,*arm.sign)
    c = basis[:,:,:11]@arm.coef[:11,0]
    return q,c,basis[:,:,3],basis[:,:,10]


def fit(arm,limits,bank,tick,sep,seconds):
    stride,lo,hi = limits[:,:5]
    q0,c,lat,vert = bank
    ball,v = np.array(sep['ball']),np.array(sep['velocity'])
    time = np.clip((c[:,1]-ball[1]+.026)/v[1],0.,.6)
    approx,_ = flight(ball,v,time)
    keep = (np.abs(approx[:,0]-c[:,0])<.18)&(np.abs(approx[:,2]-c[:,2])<.18)
    c,lat,vert,time = (x[keep] for x in (c,lat,vert,time))
    q = q0[keep].copy()
    x,vel = flight(ball,v,time)
    needed = aim(x,vel)
    phase = np.arctan2(*arm.coef[-2:,1][::-1])
    r = np.arctan2(dot(needed,vert),dot(needed,lat))-phase
    rolls = r[:,None]+np.pi*np.arange(-2,4)
    ref = np.asarray(tick['ref'][:5])
    delta = np.where((rolls>=lo[4])&(rolls<=hi[4]),abs(rolls-ref[4]),np.inf)
    q[:,4] = rolls[np.arange(len(q)),np.argmin(delta,1)]
    assert np.all((q>=lo)&(q<=hi))
    pose = arm.pose(q)
    c,n = pose[:,:3],pose[:,3:]
    n *= np.sign(n[:,1:2])
    for _ in range(3):
        x,vel = flight(ball,v,time)
        time = np.clip(time+(.026-dot(x-c,n))/np.minimum(-.5,dot(vel,n)),0.,.6)
    x,vel = flight(ball,v,time)
    valid = (abs(dot(x-c,n)-.026)<.0005)&(dot(vel,n)<-.5)&(x[:,2]>=.78)
    distance = np.linalg.norm(np.cross(x-c,n),axis=1)
    angle = np.degrees(np.arccos(np.clip(dot(n,aim(x,vel)),-1,1)))
    ticks = (seconds+time)*60
    slew = ticks-np.max(abs(q-ref)/(.8*stride),axis=1)
    cost = (distance/.065)**2+(angle/8.)**2
    meta = {}
    for name,mask in [('static',valid),('slew',valid&(slew>=0))]:
        meta[name] = [int(np.sum(mask&(distance<=r)&(angle<=a))) for r,a in
                      ((.065,180),(.065,8),(.076,8),(.076,16))]
    # Preserve multiple diverse geometric seeds for a separate teacher.
    selected = []
    for mask in (valid&(slew>=0),valid):
        ix = np.argsort(np.where(mask,cost,np.inf))
        chosen = []
        for i in ix[:300]:
            if mask[i] and all(np.linalg.norm(q[i]-q[j])>.07 for j in chosen):
                chosen.append(i)
                if len(chosen)==4:
                    break
        assert chosen
        selected.extend((chosen*4)[:4])
    return meta,dict(q=q[selected],ticks=ticks[selected],radius=distance[selected],
                     angle=angle[selected],normal=n[selected],x=x[selected],velocity=vel[selected])


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    arm = W.V.R.Arm()
    with np.load(LIMITS) as d:
        limits = d['limits']
    bank = sample(arm,limits)
    notes,arr = [],[]
    src = _read(M.ROOT/'summary.json')['rows']
    for v,(r,p,w,sep) in zip(src,records(),strict=True):
        assert r['launch']==v['launch'] and r['leg']==v['leg']
        meta,d = fit(arm,limits,bank,w['ticks'][0],sep,sep['time']-w['t']/60)
        notes.append(dict(i=v['i'],prefix=r['prefix'],launch=r['launch'],**meta))
        arr.append(d)
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in arr]) for k in arr[0]})
    stats = {}
    for name,test in [('all',lambda r:True),('wins',lambda r:r['paid']),
          ('gap',lambda r:not r['outcomes'][-1]),('low',lambda r:r['projected'][1]<1.),
          ('deep',lambda r:r['v']['depth']>=1.1)]:
        idx = [i for i,r in enumerate(src) if test(r)]
        stats[name] = dict(n=len(idx),**{k:(np.array([notes[i][k] for i in idx])>0).sum(0).tolist()
                                        for k in ('static','slew')})
    print(stats,flush=True)
    _write(ROOT/'summary.json',dict(plan=_hash(PLAN),data=_hash(DATA),rows=notes,stats=stats))


if __name__=='__main__':
    design()
    run()
