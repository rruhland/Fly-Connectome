"""Use estimated radial miss and outgoing velocity in one learned joint response."""
from pathlib import Path
from multiprocessing import get_context
from time import process_time
import sys
import numpy as np
from . import tt802_encoder_credit as T
from .tt4_transfer_trial import _read,_write,_hash

H,E,M,C,L = T.H,T.E,T.M,T.C,T.F.B.L
ROOT = Path('artifacts/tt803_intercept_response')
PLAN = ROOT/'protocol.json'
ROLES = ('same','coupled','hold','reverse','translate')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (T,E,M,C,H,H.C,M.W,M.W.L,L)]
    files += [Path(__file__),E.PLAN,T.PLAN,T.ROOT/'summary.json',T.ROOT/'rows.json.gz',L.U.E.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='All 70mm outer approaches on the three historical TT788 panels, post '
        'existing wide and height response. Joint response at +10 constrained along '
        'one radial direction in place of specifying all blade coordinates. Account for '
        'effective time shift, face rotation, tangential motion and changing normal '
        'speed in first order. Target 50mm, correcting ballistic range toward 2.65m. '
        'Compare preserving forecast speed, opposite and earlier 35mm translation. '
        'One action impulse readout. Use nominal replay only in practice. Original '
        'adverse classifications and geometry have been inspected.',
        gate='Continue if baseline agreement >=80%, >=6 net gains, <=2 losses, no '
        'opening win lost, >=3 prior lateral failures also rescued, ahead of reverse '
        'and translation, positive net on >=2 panels. If both pass prefer higher net '
        'then coupled. Require native matched pilot before games.'))


def effect(z,pose,rate):
    # Change of crossing time from relative plane motion. The constant face
    # velocity and normal rotation are those of the crossing segment.
    off,n,turn,vel,ball,closing = z[1:4],z[5:8],z[8:11],z[11:14],z[14:17],z[17]
    tangent = off-n*(off@n)
    e = tangent/max(np.linalg.norm(tangent),.001)
    dt = (off@pose[3:]-n@pose[:3])/max(closing,1.)
    dr = (ball-vel)[:,None]*dt-pose[:3]
    dn = pose[3:]+turn[:,None]*dt
    radial = e@(dr-(off@n)*dn)
    gravity = np.array([0.,0.,-9.81])[:,None]*dt
    dv = n@(rate[:3]-gravity)+(vel-ball)@dn-off@rate[3:]-turn@dr
    depart = gravity+1.84*(n[:,None]*dv+closing*dn)
    return radial,depart,dt


def solve(m,x,t,path,off,depth,hold=False):
    poses = m.mapper.predict(path)
    z = H.C.strike(np.array(x)[None],poses[None])[0]
    j = int(np.clip(np.ceil(t),1,10))
    s = t-j+1
    def jac(i):
        u = np.eye(5)*.001
        y = m.mapper.predict(np.vstack([path[i]+u,path[i]-u]))
        mat = (y[:5]-y[5:]).T/.002@m.impulse[i]
        mat[3:] *= np.sign(poses[i,4])
        return mat
    a,b = jac(j-1),jac(j)
    position = (1-s)*a+s*b
    radial,depart,lag = effect(z,position,60.*(b-a))
    # Allow motion along the rim and in time. Penalize a 0.4 m/s departure
    # change like a 12 mm radial error. Keep orientation and time regularizers.
    mat = np.vstack([radial,.030*depart,1.5*lag,.08*position[3:],.15*position[:3]])
    speed = 0. if hold else np.clip(.85*(2.65-depth),-.45,.65)
    target = np.r_[max(-.040,.05-np.linalg.norm(off)),0.,.03*speed,.03*.5*speed,np.zeros(7)]
    return M.W.L.bounded(mat,target).reshape(10,5)


def cases():
    m = M.Motor()
    old = _read(T.ROOT/'rows.json.gz')
    eligible = {(r['panel'],r['i'],r['j'],r['k']) for r in old if np.linalg.norm(r['pred'][0])>=70.}
    for name,i in sorted({k[:2] for k in eligible}):
        _,g = E.game(name,i)
        for j,p in enumerate(g['points']):
            for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                if (name,i,j,k) not in eligible:
                    continue
                h = w['pre']+w['ticks'][:11]
                a,b = h[-2:]
                x,body = b['x'],(b['q'],a['q'],b['ref'])
                d,e = m.readout(C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
                args = M.W.feature(m,x,*body,d)
                t,path,off,depth = args
                assert np.linalg.norm(off)>=.070
                u = solve(m,x,*args)
                hold = solve(m,x,*args,hold=True)
                move = L.repair(m,dict(t=t,off=off,r=np.linalg.norm(off)),path,1)
                r = dict(panel=name,i=i,j=j,k=k,paid=c['legal'],first=k==0 and not p['opening_count'],
                         lateral=p['card']['exposure']=='lateral')
                yield r,(h,np.stack([d,d+u,d+hold,d-u,d+move]))


def stats(rows):
    y = np.array([r['grades'] for r in rows])[:,:,1].astype(bool)
    paid = np.array([r['paid'] for r in rows])
    lateral = np.array([r['lateral'] for r in rows])
    first = np.array([r['first'] for r in rows])
    return dict(n=len(y),paid=int(sum(paid)),agree=int(sum(y[:,0]==paid)),legal=y.sum(0).tolist(),
                saved=(y&~y[:,:1]).sum(0).tolist(),lost=(~y&y[:,:1]).sum(0).tolist(),
                lateral=(y&~y[:,:1]&(~paid&lateral)[:,None]).sum(0).tolist(),
                opening=(~y&y[:,:1]&(paid&first)[:,None]).sum(0).tolist())


def run():
    for f in (PLAN,E.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    start = process_time()
    jobs = list(cases())
    prep = process_time()-start
    L.U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=L.U.init) as pool:
        results = pool.map(L.grade,[v for r,v in jobs],chunksize=3)
    rows = [dict(r,grades=g) for (r,_),(g,t) in zip(jobs,results,strict=True)]
    s = stats(rows)
    panels = {k:stats([v for v in rows if v['panel']==k]) for k in E.PANELS}
    w = s['legal']
    def gate(i):
        return (s['agree']>=.8*s['n'] and w[i]>=w[0]+6 and w[i]>max(w[3:]) and
                s['lost'][i]<=2 and not s['opening'][i] and s['lateral'][i]>=3 and
                sum(v['legal'][i]>v['legal'][0] for v in panels.values())>=2)
    choices = [j for j in [1,2] if gate(j)]
    choice = ROLES[max(choices,key=lambda j:w[j])] if choices else None
    print(s,panels,choice)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,pooled=s,panels=panels,
        choice=choice,rows=rows,prep=prep,cpu=sum(t for _,t in results)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
