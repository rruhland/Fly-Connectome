"""Learn a continuous posture edit from paired motion and departure errors."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1700_paired_effects as T, tt1381_motor_readout as M
from .tt4_transfer_trial import _read,_write,_hash

P,E = T.P,T.E
ROOT = Path('artifacts/tt1701_inverse_effect')
PLAN = ROOT/'protocol.json'
ROLES = ['prior','posture','teacher','mean','public','forecast','reverse']


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (T,M,M.B,M.B.H,M.B.R)]
    files += [Path(__file__),M.B.MODEL,M.B.PLAN,M.B.R.MODEL,T.DATA,T.ROOT/'summary.json',T.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,method='Train continuous corrections from physical pairs. Learn the '
        'central difference in contact offset and departure around TT1630 posture. '
        'Damped joint correction toward face center and a centered return velocity. '
        'Teacher has the local derivative on each approach and is diagnostic only. '
        'Learn the resulting edit by kernel ridge from public measurements with '
        'and without a nominal encoder and optics forecast from TT1380 and TT1065. '
        'One fixed reference per stroke. No alternate simulations or test labels '
        'at deployment. Check all 80 historical later arrivals. Compare reversed '
        'correction and constant training mean. Gate by unmodified TT1546 warning.',
        gate='Teacher should add >=8 to uncorrected posture across 80. Require '
        'forecast >=4 above uncorrected posture, above mean and reverse, and '
        'at least two net gains vs incumbent with <=1 win displaced on alert.'))


def teach(d):
    a = d['approach'][:,1:12]
    f = d['exit'][:,1:12]
    n = a[:,:,7:10]
    rel = a[:,:,1:4]-a[:,:,4:7]
    tangent = rel-n*(rel*n).sum(2,keepdims=True)
    offset = tangent[:,:,[0,2]]/.04
    target = ([0.,.66,.78]-a[:,:,1:4])/.56+[0.,.3,2.75]
    velocity = (f[:,:,2:5]-target)/[.85,1.,1.]
    # Avoid estimating a smooth velocity slope through a miss or an edge collision.
    stable = (f[:,:,1]>0)&(f[:,:,8]<.073)
    delta = np.concatenate([offset,velocity],axis=2)
    slope = .5*(delta[:,1:6]-delta[:,6:11])
    slope[:,:,2:] *= (stable[:,1:6]&stable[:,6:11]&stable[:,:1])[:,:,None]
    coef = np.array([-np.linalg.solve(g@g.T+.38**2*np.eye(5),g@e)
                     for g,e in zip(slope,delta[:,0])])
    coef /= np.maximum(1.,np.linalg.norm(coef,axis=1,keepdims=True)/1.7)
    coef[d['legal'][:,1]] = 0.
    return coef


def forecast(rows,limits):
    # Propagate only the single equilibrium already specified by TT1630.
    arm,model = M.B.R.Arm(),M.compressed()
    q,prev,ref,goal,x = [np.array([r[k] for r in rows]) for k in ('q','prev','ref','goal','x')]
    q = q[:,:5]
    ref = ref[:,:5]
    step,lo,hi = limits[:,:5]
    s = np.c_[q,q-prev[:,:5],ref-q]
    poses = [arm.pose(q)]
    for _ in range(24):
        u = np.clip(np.clip(goal,lo,hi)-ref,-.8*step,.8*step)
        s = M.B.H.step(s,u,model)
        ref += u
        poses.append(arm.pose(s[:,:5]))
    poses = np.stack(poses,axis=1)
    t = np.arange(25)[None,:]/60.
    vz = x[:,5:6]
    root = (vz+np.sqrt(np.maximum(0.,vz*vz+19.62*(x[:,2:3]-.78))))/9.81
    post = (vz<0)&(root>-.045)&(t>root)
    dt = np.where(post,t-root,0.)
    ball = x[:,None,:3]+x[:,None,3:]*(t-.12*dt)[:,:,None]
    ball[:,:,2] = np.where(post,.78+.87*(9.81*root-vz)*dt-4.905*dt*dt,
                          x[:,2:3]+vz*t-4.905*t*t)
    n = poses[:,:,3:]*np.where(poses[:,:,4:5]<0.,-1.,1.)
    rel = ball-poses[:,:,:3]
    gap = np.sum(rel*n,axis=2)-.023
    i = np.arange(len(rows))
    j = np.where((gap<=0).any(1),np.argmax(gap<=0,axis=1),np.argmin(abs(gap),axis=1)).clip(1,24)
    fraction = np.clip(gap[i,j-1]/np.maximum(gap[i,j-1]-gap[i,j],1.e-6),0.,1.)[:,None]
    def mix(a):
        return (1.-fraction)*a[i,j-1]+fraction*a[i,j]
    face = mix(n)
    off = mix(rel)-.023*face
    closing = 60.*(gap[i,j-1]-gap[i,j])
    depart = 60.*(ball[i,j]-ball[i,j-1])+1.84*closing[:,None]*face
    wing = np.array([r['sign'] for r in rows])
    off[:,0] *= wing
    depart[:,0] *= wing
    face[:,0] *= wing
    return np.clip(np.c_[off[:,[0,2]]/.045,(depart-[0.,4.,2.5]),(face-[0.,.85,.42])/.22],-4.,4.)


def edits(x,y,n):
    def kernel(q,r):
        return np.exp(-np.sum((q[:,None]-r[None])**2,axis=2)/(2*x.shape[1]))
    avg = y[:n].mean(0)
    a = np.linalg.solve(kernel(x[:n],x[:n])+.20*np.eye(n),y[:n]-avg)
    return avg+kernel(x[n:],x[:n])@a


def grade(y):
    return dict(legal=y.sum(0).tolist(),saved=(y&~y[:,:1]).sum(0).tolist(),
                lost=(~y&y[:,:1]).sum(0).tolist())


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    rows = _read(T.ROOT/'summary.json')['rows']
    n = 122
    for key in ('launch','release'):
        other = 'launch' if key=='launch' else 'fingerprint'
        assert {r[key] for r in rows[n:]}.isdisjoint(r[other] for r in _read(M.B.PLAN)['train'])
    with np.load(T.DATA) as d:
        lessons = teach(d)
        z = forecast(rows,d['limits'])
        source = d['legal'][n:,:2]
    x = np.array([r['early'] for r in rows])
    plain,full = [edits(f,lessons,n) for f in (x,np.c_[x,z])]
    avg = lessons[:n].mean(0)
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    out = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,c,l,tape) in enumerate(T.cases(m)):
            if i<n:
                continue
            j = i-n
            assert rows[i]['prefix']==r['prefix']
            coef = np.stack([np.zeros(5),lessons[i],avg,plain[j],full[j],-full[j]])
            result = T.score(a,m,sim,r,c,l,tape,T.SCALE*coef)
            np.testing.assert_array_equal(result['legal'][:2],source[j])
            out.append(dict(prefix=r['prefix'],coef=coef.tolist(),legal=result['legal'].tolist(),
                alert=bool(E.A.predict(rows[:n],r)>.5)))
    y = np.array([r['legal'] for r in out])
    v = np.where(np.array([r['alert'] for r in out])[:,None],y,y[:,:1])
    a,b = grade(y),grade(v)
    t,h = a['legal'],b['legal']
    ok = t[2]>=t[1]+8 and t[5]>=max(t[1]+4,t[3]+1,t[6]+1) and h[5]>=h[0]+2 and b['lost'][5]<=1
    _write(ROOT/'summary.json',dict(rows=out,protocol=_hash(PLAN),always=a,alert=b,passed=ok,
        cpu=process_time()-start))
    print(a,b,ok)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
