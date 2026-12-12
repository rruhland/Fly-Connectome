"""Test the authority of contact repairs after the learned field and height response."""
from pathlib import Path
from time import process_time
from multiprocessing import get_context
import sys
import numpy as np

from . import tt768_slow_games as G, tt758_wide_response as W
from .tt4_transfer_trial import _read,_write,_hash

P,U = G.P,G.L.D.U
ROOT = Path('artifacts/tt771_residual_library')
PLAN = ROOT/'protocol.json'
PANELS = {'closing':(P.ROOT,'frozen'),'later':(G.ROOT,'field')}
ROLES = ('hold','center','brake','boost','raise')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    G.L.D.check()
    files = [Path(__file__),Path(W.__file__),Path(P.__file__),Path(W.L.__file__),
             G.PLAN,W.PLAN,P.PLAN,G.L.D.BANK,U.E.F.CPP]
    for root,role in PANELS.values():
        src = root/'summary.json'
        files.append(src)
        z = _read(src)
        hashes = z['files'] if role=='field' else z['results'][role]['files']
        for i,h in enumerate(hashes):
            f = root/f'{role}-{i:02}.json.gz'
            assert _hash(f)==h
            files.append(f)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical TT754 and TT768 complete games. Omit field-trigger shots to keep '
        'both motors identical at +10. From the actual body and sight at that instant, '
        'forecast the issued TT754 movement. On high risk rehearse original, in-plane '
        'centering 35mm, brake or accelerate 0.25m/s and tilt face up 40mrad using the '
        'same bounded learned inverse. High risk if radius >=55mm, predicted range outside '
        '[2.05,3.2] m or lateral crossing >=25cm. Earlier outcomes informed these cutoffs. '
        'Record every public context and actual result. Preserve original and changed nominal '
        'grades individually. Native results not used as labels for altered actions.',
        gate='Continue to skill learning only if original agreement >=90%, with >=4 nominal '
        'rescues possible and >=3 of those actual faults per panel. Check loss exposure. '
        'Report separate fixed TT758 gate. No live claim.'))


def check():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def context(m,x,q,prev,ref,d):
    t,path,off,depth = W.feature(m,x,q,prev,ref,d)
    width = x[0]+x[3]*(-1.53-x[1])/x[4]
    r = np.linalg.norm(off)
    key = dict(t=float(t),off=off.tolist(),r=float(r),depth=float(depth),width=float(width))
    return key,path


def active(k):
    return k['r']>=.055 or not 2.05<=k['depth']<=3.2 or abs(k['width'])>=.25


def repair(m,k,path,role):
    if role==0:
        return np.zeros((10,5))
    t = k['t']
    mat,_ = W.L.system(m,t,path)
    b = []
    for i in range(round(t)-1,round(t)+2):
        if not 1<=i<=10:
            continue
        n = m.mapper.predict(path[i])[0,3:]
        if role==1:
            delta = np.r_[.035*np.array(k['off'])/max(k['r'],1.e-6),np.zeros(3)]
        elif role in (2,3):
            speed = -.25 if role==2 else .25
            delta = np.r_[speed*(i-t)/60.*n*np.sign(n[1]),np.zeros(3)]
        elif role==4:
            delta = np.r_[np.zeros(3),.18*.04*np.array([0.,-n[2],n[1]])]
        else:
            raise ValueError(role)
        b.append(delta)
    return W.L.bounded(mat,np.concatenate(b)).reshape(10,5)


def inputs(m):
    for panel,(root,role) in PANELS.items():
        for i in range(24):
            f = root/f'{role}-{i:02}.json.gz'
            for j,pt in enumerate(_read(f)['points']):
                for a,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    if G.L.trigger(w['ticks'][6]['x']):
                        continue
                    h = w['pre']+w['ticks'][:11]
                    prev,b = h[-2:]
                    x = b['x']
                    body = b['q'],prev['q'],b['ref']
                    d,e = m.readout(P.Memory('frozen'),x,*body,m.policy.read(10,x)[0][10:])
                    assert e==c['eligibility']
                    k,path = context(m,x,*body,d)
                    orig = 0
                    if W.flagged(x):
                        name,u = W.response(m,k['t'],path,np.array(k['off']),k['depth'])
                        orig = dict(hold=0,reach=1,brake=2)[name]
                        if orig:
                            np.testing.assert_allclose(u,repair(m,k,path,orig),atol=1.e-11)
                    r = dict(panel=panel,key=[i,j,a],k=k,original=orig,native=c['legal'],
                             first=a==0 and pt['opening_count']==0)
                    if active(k):
                        drives = np.stack([d+repair(m,k,path,z) for z in range(len(ROLES))])
                        yield r,(h,drives)
                    else:
                        yield r,None


def grade(task):
    h,y = task
    start = process_time()
    body = tuple(np.array(v) for v in (h[-1]['q'],h[-2]['q'],h[-1]['ref']))
    U.E.D.T.fast.load_state(U.T.grader,h,24)
    z = U.E.grade(U.T.grader,y,U.actor.gain,*body,P.M.D.prior.limits()[0])
    return z.tolist(),process_time()-start


def stats(rows):
    z = [r for r in rows if 'grades' in r]
    y = np.array([r['grades'] for r in z])[:,:,1].astype(bool)
    actual = np.array([r['native'] for r in z])
    fixed = y[np.arange(len(y)),[r['original'] for r in z]]
    saved = ~y[:,0]&y.any(1)
    return dict(n=len(rows),active=len(z),misses=sum(not r['native'] for r in rows),
                flagged=int(sum(~actual)),agree=int(sum(actual==y[:,0])),possible=int(sum(saved)),
                actual_possible=int(sum(saved&~actual)),legal=y.sum(0).tolist(),
                lost=(~y&y[:,:1]).sum(0).tolist(),gain=(y&~y[:,:1]).sum(0).tolist(),
                fixed=int(fixed.sum()),fixed_lost=int(sum(y[:,0]&~fixed)),
                advance=bool(sum(actual==y[:,0])>=.9*len(z) and sum(saved)>=4 and sum(saved&~actual)>=3))


def run():
    check()
    start = process_time()
    items = list(inputs(P.Motor()))
    rows = [r for r,_ in items]
    targets = [(r,t) for r,t in items if t is not None]
    prep = process_time()-start
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=U.init) as pool:
        jobs = pool.map(grade,[t for r,t in targets],chunksize=3)
    for (r,t),(y,_) in zip(targets,jobs,strict=True):
        r['grades'] = y
    s = {name:stats([r for r in rows if r['panel']==name]) for name in PANELS}
    print(s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,panels=s,rows=rows,
        advance=all(v['advance'] for v in s.values()),prep=prep,cpu=sum(t for _,t in jobs)))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
