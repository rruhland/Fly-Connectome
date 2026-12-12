"""Correct the observed motion in feasible signed rate increments. Training only."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.optimize import lsq_linear

from . import tt1035_teacher_feedback as T, tt1003_early_authority as E
from .tt4_transfer_trial import _read, _write, _hash

B, K, Body = E.B, E.B.K, E.Body
ROOT = Path('artifacts/tt1036_bounded_teacher')
PLAN = ROOT/'protocol.json'
ROWS = ROOT/'lessons.json.gz'
F = T.F


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    sources = [Path(__file__), Path(K.__file__), Path(Body.__file__), Path(E.__file__),
               Path(B.D.__file__), K.O.MAP, K.S.MODEL, B.V.P.RESPONSE, T.PLAN, T.RECORD, T.ROOT/'summary.json']
    sources.extend(Path(job['f']) for job in _read(F.PLAN)['jobs'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in sources})
    _write(PLAN,dict(pins=p['pins'],seed=10361212,
        method='All 23 historical TT969 native failures with unusual +6 context. '
        'Start with the original drive in TT1035. A training-only teacher gets '
        'the measured impact or miss vector and outgoing speed. Fit an interior '
        'landing with a soft contact margin in feasible rate increments subject '
        'to +/-0.8, using the signed motor response and optical pose map. Convert '
        'to closed-loop drive changes. Re-measure each failure and update the '
        'local response along tried changes by secants. Stop at the first paid '
        'change or four attempts. Validate each success with four paired smooth '
        'perturbations as in TT951. Keep native state out of any player. '
        'No individual tuning, live tests or game credit.',
        gate='Proceed to study transfer if 12 or more original failures can be '
        'recovered in four attempts, including 10 winning on at least 6/8 '
        'perturbations. Report savings by attempt, throw away unresolved anchors.'))


def contexts():
    for job in _read(F.PLAN)['jobs']:
        pt = _read(Path(job['f']))['points'][job['j']]
        for c in job['cases']:
            w = pt['windows'][c['k']]
            yield pt['card']['id'], np.array(w['ticks'][8]['x'])


def operators(n,gain,stride,w):
    """Open-loop rate variations mapped to q, and a causal triangular change of drive."""
    a,b = Body.dynamics(w)
    b = b*stride[:5]
    states = [np.zeros((15,5*n))]
    for j in range(n):
        s = a@states[-1]
        s[:,5*j:5*j+5] += b
        states.append(s)
    inc = np.stack(states)
    change = np.eye(5*n)+(gain@inc[:-1]).reshape(5*n,5*n)
    return inc[:,:5],change


def frame(motor, mapper, args, x, row):
    gain,q,prev,ref,stride = args
    a,feed = row['approach'],row['exit']
    tick = a[0]*60.
    usable = tick>2.
    if not usable:
        tick = np.clip(2.+60.*(-1.48-x[1])/x[4],4.,22.)
    j = int(np.clip(np.ceil(tick),3,30))
    s = Body.body(q,prev,ref)[None]
    path = [s[0,:5]]
    for r in row['rates'][:j]:
        s = K.H.step(s,(stride[:5]*r)[None],motor)
        path.append(s[0,:5])
    path = np.array(path)
    f = tick-j+1
    pose = mapper.predict(path[-2:])
    pose[:,3:] *= np.sign(pose[:,4:5])
    vel = (pose[1]-pose[0])*60.
    dt = (tick-2.)/60.
    incoming = x[3:]*max(.8,1.-.14*abs(x[4])*dt)-[0.,0.,9.81*dt]
    if usable:
        pos = a[1:4]
        offset = pos-a[4:7]
        normal = a[7:10]*np.sign(a[8])
        query = a[10:15]
    else:
        pos = x[:3]+dt*x[3:]-[0.,0.,4.905*dt*dt]
        p = pose[0]*(1-f)+pose[1]*f
        offset,normal = pos-p[:3],p[3:]/np.linalg.norm(p[3:])
        query = path[-2]*(1-f)+path[-1]*f
    rel = offset-normal*(normal@offset)
    reliable = feed[1]>0 and np.linalg.norm(rel)<.076 and feed[-1]<.075
    closing = max(1.,normal@(vel[:3]-incoming)-offset@vel[3:])
    if reliable:
        exit_speed = feed[2:5]
        closing = max(1.,(exit_speed-incoming)@normal/1.84)
        point = feed[5:8]
    else:
        exit_speed = incoming+1.84*closing*normal
        point = pos+[0.,.025,.02]
    z = np.r_[tick/60.,offset,np.linalg.norm(rel),normal,vel[3:],vel[:3],incoming,closing,exit_speed]
    # Use the physical teacher's shoulder position for the local optical linearization.
    e = np.eye(5)*.001
    p = mapper.predict(np.vstack((query+e,query-e)))
    jac = (p[:5]-p[5:]).T/.002
    jac[3:] *= np.sign(p[0,4])
    return j,f,z,point,reliable,jac


def contact(z,jac,op,f):
    a,b = jac@op[-2],jac@op[-1]
    pose = a*(1.-f)+b*f
    _,depart,delay = B.D.effect(z,pose,(b-a)*60.)
    gap,n = z[1:4],z[5:8]
    rel = gap - n*(n@gap)
    dr = (z[14:17]-z[11:14])[:,None]*delay-pose[:3]
    dn = pose[3:]+z[8:11,None]*delay
    off = (np.eye(3)-np.outer(n,n))@(dr-(gap@n)*dn)-np.outer(n,rel@dn)
    return np.vstack([off,depart]),delay,dn


def landing(point,v):
    root = np.sqrt(max(.02,v[2]**2+19.62*(point[2]-.78)))
    t = (v[2]+root)/9.81
    denom = 1.+.08*max(0.,v[1])*t
    travel = t/denom
    xy = point[:2]+travel*v[:2]
    xy[1] -= .08*(v[2]-3.)
    slope = np.eye(2,3)*travel+np.outer(v[:2],[0.,-.08*t*t,t/root])/denom**2
    slope[1,2] -= .08
    return xy,slope


def state(frame):
    _,_,z,pos,good,_ = frame
    gap,n = z[1:4],z[5:8]
    rel = gap - n*(n@gap)
    xy,_ = landing(pos,z[18:21])
    margin = max(0.,z[4]-.056)/.017
    beyond = np.linalg.norm(xy-np.clip(xy,[-.35,.4],[.35,1.1]))/.32
    return np.r_[rel,z[18:21]], (margin+beyond if good else 7.+margin)


def correction(model,args,base,feedback,trials):
    gain,_,_,_,stride = args
    now = trials[base]
    j,f,z,pos,good,jac = now['frame']
    op,Q = operators(j,gain,stride,model)
    A,delay,dn = contact(z,jac,op,f)
    y = now['state']
    # Refit physical change in the tried directions. Preserve orthogonal response.
    for trial in trials:
        change = (trial['rates'][:j]-now['rates'][:j]).ravel()
        if np.dot(change,change)<.01:
            continue
        n = 6 if good and trial['frame'][4] else 3
        error = trial['state'][:n]-y[:n]-A[:n]@change
        A[:n] += .8*np.outer(error,change)/(.04+np.dot(change,change))
    xy,slope = landing(pos,y[3:])
    offset = y[:3]
    center = min(1.,.045/max(.001,z[4]))*offset
    dest = np.clip(xy,[-.26,.67],[.26,.88])
    target = np.array([-pos[0]*.9,4.,2.85])
    width = np.array([.27,.23]) if good else np.array([.75,.75])
    speed = np.array([1.5,1.8,2.]) if good else np.array([.75,1.,1.])
    fit = np.vstack([A[:3]/.014,slope@A[3:]/width[:,None],A[3:]/speed[:,None],
                     delay/.024,dn/.24,.20*Q,.09*np.eye(j*5)])
    goal = np.r_[(center-offset)/.014,(dest-xy)/width,(target-y[3:])/speed,np.zeros(4+10*j)]
    rates = now['rates'][:j].ravel()
    x = lsq_linear(fit,goal,bounds=(-.8-rates,.8-rates),method='bvls',tol=1e-8).x
    d = now['drive'].copy()
    edit = (Q@x).reshape(j,5)
    d[:j] += edit/max(1.,np.max(abs(edit))/.95)
    return d


def noise(d,rng):
    basis = np.zeros((32,3))
    basis[:20] = np.cos(np.outer((np.arange(20)+.5)*np.pi/20,np.arange(3)))
    r = basis@rng.normal(0.,.02,(4,3,5))
    return d+np.concatenate([r,-r])


def learn(model,args,x,row,anchor,score,seed):
    m,mapper,w = model
    trials = []
    for k in range(5):
        if k:
            base = int(np.argmin([v['cost'] for v in trials]))
            d = correction(w,args,base,row,trials)
            row = {name:a[0] for name,a in score(d[None]).items()}
        else:
            d = anchor
            assert not row['legal']
            base = None
        f = frame(m,mapper,args,x,row)
        y,cost = state(f)
        trials.append(dict(drive=d,frame=f,state=y,cost=cost,rates=row['rates'],
                           legal=bool(row['legal']),base=base))
        if row['legal']:
            break
    last = trials[-1]
    stable = []
    if last['legal']:
        stable = score(noise(last['drive'],np.random.default_rng(seed)))['legal'].tolist()
    history = [dict(cost=float(t['cost']),trial=t['base'],state=t['state'].tolist(),
                    tick=float(t['frame'][2][0]*60.),usable=bool(t['frame'][4]),
                    legal=t['legal'],drive=t['drive'].tolist()) for t in trials]
    return dict(solved=last['legal'],attempts=k,stable=stable,history=history)


def model():
    with np.load(K.S.MODEL) as f, np.load(B.V.P.RESPONSE) as g:
        return (f['a'],f['b'],f['readout']),K.O.BodyMap(),g['w']


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    start = process_time()
    target = _read(T.ROOT/'summary.json')['missed']
    data = dict(np.load(T.RECORD))
    ctx = list(contexts())
    m = model()
    trials = []
    def trial(i,anchor,args,score):
        if i not in target:
            return
        key,x = ctx[i]
        row = {k:a[i] for k,a in data.items()}
        r = learn(m,args,x,row,anchor,score,p['seed']+i)
        print(i,key,r['attempts'],r['solved'],sum(r['stable']),flush=True)
        trials.append(dict(i=i,launch=key,**r))
    T.replay(trial)
    assert [r['i'] for r in trials]==target and len({r['launch'] for r in trials})==len(target)
    wins = [r for r in trials if r['solved']]
    robust = [r for r in wins if sum(r['stable'])>=6]
    _write(ROWS,dict(protocol=_hash(PLAN),rows=trials))
    s = dict(protocol=_hash(PLAN),lessons=_hash(ROWS),attempts=sum(r['attempts'] for r in trials),
             validation=8*len(wins),solved=[r['i'] for r in wins],
             by_attempt=[sum(r['attempts']<=k for r in wins) for k in [1,2,3,4]],
             robust=[r['i'] for r in robust],advance=len(wins)>=12 and len(robust)>=10,
             cpu=process_time()-start)
    print(s)
    _write(ROOT/'summary.json',s)


if __name__=='__main__':
    for option in sys.argv[1:]:
        globals()[option]()
