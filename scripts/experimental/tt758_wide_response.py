"""Matched native responses to errors in contact location and predicted range."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt757_pitch_authority as I
from .tt4_transfer_trial import _read,_write,_hash

P,L = I.P,I.L
V,S,A,O = P.H.V,P.H.S,P.H.A,P.H.O
ROOT = Path('artifacts/tt758_wide_response')
PLAN = ROOT/'protocol.json'


def feature(m,x,q,prev,ref,d):
    _,t,path = m.predict(x,q,prev,ref,d)
    z = P.H.C.strike(np.array(x)[None],m.mapper.predict(path)[None])
    off = V.G.tangent(z)[0]
    _,speed,lift = z[0,-4:-1]
    distance = speed*(lift+np.sqrt(max(0.,lift**2+19.62*(x[2]-.77))))/9.81
    return t,path,off,distance


def response(m,t,path,off,distance):
    # Preserve orientation. Translate in plane for radial misses. For long
    # returns ramp the face back about the strike, aiming to reduce its speed.
    r = np.linalg.norm(off)
    center = r>.08
    if not center and distance<=3.3:
        return 'hold',None
    mat,_ = L.system(m,t,path)
    b = []
    for i in range(round(t)-1,round(t)+2):
        if not 1<=i<=10:
            continue
        n = m.mapper.predict(path[i])[0,3:]
        delta = .035*off/r if center else -.25*(i-t)/60.*n*np.sign(n[1])
        b.append(np.r_[delta,np.zeros(3)])
    return ('reach' if center else 'brake'),L.bounded(mat,np.concatenate(b)).reshape(10,5)


def flagged(x):
    time = (-1.53-x[1])/x[4]
    return 0.<60*time<=8.5 and abs(x[0]+time*x[3])>.30


def decode(m,w):
    a,b = w['ticks'][9:11]
    x,q,prev,ref = b['x'],b['q'],a['q'],b['ref']
    d = m.policy.read(10,x)[0][10:]
    d,e = m.readout(P.Memory('frozen'),x,q,prev,ref,d)
    t,path,off,distance = feature(m,x,q,prev,ref,d)
    role,u = response(m,t,path,off,distance)
    return d,e,u,dict(role=role,t=t,off=off.tolist(),distance=distance)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    m = P.Motor()
    src = P.ROOT/'summary.json'
    files = [Path(__file__),Path(P.__file__),Path(V.__file__),Path(V.N.__file__),Path(L.__file__),
             P.PLAN,P.H.MODEL,I.ROOT/'summary.json',src]
    cases,unchanged = [],[]
    for i,digest in enumerate(_read(src)['results']['frozen']['files']):
        f = P.ROOT/f'frozen-{i:02}.json.gz'
        assert _hash(f)==digest
        files.append(f)
        for j,pt in enumerate(_read(f)['points']):
            legs = []
            for k,w in enumerate(pt['windows']):
                if flagged(w['ticks'][10]['x']):
                    _,_,u,r = decode(m,w)
                    if u is None:
                        unchanged.append(dict(key=[i,j,k],legal=pt['credit'][k]['legal'],features=r))
                    else:
                        legs.append(k)
            if legs:
                cases.append(dict(file=str(f),parent=i,point=j,legs=legs,
                                  cost=pt['windows'][legs[-1]]['t']+400*len(legs)))
    _write(PLAN,dict(jobs=V.assign(cases),unchanged=unchanged,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Exploratory. TT754 frozen public +10 shots projected beyond 30 cm and <=8.5 '
        'ticks. After TT754 recompute expected contact. Above 80 mm radius translate 35 mm '
        'toward ball, else for gravity-only predicted range >3.3m reduce normal speed by '
        '.25m/s. Preserve orientation, bounded response. Historical faults, features and '
        'nominal signs for translation already examined. Actual matched native plays. '
        'Compare opposite sign, replay all changed tapes. Keep nontriggers unchanged.',
        gate='Seek >=4 net native rescues, <=1 loss combined and better than reversed. '
        'Consider either component for independent transfer only with >=2 net gains, '
        'zero losses and better than reversed. No scoring or rehearsal in control.'))


def branch(m,pt,k):
    a = S.M.WORLD[0][0]
    w = pt['windows'][k]
    c = pt['credit'][k]
    d,e,u,r = decode(m,w)
    assert e==c['eligibility'] and u is not None
    case = dict(leg=k,arrival=A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
    state = O.save(a)
    results = []
    for sign in (0,1,-1):
        b = V.N.execute(case,state,w['ticks'][9:11],d+sign*u,m.actor,True)
        if sign==0:
            n = min(len(w['ticks'])-10,len(b['tape']))
            t = w['t']+10
            assert n>0 and b['tape'][:n]==pt['actions'][t:t+n] and b['legal']==c['legal']
        results.append(b)
    O.load(a,state)
    return dict(case,**r,results=results)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    return p


def run(part):
    p = check()
    S.C.worker([part])
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    a.max_steps = 1000000
    m = P.Motor()
    for c in p['jobs'][part]:
        f = ROOT/V.path(c).name
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        pt = _read(Path(c['file']))['points'][c['point']]
        rows,cursor = [],0
        with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
            a.launch(pt['shot'],card=pt['card'])
            a.partner.reset(seed=pt['card']['seed'])
            ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
            for k in c['legs']:
                w = pt['windows'][k]
                t = w['t']+10
                for u in pt['actions'][cursor:t]:
                    prev = a.joints.copy()
                    end,cap,_ = O.advance(a,u)
                    assert not end and not cap
                    ref = np.clip(ref+stride*u,lo,hi)
                r = w['ticks']
                assert (a.joints.tolist(),prev.tolist(),ref.tolist())==(r[10]['q'],r[9]['q'],r[10]['ref'])
                rows.append(branch(m,pt,k))
                cursor = t
        _write(f,dict(protocol=_hash(PLAN),source=c,rows=rows,cpu=process_time()-start))
        print(part,c['parent'],[r['role'] for r in rows],flush=True)


def stats(rows,full):
    y = np.array([[a['legal'] for a in r['results']] for r in rows],bool).reshape(-1,3)
    n = y.sum(0)
    lost = (y[:,:1]&~y).sum(0)
    return dict(n=len(rows),legal=n.tolist(),lost=lost.tolist(),save=(~y[:,:1]&y).sum(0).tolist(),
                advance=bool(n[1]>=n[0]+(4 if full else 2) and lost[1]<=int(full) and n[1]>n[2]))


def report():
    p = check()
    files = [ROOT/V.path(c).name for c in sum(p['jobs'],[])]
    trials = [_read(f) for f in files]
    assert all(t['protocol']==_hash(PLAN) for t in trials)
    rows = sum((t['rows'] for t in trials),[])
    s = {name:stats([v for v in rows if v['role']==name],False) for name in ('reach','brake')}
    s['both'] = stats(rows,True)
    s['held'] = dict(n=len(p['unchanged']),paid=sum(v['legal'] for v in p['unchanged']))
    print(s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=['original','correct','reverse'],stats=s,
        cpu=sum(t['cpu'] for t in trials),files={f.name:_hash(f) for f in files}))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
