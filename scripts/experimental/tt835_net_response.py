"""Raise the forecast flight at the net while controlling its range."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt834_net_margin as H, tt818_landing_response as T
from .tt4_transfer_trial import _read,_write,_hash

D,W,B,R = T.D,T.W,T.B,T.R
ROOT = Path('artifacts/tt835_net_response')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(H.ROOT/'summary.json')
    assert s['choice']=='carry' and s['rows']==_hash(H.ROOT/'rows.json.gz')
    files = [Path(m.__file__) for m in (H,T,H.L,D,W,W.V,W.V.N,W.O,W.L,B,B.H.C,R)]
    files += [Path(__file__),H.PLAN,H.ROOT/'summary.json',H.ROOT/'rows.json.gz',H.L.PLAN]
    sources = _read(H.L.PLAN)['sources']
    groups = {}
    for v in _read(H.ROOT/'rows.json.gz'):
        if not v['first30'] or not v['pred'] or v['pred'][-1]>=H.CUT or v['radius']>=.07:
            continue
        n,i,j,k = [v[t] for t in ('n','i','j','k')]
        f = Path(sources[n][i])
        files.append(f)
        c = groups.setdefault((n,i,j),dict(parent=24*n+i,point=j,file=str(f),legs=[],signals=[]))
        c['legs'].append(k)
        c['signals'].append(v)
        c['cost'] = _read(f)['points'][j]['windows'][k]['t']+400*len(c['legs'])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        jobs=W.V.assign(list(groups.values())),
        method='All TT834 carried height alerts <1.06 m before 30 with radius '
        '<70 mm. Earlier actual fault and net labels known. TT806 approach '
        'and timing. Signed native prefixes to +10. Use the learned impulse and '
        'camera motion forecast to request 12 cm more height at the net and '
        'up to 20 cm deeper within range. Bound and regularize velocity and '
        'orientation changes. Original, lift and opposite independently reissued '
        'through award. Immediate results only. No planner or event in motor.',
        gate='Seek >=3 net gains in immediate legal, <=1 loss, zero opening '
        'losses, >=4 fewer net touches, positive net gains of clean legal in '
        'at least three panels, more legal than opposite. To continue with '
        'carry also need >=2 more net gains in clean legal than physical on '
        'same treatments. Require direct follow-up check with reactive opponent.'))
    print(len(groups),sum(len(c['legs']) for c in groups.values()),flush=True)


def response(m,x,q,prev,ref,d):
    t,path,off,_ = W.feature(m,x,q,prev,ref,d)
    poses = m.mapper.predict(path)
    z = B.H.C.strike(np.array(x)[None],poses[None])[0]
    j = int(np.clip(np.ceil(t),1,10))
    def jac(i):
        u = np.eye(5)*.001
        y = m.mapper.predict(np.vstack([path[i]+u,path[i]-u]))
        mat = (y[:5]-y[5:]).T/.002@m.impulse[i]
        mat[3:] *= np.sign(poses[i,4])
        return mat
    a,b = jac(j-1),jac(j)
    pose = a+(t-j+1)*(b-a)
    radial,depart,dt = R.effect(z,pose,60.*(b-a))
    _,vy,vz = z[18:21]
    y = x[1]+x[4]*z[0]
    height = x[2]+x[5]*z[0]-4.905*z[0]**2
    dh = (x[5]-9.81*z[0])*dt
    speed = np.sqrt(max(.04,vz*vz+19.62*(height-.78)))
    duration = (vz+speed)/9.81
    duration_change = (duration*depart[2]+dh)/speed
    depth = x[4]*dt+(duration*depart[1]+vy*duration_change)/(1.+.055*max(0.,vy*duration))**2
    net_time = -y*(1.-.055*y)/max(vy,1.)
    delta = (-(1.-.11*y)*x[4]*dt-net_time*depart[1])/max(vy,1.)
    lift = dh+net_time*depart[2]+(vz-9.81*net_time)*delta
    base = B.estimate(x,z)[0]
    mat = np.vstack([.14*lift,.045*depth,radial,.02*depart,1.2*dt,.08*pose[3:],.3*pose[:3]])
    target = np.r_[.14*.12,.045*np.clip(.75-base,-.20,.20),np.zeros(len(mat)-2)]
    u = W.L.bounded(mat,target).reshape(10,5)
    return u,dict(role='lift',radius=float(np.linalg.norm(off)),net=H.forecast(x,z),
        lift=float(lift@u.ravel()),depth=float(base),change=float(depth@u.ravel()))


def branch(m,pt,k):
    a = W.S.M.WORLD[0][0]
    w,c = pt['windows'][k],pt['credit'][k]
    h = w['ticks'][9:11]
    x = h[1]['x']
    body = (h[1]['q'],h[0]['q'],h[1]['ref'])
    d,e = m.readout(D.C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
    assert e=={k:v for k,v in c['eligibility'].items() if k!='clock'}
    u,details = response(m,x,*body,d)
    case = dict(leg=k,arrival=W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
    state = W.O.save(a)
    results = []
    for sign in (0,1,-1):
        out = W.V.N.execute(case,state,h,d+sign*u,m.actor,True)
        out['net'] = any(e['kind']=='separation' and e.get('collider')=='net'
                         and w['t']<e['step'] for e in a.events)
        results.append(out)
    W.O.load(a,state)
    n = min(len(w['ticks'])-10,len(results[0]['tape']))
    t = w['t']+10
    assert n>0 and results[0]['tape'][:n]==pt['actions'][t:t+n] and results[0]['legal']==c['legal']
    return dict(case,**details,first=not k+pt['opening_count'],results=results)


def stats(rows):
    y = np.array([r['legal'] for r in rows])
    n = np.array([r['net'] for r in rows])
    first = np.array([r['first'] for r in rows])
    return dict(n=len(y),legal=y.sum(0).tolist(),saved=(~y[:,:1]&y).sum(0).tolist(),
        lost=(y[:,:1]&~y).sum(0).tolist(),opening=(y[:,:1]&~y&first[:,None]).sum(0).tolist(),
        clean=(y&~n).sum(0).tolist(),clips=n.sum(0).tolist())


def report():
    p = W.check()
    rows,files = [],{}
    cpu = 0.
    for c in sum(p['jobs'],[]):
        f = ROOT/W.V.path(c).name
        files[f.name] = _hash(f)
        z = _read(f)
        assert z['source']==c and z['protocol']==_hash(PLAN)
        cpu += z['cpu']
        for k,v,r in zip(c['legs'],c['signals'],z['rows'],strict=True):
            assert r['leg']==v['k']==k and r['radius']==v['radius'] and r['net']==v['pred'][0]
            assert r['results'][0]['net']==v['net']
            rows.append(dict(panel=v['n'],i=v['i'],j=v['j'],k=k,first=r['first'],fixed=r['net']<H.CUT,
                legal=[t['legal'] for t in r['results']],net=[t['net'] for t in r['results']]))
    s = stats(rows)
    panels = [stats([r for r in rows if r['panel']==j]) for j in range(4)]
    f = stats([r for r in rows if r['fixed']])
    advance = (s['legal'][1]>=s['legal'][0]+3 and s['lost'][1]<=1 and not s['opening'][1]
        and s['clips'][0]-s['clips'][1]>=4 and s['legal'][1]>s['legal'][2]
        and sum(v['clean'][1]>v['clean'][0] for v in panels)>=3)
    learned = advance and s['clean'][1]-s['clean'][0]>=f['clean'][1]-f['clean'][0]+2
    print(s,f,advance,learned)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,files=files,pooled=s,
        panels=panels,physical=f,advance=advance,learned=learned,cpu=cpu))


if __name__=='__main__':
    arg = sys.argv[1]
    with patch.multiple(W,ROOT=ROOT,PLAN=PLAN,branch=branch),patch.object(W.P,'Motor',D.Motor):
        globals()[arg]() if arg in ('design','report') else W.run(int(arg))
