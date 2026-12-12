"""Change flight length with a bounded direct motor response to predicted landing."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt816_flight_history as V
from .tt4_transfer_trial import _read,_write,_hash

D,B = V.D,V.B
N,W,R = D.N,D.N.W,D.N.R
ROOT = Path('artifacts/tt818_landing_response')
PLAN = ROOT/'protocol.json'


def response(m,x,q,prev,ref,d):
    t,path,off,_ = W.feature(m,x,q,prev,ref,d)
    if np.linalg.norm(off)>=.070:
        return
    poses = m.mapper.predict(path)
    z = B.H.C.strike(np.array(x)[None],poses[None])[0]
    base = B.estimate(x,z)[0]
    if .23<=base<=1.31:
        return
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
    vx,vy,vz = z[18:21]
    height = x[2]+x[5]*z[0]-4.905*z[0]**2
    speed = np.sqrt(max(.04,vz*vz+19.62*(height-.78)))
    duration = (vz+speed)/9.81
    duration_change = (duration*depart[2]+(x[5]-9.81*z[0])*dt)/speed
    landing = x[4]*dt+(duration*depart[1]+vy*duration_change)/(1.+.055*max(0.,vy*duration))**2
    mat = np.vstack([.050*landing,radial,.020*depart,1.2*dt,.08*pose[3:],.3*pose[:3]])
    target = np.r_[.05*np.clip(.77-base,-.45,.45),np.zeros(len(mat)-1)]
    u = W.L.bounded(mat,target).reshape(10,5)
    return u,dict(role='long' if base>1.31 else 'short',depth=float(base),
                  change=float(landing@u.flatten()),radius=float(np.linalg.norm(off)))


def decode(m,w):
    a,b = w['ticks'][9:11]
    x,body = b['x'],(b['q'],a['q'],b['ref'])
    d,e = m.readout(D.C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
    u,s = response(m,x,*body,d)
    return d,e,u,s


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = V.ROOT/'rows.json.gz'
    assert _read(V.ROOT/'summary.json')['digest']==_hash(src)
    files = [Path(m.__file__) for m in (B,D,V,W,N,R,W.V,W.V.N)]
    files += [src,Path(__file__),V.PLAN,V.ROOT/'summary.json',B.H.MODEL]
    jobs = [[],[],[],[]]
    tasks = []
    rows = [v for v in _read(src) if not .23<=v['pred'][0]<=1.31]
    for n,name in enumerate(V.W.NAMES):
        for i in sorted({v['i'] for v in rows if v['panel']==name}):
            f,g = V.W.R.source(name,i)
            files.append(f)
            for j,p in enumerate(g['points']):
                legs = [v['k'] for v in rows if (v['panel'],v['i'],v['j'])==(name,i,j)
                        and v['k']+p['opening_count']<30]
                if legs:
                    tasks.append(dict(file=str(f),parent=24*n+i,panel=name,i=i,point=j,legs=legs,
                        cost=p['windows'][legs[-1]]['t']+400*len(legs)))
    for task in sorted(tasks,key=lambda c:-c['cost']):
        min(jobs[1:],key=lambda job:sum(c['cost'] for c in job)).append(task)
    _write(PLAN,dict(jobs=jobs,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='On all TT816 physical alerts inside first 30 attempts of TT806 '
        'and historical TT811, command replay through onset +10. One observed '
        'initial movement, predicted landing and linearized movement effect. '
        'Use the tangent of a drag-corrected landing coordinate accounting for '
        'shift in time of collision and departure velocity. Aim 45 cm toward middle '
        'while regularizing predicted radius, impact velocity, orientation and time. '
        'Direct bounded joint response, no action search. Compare both signs in '
        'native matched practice with changed tapes reissued. Historical conditions '
        'and real outcomes inspected. TT800 showed model misses on long shots. '
        'No nominal selection. No claim of online learning or new starts.',
        gate='Seek >=5 net gains with <=1 loss, zero opening wins spoiled, '
        '>=2 lateral net, better than opposite sign and positive on at least '
        'two panels. Do not narrow to a favored specific side after scoring.'))
    print(len(tasks),sum(len(t['legs']) for t in tasks),flush=True)


def report():
    with patch.object(N.E,'PANELS',V.W.NAMES),patch.multiple(N,PLAN=PLAN,ROOT=ROOT):
        N.report()
    s = _read(ROOT/'summary.json')
    s['advance'] = s['advance'] and s['pooled']['net']>=5
    print(s['advance'])
    _write(ROOT/'summary.json',s)


if __name__=='__main__':
    arg = sys.argv[1]
    with patch.multiple(W,ROOT=ROOT,PLAN=PLAN,decode=decode,branch=N.branch),patch.object(W.P,'Motor',D.Motor):
        globals()[arg]() if arg in ('design','report') else W.run(int(arg))
