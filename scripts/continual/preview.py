"""CL126. Optical preparation with delayed supervision from the trigger packet."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import preview_capture as cap, high_window as prior, windup, face_map as face
from .preview_capture import b,ROOT,LEAD,PLAN,_read,_write,digest

ROLES = ('ordinary','project','refresh','online','future')


def cue(x):
    return x is not None and x[4]<-.85 and x[1]<=.15


def project(packet):
    x = np.array(packet,dtype=float,copy=True)
    for _ in range(18):
        if x[1]<-.49:
            break
        for _ in range(4):
            a = -.13*np.linalg.norm(x[3:])*x[3:]
            a[2] -= 9.81
            x[:3] += (x[3:]+a/480)/240
            x[3:] += a/240
            if x[2]<.78 and x[5]<0:
                x[2] = 1.56-x[2]
                x[3:] *= [.88,.88,-.87]
    return x


class Correction:
    def __init__(self):
        self.a = np.eye(7)
        self.b = np.zeros((7,6))
        self.count = 0

    def key(self,x):
        return np.r_[1.,(np.asarray(x)-[0.,.12,1.4,0.,-4.,-1.])/[.3,.1,.2,1.,1.,2.]]

    def predict(self,x,raw):
        return raw + self.key(x)@np.linalg.solve(self.a,self.b)

    def observe(self,x,raw,actual):
        key = self.key(x)
        self.a += np.outer(key,key)
        self.b += np.outer(key,actual-raw)
        self.count += 1


def prepare(pre,original,limits,memory,goal,actual):
    # The fifth arm alone sees the future. Refresh holds the initial branch.
    seq = [t['x'] for t in pre]
    assert not cue(seq[0])
    j = next(i for i,x in enumerate(seq) if cue(x))
    x = seq[j]
    raw = project(x)
    adjusted = memory.predict(x,raw)
    goals = [goal(v) for v in (raw,raw,adjusted,actual)]
    stride,lo,hi = limits[:,:5]
    u = np.tile(original,(len(ROLES),1,1))
    now = np.tile(pre[j]['ref'][:5],(len(goals),1))
    active = np.array([g[0] for g in goals])
    intended = np.stack([g[1] for g in goals])
    for i in range(j,len(seq)):
        if cue(seq[i]) and active[1]:
            g = goal(project(seq[i]))
            if g[0]:
                intended[1] = g[1]
        u[1:,i][active] = np.clip((intended[active]-now[active])/stride,-.8,.8)
        now = np.clip(now+stride*u[1:,i],lo,hi)
    features = dict(lead=len(seq)-j,raw=raw,adjusted=adjusted,actual=actual,active=active,
                    targets=intended,packet=x,count=memory.count)
    memory.observe(x,raw,actual)
    return u,features


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long,tt2054_live_policy as F
    from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as opt
    start = process_time()
    source = ROOT/f'cuts-{slot}.json'
    check = face.ROOT/'checks.json'
    for f in (source,check):
        assert all(digest(k)==v for k,v in _read(f)['pins'].items())
    files = {Path(__file__),PLAN,source,check,face.DATA,F.BANK,body.MODEL}
    files.update(Path(o.__file__) for o in (cap,prior,prior.a,prior.old,windup,b,b.stand,face,face.w,face.w.transfer.t,
                                      s.D,s.A,s.C,long,F,F.Q.K,F.Q.T,F.Q.L,F.W.M,body,opt))
    with np.load(source.with_suffix('.npz')) as f,np.load(face.DATA) as z,np.load(F.BANK) as y:
        d,trained,bank = dict(f),dict(z),dict(y)
    setup = s.L.setup
    with patch.object(s.L,'setup',lambda _:setup(core)):
        arena,m,sim,stock = b.stand.setup(s)
    limits = m.limits
    arm = body.Arm()
    center = float(np.pi/2-np.arctan2(*arm.coef[-2:,1][::-1]))
    arm.coef[:3,0] += b.stand.DELTA
    model = face.encode(arm,trained['keys'],trained['strokes'])
    def stroke(x):
        f = opt.flight(x)
        return f[1]>1.04,face.actions(model,f,center,limits)[0][1]
    def goal(x):
        use,z = stroke(x)
        return use,np.clip(z[:5]-6*z[5:10],*limits[1:,:5])
    rows = []
    with (s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(arena),
          patch.object(prior.a,'extended',prior.old.extended),patch.object(prior.old,'LEAD',LEAD),
          patch.object(windup,'LEAD',LEAD)):
        for i,k,p in cap.points(files):
            if i in (0,21):
                memory = Correction()
            w = p['windows'][k]
            tick = w['ticks'][0]
            x = np.array(tick['x'])
            original = np.array(p['actions'][w['t']-LEAD:w['t']])[:,:5]
            prefix,h = prepare(w['pre'],original,limits,memory,goal,x)
            if i not in d['i']:
                continue
            n, = np.flatnonzero(d['i']==i)
            args = (np.zeros_like(m.actor.gain),d['q'][n],d['prev'][n],d['ref'][n],limits[0])
            c = long.P.cache._Cut(d['state'][n],bool(d['received'][n]),args)
            latch = bool(d['latch'][n])
            u = np.pad(prefix,((0,0),(0,32),(0,0)))
            _,state = windup.measure(arena,sim,c,latch,u)
            np.testing.assert_allclose(state[0],np.r_[tick['q'][:5],tick['ref'][:5]],atol=1.e-9,rtol=0.)
            high,z = stroke(x)
            np.testing.assert_allclose(z,trained['values'][i,1],atol=1.e-11,rtol=0.)
            for j,v in enumerate(state):
                t = dict(x=x,q=v[:5],ref=v[5:])
                u[j,LEAD:] = face.motion(v[5:],limits,z[None])[0] if high else F.gesture(t,limits,bank,1)
            assert abs(u).max()<=.8+1.e-10
            out,check_state = windup.measure(arena,sim,c,latch,u)
            np.testing.assert_array_equal(check_state,state)
            obs = prior.a.measure(s,arena,sim,c,latch,u)
            np.testing.assert_array_equal(out['legal'],obs['survived'][:,4])
            assert obs['survived'][0,4]==trained['win'][i,2]
            assert high==trained['active'][i]
            rows.append(dict(index=i,launch=p['card']['id'],u=u,state=state,**h,**obs))
            print(i,h['lead'],obs['survived'].all(1).astype(int),flush=True)
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    arena.close()
    stock.close()


if __name__=='__main__':
    cap.batch(run,'trial')
