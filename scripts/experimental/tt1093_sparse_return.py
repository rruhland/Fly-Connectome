"""Recover a direct phase estimate from sparse wrist observations."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt1092_camera_delay as A,tt1095_depth_feedback as D
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1093_sparse_return')
PLAN = ROOT/'protocol.json'
M,V,G,W,P = A.M,A.V,A.G,A.W,A.P


class Damped(D.Damped):
    def update(self,x):
        self.t -= self.age
        try:
            super().update(x)
        finally:
            self.t += self.age


class Sparse(Damped):
    """At 30 Hz, use the first two observations to engage the motor."""

    def update(self,x):
        if x is None:
            return
        j = self.t-self.age
        if len(self.h)>=2:
            p,v = M.T.ballistic(self.h[-6:],self.g)
            dt = (j-self.h[-1][0])/60
            residual = x[2]-(p[2]+v[2]*dt-.5*self.g*dt**2)
            if v[2]-self.g*dt<-.4 and (residual>.014 or x[5]>.25):
                # Keep the earlier descending velocity clear of any mixed
                # image spanning contact. Locate reversal between samples.
                t = M.T.crossing(p,v,self.center[2]+.026,self.g)
                i = int(np.clip(round(self.h[-1][0]+60*t),self.h[-1][0],j))
                self.before = (v[2]-self.g*t,p,i)
                self.h = []
        self.h.append([j,*x[:3]])
        if len(self.h)==4 and self.before is not None:
            self.adapt()
        if len(self.h)==6:
            z = np.asarray(self.h)
            g = -2*np.polyfit((z[:,0]-j)/60,z[:,3],2)[0]
            if 5<g<15:
                self.g += .5*(g-self.g)
        if len(self.h)<2:
            return
        p,v = M.T.ballistic(self.h[-6:],self.g)
        speed = np.sqrt(2*self.g*self.rise)
        h = self.center[2]+.026
        t = M.T.crossing(p,v,h,self.g)
        down = max(.5,self.g*t-v[2])
        point = p[:2]+v[:2]*t
        desired = (self.center[:2]-point)/(2*speed/self.g)
        desired[1] = .25*(desired[1]+v[1])
        tilt = np.clip((desired-v[:2])/(speed+down)+self.bias,-.075,.075)
        self.last = j/60+M.T.crossing(p,v,h+self.lever*tilt[1],self.g),point,tilt,down,speed

    def step(self,x,q,ref):
        # Parent supplies only phase, encoder integration and action readout.
        if self.start is None:
            return M.Oscillator.step(self,x,q,ref)
        self.t += 1
        self.memory.append(self.arm.pose(q)[0])
        self.update(x)
        if self.last is not None:
            at,point,tilt,speed,aim = self.last
            phase = self.t/60+self.delay-at
            omega = np.pi*self.g/aim
            impulse = np.clip((aim-self.e*speed)/(1+self.e),-.04,.38)
            wave = impulse/omega*np.sin(np.clip(phase*omega,-np.pi,np.pi/2))
            cmd = np.r_[np.clip(point[0]-self.center[0],-.05,.05)*.5,
                        tilt[0],tilt[1]+wave/self.lever]
            self.drive = self.start+self.inverse@cmd
        self.trim = np.clip(.985*self.trim+.015*(ref[:5]-q[:5]),-.009,.009)
        u = (np.clip(self.drive+self.trim,self.lo,self.hi)-ref[:5])/self.stride
        return np.r_[np.clip(u,-.35,.35),0.]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(A.PLAN)['pins']
    files = [Path(__file__),Path(A.__file__),Path(D.__file__),A.PLAN,A.ROOT/'summary.json']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,profiles=P.CONFIRM,seeds=_read(A.PLAN)['seeds'],cap=420,
        roles=['damped','sparse'],delay=2,period=2,
        method='Historical TT1092. Keep timestamps. Damped uses the TT1095 '
        'depth objective. Sparse also uses two sightings for first motion, '
        'estimates impact time before updating restitution, splits on a '
        'large vertical residual and uses six pictures for gravity. '
        'Same command law, no fitted bounce checkpoint.',
        gate='At least four of six survivors at seven seconds to attempt '
        'new drops. Require two more survivals than depth alone to '
        'attribute substantial gains to sparse observations.'))


def run(profile):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    with G.longer_neck():
        w = V.WristWorld(view='wrist',physics=A.asdict(P.PROFILES[profile]))
        guard = G.audit.audit_cad()
    try:
        for i,seed in enumerate(p['seeds']):
            for role,cls in zip(p['roles'],[Damped,Sparse],strict=True):
                f = ROOT/f'{profile}-{role}-{i}.json.gz'
                if not f.exists():
                    m = cls(w.limits,W.CENTER,W.RISE)
                    z = A.episode(w,m,p,seed,'stamped')
                    z.update(profile=profile,role=role,protocol=_hash(PLAN))
                    _write(f,z)
                z = _read(f)
                t = z['trial']
                print(profile,role,i,t['score'],t['ticks'],t['reason'],flush=True)
                with patch.object(A,'ROOT',ROOT):
                    A.audit(f,guard)
    finally:
        w.close()


def report():
    from unittest.mock import patch
    with patch.multiple(A,ROOT=ROOT,PLAN=PLAN):
        A.report()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
