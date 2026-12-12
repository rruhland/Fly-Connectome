"""Control depth in free flight with a repeated stable pole, measuring public history only."""
from pathlib import Path
import sys

import numpy as np
from . import tt1070_wrist_switch as B, tt1071_unseen_switch as H
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1095_depth_feedback')
PLAN = ROOT/'protocol.json'
M,W = B.M,B.W


def target_y(center,point,velocity,flight):
    """Set both closed-loop poles of the depth/velocity map to one half."""
    return point+.25*(center-point+velocity*flight)


class Damped(M.Oscillator):
    """TT1069, changing only the goal on the axis coupled to blade height."""
    def update(self,x):
        super().update(x)
        if len(self.h)>=4:
            p,v = M.T.ballistic(self.h[-10:],self.g)
            t = M.T.crossing(p,v,self.center[2]+.026,self.g)
            point = p[1]+v[1]*t
            flight = 2*np.sqrt(2*self.g*self.rise)/self.g
            self.center[1] = target_y(self.center[1],point,v[1],flight)

    def step(self,x,q,ref):
        center = self.center[1]
        try:
            return super().step(x,q,ref)
        finally:
            self.center[1] = center


def restore(m,state):
    m.e,m.g,m.bias,m.trials = state['e'],state['g'],np.array(state['bias']),state['trials']
    assert m.state()==state
    return m


def inspect(z,limits,cls=M.Oscillator):
    """Reconstruct each actual command. The diagnosis uses no physical impact data."""
    model = restore(cls(limits,W.CENTER,W.RISE),z['before'])
    estimates,missing,clipped = [],[],[]
    for i,(packet,u) in enumerate(zip(z['history'],z['trial']['actions'],strict=True)):
        x,q,ref = [None if v is None else np.array(v) for v in packet]
        command = model.step(x,q,ref)
        assert command.tolist()==u
        if i and x is None:
            missing.append(i)
        if np.max(abs(command))>=.35:
            clipped.append(i)
        if model.last is not None:
            at,point,tilt,speed,aim = model.last
            estimates.append([i,point[1]-W.CENTER[1],tilt[1],model.memory[-1][2]-model.memory[0][2]])
    assert model.state()==z['after']
    rows = np.array(estimates)
    start = max(0,len(z['history'])-60)
    recent = rows[rows[:,0]>=start]
    y = np.array([x[4] for x,q,r in z['history'] if x is not None])
    return dict(ticks=len(z['history']),missing=missing,saturated=clipped,
                recent_saturated=[i for i in clipped if i>=start],
                recent_missing=[i for i in missing if i>=start],
                peak_depth_mm=float(abs(recent[:,1]).max()*1000),
                tilt_mrad=float(np.max(abs(recent[:,2]))*1000),
                blade_drop_mm=float(-np.min(recent[:,3])*1000),
                lever=float(model.lever),velocity_p99=float(np.percentile(abs(y),99)))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    jobs = sorted([*B.ROOT.glob('*.json.gz'),*H.ROOT.glob('*.json.gz')])
    files = [Path(__file__),Path(M.__file__),Path(M.T.__file__),B.PLAN,H.PLAN,*jobs,
             M.T.A.MODEL,M.T.C.MODEL,Path(M.T.A.__file__)]
    _write(PLAN,dict(jobs=list(map(str,jobs)),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Descriptive analysis after observing the TT1070 and TT1071 outcomes. '
        'Reconstruct every original command from the recorded public observations and '
        'the corresponding earlier online state. Record missing optical samples, '
        'absolute depth velocity, command clipping and inferred blade changes. '
        'Compare the final second of each record, including the short incomplete '
        'seconds. Use only table tennis data in the body and collision models.'))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    w = W.BounceWorld()
    limits = w.limits
    w.close()
    rows = []
    for f in p['jobs']:
        z = _read(Path(f))
        row = inspect(z,limits)
        rows.append(dict(f=f,view=z['view'],profile=z['profile'],score=z['trial']['score'],
                         capped=z['censored'],**row))
        print(Path(f).name,len(row['missing']),len(row['saturated']),round(row['blade_drop_mm'],1))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
