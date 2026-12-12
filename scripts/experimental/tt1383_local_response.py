"""Transport small command changes forward through the fitted motor response."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import tt1381_motor_readout as E, tt1360_coupled_lift as Q, tt1211_pitch_mentor as M
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1383_local_response')
PLAN = ROOT/'protocol.json'
P = Q.P
standard = Q.compare


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(Q.PLAN)
    files = [Path(__file__),Path(E.__file__),Path(M.__file__),Q.PLAN,Q.ROOT/'summary.json',
             E.B.MODEL,E.B.PLAN,E.B.ROOT/'summary.json',ROOT.parent/'tt1382_measure_response/summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='TT1360 targets and scoring. Change only the response estimate '
        'and geometric tangent for the eight commands. At control eight use the '
        'ordinary drive currently provided by the policy and public body. Carry '
        'the local effect of each command forward through the TT1380 fixed '
        'motor model, current gain and actuator bounds. No reverse pass, '
        'rollout search, later optics or reward in the response estimate. '
        'Original training included successes and failures on other launch IDs. '
        'Use the same gate and also check achieved vertical velocity against TT1360.')
    _write(PLAN,p)


def propagate(s,u,model):
    """Return next state and its local forward map on state and reference increment."""
    a,b,w = model
    scale = E.B.H.SCALE
    z = np.r_[s,u]/scale
    h = np.tanh(z@a+b)
    dv = np.r_[1.,z,h]@w
    local = (w[1:21]+(a*(1.-h*h))@w[21:]).T/scale
    q,v,lag,dr = np.split(np.eye(20),4)
    op = np.vstack([q+local,local,lag+dr-local])
    return np.r_[s[:5]+dv,dv,s[10:]+u-dv],op


class Lift:
    def __init__(self,limits,gain):
        self.stride,self.lo,self.hi = [r[:5] for r in limits]
        self.gain = gain
        self.arm = Q.pose.Arm()
        self.model = E.compressed()

    def impulse(self,state,drive):
        coeff = np.zeros((15,40))
        pose = [np.zeros((6,40))]
        for j,d in enumerate(drive):
            ref = state[:5]+state[10:]
            rate = d-self.gain@state
            goal = ref+self.stride*np.clip(rate,-.8,.8)
            dr = np.clip(goal,self.lo,self.hi)-ref
            du = np.eye(5,40,5*j)-self.gain@coeff
            change = du*(self.stride*(abs(rate)<.8))[:,None]
            stop = (goal<self.lo)|(goal>self.hi)
            change[stop] = -(coeff[:5]+coeff[10:])[stop]
            state,op = propagate(state,dr,self.model)
            coeff = op@np.vstack([coeff,change])
            slope = self.arm.tangent(state[:5])
            slope[3:] *= np.sign(self.arm.pose(state[:5])[0,4])
            pose.append(slope@coeff[:5])
        return np.stack(pose)

    def read(self,x,q):
        state,drive = self.start
        np.testing.assert_array_equal(state[:5],q[:5])
        cross = x[0]+x[3]*(-1.51-x[1])/x[4]
        depth = -1.58+min(.14,.7*cross**2)
        h = int(np.clip(round(60*(depth-x[1])/x[4]),3,8))
        path = self.impulse(state,drive)
        center = (.5*(path[h]+path[h-1]))[[0,1,2,3,5]]
        velocity = 30*(path[h]-path[h-2])[:3]
        scale = np.array([.012,.022,.010,.060,.040,.4,.5,.23])
        op = np.vstack([center,velocity])/scale[:,None]
        rhs = np.zeros((len(Q.TARGETS),8))
        rhs[:,[4,7]] = Q.TARGETS/scale[[4,7]]
        edits = np.linalg.solve(op@op.T+.45**2*np.eye(8),rhs.T).T@op
        edits /= np.maximum(1.,np.max(abs(edits),axis=1,keepdims=True)/.55)
        return h,edits.reshape(-1,8,5)


def prefix(m,w,mem,tape):
    m.pre = w['pre']
    move = P.T.Select(m,mem)
    prev = np.array(m.pre[-1]['q'])
    for j,tick in enumerate(w['ticks'][:9]):
        q,ref = np.array(tick['q']),np.array(tick['ref'])
        command = move.step(j,tick['x'],q,prev,ref,m.limits)
        assert command.tolist()==tape[j]
        if j==8:
            base = M.raw(move,j)
            assert base is not None and len(base)>=8
            return Q.body.body(q,prev,ref),base[:8].copy()
        prev = q


def compare(sim,m,lift,r,c):
    w,tape,mem = Q.X.initial(r)
    if Q.eligible(r['onset'],w['ticks'][8]['x']):
        lift.start = prefix(m,w,mem,tape)
    return standard(sim,m,lift,r,c)


def run(slot):
    with patch.multiple(Q,ROOT=ROOT,PLAN=PLAN,Lift=Lift,compare=compare):
        Q.run(slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
