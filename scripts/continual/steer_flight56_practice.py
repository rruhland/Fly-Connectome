"""CL2056. Paired practice and sensitivity of measured-coordinate readouts."""
from time import process_time
from unittest.mock import patch
import numpy as np
from . import steer_flight56 as aim, adaptive_drift52_fit as previous
from .steer_flight56_bank import ROOT,load,policy


class Grade(previous.previous.Grade):
    def finish(self,command,joints):
        old = super().finish(command,joints)
        columns = [old]
        for contact in (2,3):
            _,common,speed,radius = self.peaks[:,contact].T
            seen = (speed!=0.)|(radius!=0.)
            columns += [np.where(seen,radius,.080),common,speed,seen]
        return np.column_stack(columns)


def play(data,parameters,signal,trace=False):
    def frame(n,kind,cues):
        assert n==len(signal) and kind=="follow" and cues=="side"
        return aim.Frame(parameters,signal)
    with patch.object(previous.fast.motor,"Frame",frame),patch.object(previous.previous,"Grade",Grade):
        raw = previous.play(data,np.zeros(policy.DIM),np.zeros_like(data.context),trace=trace)
    values = raw[0] if trace else raw
    # CL2052 appends motion statistics after Grade.finish. Retain its original order.
    ordered = np.column_stack([values[:,:6],values[:,-2:],values[:,6:-2]])
    return (ordered,*raw[1:]) if trace else ordered


def pilot():
    t = process_time()
    data = load("pilot")
    signal = data.context[:,1]
    zero = np.zeros(aim.DIM)
    control = previous.play(data,np.zeros(policy.DIM),data.context,trace=True)
    initial,issued,_ = play(data,zero,signal,trace=True)
    np.testing.assert_array_equal(control[1],issued)
    np.testing.assert_array_equal(control[0],initial[:,:8])
    tests = [zero]
    for index in (4,):
        for part in ([-1.,-1.,-1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]):
            for scale in (-6.,6.):
                p = zero.copy()
                p.reshape(-1,3)[index] = np.asarray(part)*scale
                tests.append(p)
    evaluated = []
    for k,v in enumerate(tests):
        x = play(data,v,signal)
        evaluated.append(x)
        print(k,v.reshape(-1,3)[4],[(x[:,1]>=n).sum() for n in (1,2,3)],
              x[:,[8,9,12,13]].mean(0).round(4),flush=True)
    with (ROOT/"pilot.npz").open("xb") as f:
        np.savez_compressed(f,tests=tests,values=evaluated,signal=signal,cpu=process_time()-t)


if __name__=="__main__":
    pilot()
