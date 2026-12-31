"""CL2062. Practice and grade lateral steering with paired tool flex."""
from time import process_time
from unittest.mock import patch
import numpy as np

from . import lift_space62 as aim, steer_flight56_fit as old
from .lift_space62_bank import ROOT,load,policy

previous = old.practice.previous


def play(data,params,signal,steer,trace=False):
    def frame(n,kind,cues):
        assert n==len(signal) and kind=="follow" and cues=="side"
        return aim.Frame(steer,signal,params)
    with patch.object(previous.fast.motor,"Frame",frame), patch.object(previous.previous,"Grade",old.practice.Grade):
        raw = previous.play(data,np.zeros(policy.DIM),np.zeros_like(data.context),trace=trace)
    values = raw[0] if trace else raw
    ordered = np.column_stack([values[:,:6],values[:,-2:],values[:,6:-2]])
    return (ordered,*raw[1:]) if trace else ordered


def pilot():
    start = process_time()
    data = load("pilot")
    steer = old.models()["learned"]
    prior = data.context[:,1]
    zero = np.zeros(aim.DIM)
    ref = old.practice.play(data,steer,prior,True)
    baseline = play(data,zero,prior,steer,True)
    for k in (0,1):
        np.testing.assert_array_equal(ref[k],baseline[k])
    settings = [zero]
    for feature in (1,2,7,8,9,12):
        for step in (-2.,2.):
            v = zero.copy()
            v.reshape(-1,2)[feature] = step*np.array([1.,.5])
            settings.append(v)
    scores = []
    for k,v in enumerate(settings):
        a = play(data,v,prior,steer)
        print(k,[(a[:,1]>=j).sum() for j in (1,2,3)],a[:,[6,7,9,10,13,14]].mean(0).round(4),
              round(process_time()-start,2),flush=True)
        scores.append(a)
    with (ROOT/"pilot.npz").open("xb") as f:
        np.savez_compressed(f,tests=settings,scores=scores,cpu=process_time()-start)


if __name__=="__main__":
    pilot()
