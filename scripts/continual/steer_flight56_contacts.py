"""CL2056. Offline separation of matched physical contact locations after the trial."""
from time import process_time
import json
import numpy as np
from . import steer_flight56_transfer as play
from .steer_flight56_transfer import ROOT,delivery,T

c = play.bank.dev.c
ROLES = ("ordinary","current","learned","zero","swapped")


def encounters(rows,drops,kernel):
    tape = np.asarray([row["command"] for row in rows])
    court = delivery.sim.Court(np.asarray(drops),kernel)
    states = court.advance(tape,dense=True)
    output = np.full((len(rows),3,4),np.nan)
    for i,row in enumerate(rows):
        assert c.contacts(states[i]).tolist()==row["hits"]
        trace = states[i,:row["end"]].reshape(-1,26)
        impacts = trace[trace[:,c.CLOSING]>0]
        assert len(impacts)==len(row["clearance"])
        for k,x in enumerate(impacts[:3]):
            normal = x[c.NORMAL]
            rel = x[c.BALL]-x[c.FACE]
            plane = rel-normal*(normal@rel)
            output[i,k] = (plane[1],x[c.RADIUS],x[c.LIFT],row["clearance"][k][1])
    return output*1000.


def matched(data):
    n,visits,methods,counts,_ = data.shape
    assert n%2==0 and visits==T and methods==len(ROLES)
    x = data[:,1:].reshape(n//2,2,T-1,methods,counts,4).transpose(0,2,1,3,4,5)
    test = x.reshape(-1,2,methods,counts,4)
    result = {}
    for k in range(counts):
        both = np.isfinite(test[:,:,:,k,:]).all(axis=(1,2,3))
        subset = test[both,:,:,k]
        metrics = {}
        for j,role in enumerate(ROLES):
            if len(subset):
                difference = abs(subset[:,0,j,0]-subset[:,1,j,0])
                means = subset[:,:,j,1:].mean((0,1))
                metrics[role] = dict(spread_mm=float(difference.mean()),radius_mm=float(means[0]),
                                     lift_mm_s=float(means[1]),common_mm=float(means[2]))
        result[k+1] = dict(offered=len(test),retained=len(subset),metrics=metrics)
    return result


def run():
    t = process_time()
    data = delivery.read(play.path("fresh"))
    roster = play.roster("fresh")
    tensors = []
    for i,(_,p,law,_) in enumerate(roster):
        rows = [data["rows"][data["histories"][key][i][j]["row"]] for j in range(T) for key in ROLES]
        features = encounters(rows,np.repeat(p,len(ROLES),axis=0),law)
        tensors.append(features.reshape(T,len(ROLES),3,4))
    result = matched(np.array(tensors))
    with (ROOT/"contacts.json").open("x") as f:
        json.dump(dict(study="CL2056",contacts=result,cpu=process_time()-t),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()
