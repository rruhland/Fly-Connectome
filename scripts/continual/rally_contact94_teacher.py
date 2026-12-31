"""CL2094. Turn paired public encoder changes into a fixed linear teaching response."""
from pathlib import Path
import numpy as np

from . import rally_contact94_pulse as pulse
from .rally_contact94_pulse import ROOT,trial,model,streams,save,checked,history

SKILL = ROOT/"motor.npz"
FIT = ROOT/"motor.json"
WIDTH = np.array([.023,.023,.48,.24,.28])


def sample(traces,time):
    i = np.arange(len(traces))
    j = np.clip(np.floor(time).astype(int),0,traces.shape[1]-2)
    return traces[i,j]+(time-j)[:,None]*(traces[i,j+1]-traces[i,j])


def ball(f,t):
    dt = (t/60.-f[2])[:,None]
    u = np.array(f[3:])
    a = [0.,0.,-9.81]-.13*np.linalg.norm(u)*u
    return [f[0],model.cam.PLANE,f[1]]+dt*(u+.5*a*dt),u+a*dt


def encounter(body,f,curves,t):
    p,b,a = np.split(model.basis(body,np.vstack([sample(curves,t+dt) for dt in (0.,-.70,.70)])),3)
    frame = model.triad(p)
    n = frame[:,2]
    x,v = ball(f,t)
    gap = x-p[:,:3]
    dist = np.einsum("ijk,ik->ij",frame,gap)
    velocity = (a[:,:3]-b[:,:3])*(30./.70)
    rotation = (model.triad(a)[:,2]-model.triad(b)[:,2])*(30./.70)
    drive = (velocity*n-gap*rotation).sum(1)
    speed = np.sum(v*n,axis=1)
    out = .90*v+n*(1.84*drive-1.77*speed)[:,None]
    distance = -np.expm1(-.54*.65)/.54
    aimed = ([0.,.71,.78+9.81*(.65-distance)/.54]-x)/distance
    return dist,speed-drive,out,aimed


def readout(body,z,p,entry):
    k,n = entry["t"],entry["n"]
    deviation = np.asarray(entry["delta"])
    curves = np.broadcast_to(p["q"][:n],(len(deviation)+1,n,5)).copy()
    curves[1:,k:] += deviation
    t = np.full(len(curves),z["contact"])
    dist,closing,_,_ = encounter(body,z["f"],curves,t)
    t -= np.clip(60.*(dist[:,2]-model.STEP)/np.minimum(-1.8,closing),-1.,1.)
    dist,_,out,aimed = encounter(body,z["f"],curves,t)
    residual = np.column_stack((dist[:,:2],out-aimed))
    # One fixed damped linear response from paired observed motion differences.
    dx = (residual[11:]-residual[1:11])/(2.*pulse.SIZE)
    weights = np.array([.066]*5+[.053]*5)
    a = -dx.T*weights/WIDTH[:,None]
    coeff = np.linalg.solve(a.T@a+.75*np.eye(10),a.T)
    return dict(matrix=coeff*weights[:,None]/WIDTH,error=residual[0],out=out[0],aimed=aimed[0],
                shift=t[0]-z["contact"],impulse=dx)


def teach(body,p,entry):
    z = model.label(body,p["x"],p["q"])
    if z is None or not entry["t"]+3.<z["contact"]<entry["n"]-.75:
        return None
    state = model.views(body,**p)["closure"]
    assert entry["t"]==state["k"]
    key,sign = model.key(body,state)
    effects = readout(body,z,p,entry)
    axes = np.tile([sign,1.,1.,1.,sign],2)
    flip = np.array([sign,1.,sign,1.,1.])
    coeff = axes[:,None]*effects["matrix"]*flip
    delta = np.clip(effects["error"][2:]*flip[2:],-2.,2.)
    return key,np.r_[delta,coeff.ravel()],effects


def run():
    files = {Path(__file__)}
    probes = checked(pulse.PULSES,files)
    body = trial.archive.ingredients(files)
    lookup = {tuple(r["index"]):r for r in probes["rows"]}
    bank = model.Map()
    rows = []
    for meta,p,*_ in streams("earlier",files):
        entry = lookup.get(tuple(meta["index"]))
        if entry is None:
            continue
        pair = teach(body,p,entry)
        if pair is None:
            continue
        key,effects,info = pair
        bank.add(key,effects)
        rows.append(dict(index=meta["index"],**info))
    with SKILL.open("xb") as out:
        np.savez_compressed(out,keys=bank.keys,values=bank.values)
    save(FIT,files|{SKILL},n=len(bank.keys),rows=rows)
    print("learned",len(rows),np.mean([r["out"] for r in rows],0),
          np.mean([r["aimed"] for r in rows],0),history.cpu())


if __name__=="__main__":
    run()
