"""CL2101. One direct joint-state teacher over public prior practice."""
from pathlib import Path
import numpy as np

from . import rally_pressure01_fit as fit
from .rally_pressure01_fit import stage,ROOT,live,save,history

PLAN=ROOT/"DISTILL.md"
BANK=ROOT/"prior.npz"
TRAINED=ROOT/"acquisition.json"
NOISE=np.array([.056,.051,.052,.26,.39,.53,.13,.10,.12,.13,.12])


def inertial(s,f):
    x,side=fit.canonical(s,f)
    # The reference can be several control intervals ahead of the encoder.
    # Carry measured velocity, but avoid assuming upward movement at the
    # free velocity when the proximal arm is already close to its stop.
    arm=s["q"]
    forecast=arm+np.array([.48,2.,1.1,.45,.42])*s["dq"]
    forecast+=np.clip(s["lag"],-.4,.4)*[.26,.07,.35,.19,.20]
    low=np.clip(-1.65*(arm[1:3]+.90),0.,1.)
    forecast[1:3]-=low*[.060,.031]
    x[6:]=live.pose(side,forecast)
    return x,side


def practice(body,files):
    rng=np.random.default_rng(210101)
    keys=[]
    for panel in stage.PRACTICE:
        for _,p,*_ in stage.stream(panel,files):
            t=fit.eye.label(body,p["x"],p["q"])
            for k in stage.WINDOWS:
                s=live.read(body,p,k)
                if s is None:
                    continue
                for f in ([s["g"],t["f"]] if t else [s["g"]]):
                    a,side=inertial(s,f)
                    keys.append(a)
    init=np.asarray(keys)
    angles=np.repeat(init,10,axis=0)
    angles+=rng.normal(size=angles.shape)*NOISE
    x=np.vstack((init,angles))
    use=(x[:,0]>=0.)&(x[:,0]<.54)&(x[:,1]>.72)&(x[:,1]<1.56)&(
        x[:,2]>6./60.)&(x[:,2]<40./60.)&(x[:,4]<-1.50)
    return x[use]


def acquire():
    files={PLAN,Path(__file__),history.CUTS}
    body,maps,lag,data=fit.ingredients(files)
    limits=np.array(history.read(history.CUTS)["limits"])
    x=practice(body,files)
    print("training",len(x),round(history.cpu(),2),flush=True)
    chunks=[]
    for i in range(0,len(x),96):
        chunks.append(fit.solve(body,limits,data,x[i:i+96]))
        if i%1920==0:
            print(i,round(history.cpu(),2),flush=True)
    z,cost,support,pace=[np.concatenate(a) for a in zip(*chunks)]
    with BANK.open("xb") as f:
        np.savez(f,x=x,z=z,cost=cost,support=support,pace=pace)
    files.add(BANK)
    save(TRAINED,files,count=len(x),cost=np.percentile(cost,[10,50,90]),
         practice=len(data[0]),lag=lag.n,limits=limits)
    print("done",np.median(cost),round(history.cpu(),2))


if __name__=="__main__":
    acquire()
