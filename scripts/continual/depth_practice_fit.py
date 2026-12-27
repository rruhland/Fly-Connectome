"""CL1881. Rehearse equal and opposite position shifts during the learned lift."""
from pathlib import Path
import numpy as np

from . import depth_practice as skill, rim_authority as probe, rim_authority_setup as setup
from .rim_authority_setup import pair, films, sessions

ROOT = Path("artifacts/cl1881_depth_practice")
FIT = ROOT/"fit.json.gz"
ANCHOR = np.zeros((3,skill.N))
ANCHOR[:,0] = probe.DEPTH


def inputs():
    return [ROOT/"PROTOCOL.md",Path(__file__),setup.BANK,Path(skill.__file__),Path(setup.__file__),
            Path(probe.__file__),Path(pair.common.base.motion.__file__),
            Path("scripts/continual/action_identity.cjs"),Path("scripts/continual/delayed_contacts.cjs")]


def due(e):
    if e["switch"] is None:
        return None
    t = e["r"]["start"]+e["switch"]
    h,s,_ = e["cycle"][0]
    return min(len(e["tape"])-1,t+int(np.round((1-h)*s)))


def exercise(e,w,play):
    p, = e["p"]
    j = due(e)
    assert j is not None and j>0
    n = len(w)
    x = np.concatenate((e["x"][None],skill.command(e,w,1),skill.command(e,w,-1)))
    u,q = play(p,e,x,np.repeat(e["state"][None],len(x),axis=0))
    pair.common.validate(e,u)
    np.testing.assert_array_equal(e["tape"],u[0])
    read = np.floor(q/skill.STEP+.5)*skill.STEP
    change = read-read[0]
    y = skill.target(change[:,j])
    sign = np.repeat([1,-1],n)
    depth = y[1:,0]*sign
    height = y[1:,1]
    pitch = change[1:,j].sum(1)
    speed = skill.target(change[1:,j]-change[1:,j-1])[:,1]
    errors = np.abs(depth-4.)+.65*abs(height)+.35*abs(pitch)+.65*abs(speed)
    # Only own observed position, issued motion, and the common unmodified exercise.
    _,turns,rapid,tail = pair.common.base.motion.motion(e,read,u)
    a,b = e["r"]["start"],e["stop"]
    jerk = np.mean(np.diff(u[:,a-1:b,1:4],n=3,axis=1)**2,axis=(1,2))
    cost = .8*turns+.45*rapid+.25*tail+.08*jerk
    total = errors+cost[1:]-cost[0]
    return np.stack([total,depth,abs(depth-4.),abs(height),abs(pitch),abs(speed),
                     turns[1:],rapid[1:],tail[1:]]).reshape(9,2,n)


def learn(batch,play):
    rng = np.random.default_rng(188100)
    best = center = ANCHOR
    scale = np.tile([1.5,.9,1.,.5,.6,.6],(3,1))
    sigma = scale
    log = []
    for epoch in range(36):
        noise = rng.normal(size=(18,3,skill.N))*sigma
        w = np.concatenate(([ANCHOR,best,center],center+noise,center-noise)).clip(-8.,8.)
        stats = np.stack([exercise(e,w,play) for e in batch])
        average = stats.mean(axis=(0,2))
        loss = .65*average[0]+.35*stats[:,0].max(axis=1).mean(0)
        order = np.argsort(loss,kind="stable")
        elite = w[order[:6]]
        best = elite[0]
        center = .25*center+.75*elite.mean(0)
        sigma = np.maximum(.05*scale,.6*sigma+.4*elite.std(0))
        log.append(dict(ordinary=average[:,0],best=average[:,order[0]],loss=loss[order[0]],cpu=pair.cpu()))
        if epoch%6==0:
            print(epoch,log[-1],flush=True)
    return best,log


def main():
    batch = [e for d,e,r in setup.batch() if d["name"]=="original" and e["switch"] is not None]
    assert len(batch)==22
    with pair.runtime() as (play,_):
        w,log = learn(batch,play)
    sessions.base.write(FIT,dict(w=w,log=log,cpu=pair.cpu(),pins=films.src.pins(inputs())))


if __name__=="__main__":
    main()
