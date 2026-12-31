"""CL2023. Private training simulator, called only after a drop is complete."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import receipt_rehearsal as motor, receipt_court_panel as test
from .receipt_court_panel import active,sim

work=active.pilot.train.work
law=active.pilot.train.law
ROOT=Path("artifacts/cl2023_receipt_rehearsal")
PLAN=ROOT/"PROTOCOL.md"


def practice(state,k,seed,n=12,steps=42):
    rng=np.random.default_rng(seed)
    # Unoccupied release sampler. All synthetic optics are independent of
    # the evaluating world, as are tool, height, spin and response variability.
    task=work.d.draw(rng,n,steps,"broad")
    p=task.params
    p[:,106]=0.
    p[:,31:58]=1.
    p[:,144:]=0.
    level,slope,_,trust=state
    e=np.clip(.65+trust*(level-.65)+rng.normal(0.,.022+.030*(1.-trust),n),.47,.86)
    p[:,109]=e
    p[:,142:144]=0.
    # A linear restitution proxy on half the rows, a speed-dependent law
    # that approximates the same apparent level at 1.9 m/s on the rest.
    damping=np.linspace(.015,.85,61)
    ratio=np.array([test.worlds.earlier.ratio_at(x,.014) for x in damping])
    loose=(np.arange(n)%2==0)&(slope>0.)
    p[loose,142]=damping[np.argmin(abs(e[loose,None]-ratio),axis=1)]
    p[loose,143]=.014
    error=rng.normal(0.,1.,task.errors.shape)
    # Only the synthesized simulator receives the current fitted response.
    return task,error,np.broadcast_to(k,(n,3,3,11))


def rehearse(actor,response,seed):
    state=actor.estimate().values()
    w=motor.neighbors(state,actor.prior,actor.gains)
    np.testing.assert_array_equal(w[0],actor.weights())
    if not state[-1] or not response.valid:
        return w[0],w[0],dict(chosen=0,score=[])
    task,error,k=practice(state,sim.kernel(response.arm),seed)
    m=len(w)
    n=len(k)
    group=task.repeat(m)
    data=work.Pool(group,np.zeros(n*m),np.tile(error,(m,1)),np.repeat(w,n,axis=0),
                   np.zeros(n*m),np.tile(state,(n*m,1)))
    params,cues=active.coefficients("side")
    def goal(observation,gap,speed,ref,q,s):
        return law.target(params,observation,s)
    slot=test.Apparatus(np.tile(k,(m,1,1,1)))
    with patch.object(work,"c",slot):
        score=work.play(data,"follow",goal,cues=cues).reshape(m,n,-1)
    choice,gain=motor.choose(score)
    return w[0],w[choice],dict(chosen=choice,score=gain.tolist(),results=score.tolist())


def observe(model,row):
    # This benchmark has 60 control reads at 30 Hz, storing displacement
    # following each interval. The final control has no paired next reading.
    n=len(row["command"])
    q=np.rint(np.asarray(row["q"][:n]))
    t=np.arange(n)/30.
    issued=np.array(row["command"][:-1])[:,1:4]
    model.observe(t,q,t[:-1]+.015,issued)
