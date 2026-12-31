"""CL1983. Use a paired, delayed optical observation and original global bounds."""
from pathlib import Path
import gzip
import json
from time import process_time
import sys

import numpy as np
from . import drift_practice_score as coach, field_session_score as sim
from .drift_practice_score import ROOT,train,motor,pilot,c,audit

PLAN=ROOT/"PAIR.md"
ROLES=("desk","posture","posture_reset","posture_reverse","static","fixed")


class Player(sim.session.Session):
    def __init__(self,w,bias):
        super().__init__(w,"strict")
        self.bias=np.array(bias)
        if self.bias.shape!=(3,) or not np.isfinite(self.bias).all() or np.max(abs(self.bias))>20:
            raise ValueError("invalid pitch offset")

    def predict(self,obs):
        opening=self.zero is None
        out=super().predict(obs)
        if opening:
            assert not out.enabled
            # The known preparation reference counts against global travel.
            self.home[1:4]-=self.bias*sim.session.TICK
        return out

    def infer(self,ref,rate,q,dq,cue):
        return motor.response(self.weights,self.bias[None],ref[None],rate[None],q[None],dq[None],
                              np.array([cue.height]),np.array([cue.speed]))[0]


def optical(trace):
    """Take only fresh accepted measurements at both endpoints of the drift estimate."""
    gap=[];right=[];active=[]
    for h,x,enabled,fresh in trace:
        gap.append(np.inf if h is None else h)
        right.append(x if fresh and x is not None else np.nan)
        active.append(enabled)
    signal,seen=motor.index(*(np.asarray(x)[None] for x in (gap,right,active)))
    return float(signal[0]),bool(seen[0])


def run(p,w,bias,view):
    arm=Player(w,bias)
    origin=np.asarray(p[:5])
    world,setup,cost=pilot.prepare(p[None],bias[None])
    start=world.start[0]
    data=start[None]
    ref=origin+sim.session.TICK*setup[0,110:115]
    initial=tuple(ref)
    logs=[];evidence=[]
    for k in range(60):
        frames=view.step(data)
        q=origin+np.rint(data[-1,c.Q])*sim.session.TICK
        obs=sim.stream.Observation(float(data[-1,c.TIME]),None,tuple(q),tuple(ref),initial,None,view.blade,
                                   frames,False,False,True)
        req,ack=sim.issue(arm,obs)
        cue=req.cue
        evidence.append([None if cue is None else cue.height,None if cue is None else cue.lateral,
                         bool(req.enabled),req.reason=="new exposure"])
        ref=np.asarray(ack.issued)
        u=np.rint((ref-origin)/sim.session.TICK)
        data=world.step(u[None],dense=True)[0]
        logs.append((data,u,req.enabled))
    blocks,commands,flags=(np.array(v)[None] for v in zip(*logs))
    pilot.safe(commands,flags,setup[:,110:115])
    extra=world.advance(np.repeat(commands[:,-1:],15,axis=1))
    blocks[:,:,:,c.Q]-=start[c.Q]
    extra[:,:,c.Q]-=start[c.Q]
    row,=audit.measured(blocks,commands-setup[:,None,110:115],flags,extra)
    s,seen=optical(evidence)
    row.update(bias=bias.tolist(),prepare=float(cost[0]),travel=float(np.max(abs(commands))),
               signal=s,seen=seen,evidence=evidence,commands=commands[0].tolist())
    return row


def study(kind,index):
    t=process_time()
    w=train.initial()
    models={k:np.load(train.path(k))["weights"] for k in train.MODES}
    image=kind=="mjpg"
    if kind not in ("proxy","mjpg") or index not in (0,1):
        raise ValueError((kind,index))
    first,second,labels=train.draw(198390+index,96,60,lively=bool(index))
    roles=("posture","posture_reset") if image else ROLES
    rows={k:[] for k in ("first",*roles)}
    for i in range(8 if image else 96):
        seed=1983980+index*500+i
        def view(k):
            return sim.view(seed+200*k,bool(i%2),kind)
        history=run(first.params[i],w,np.zeros(3),view(0))
        s=history["signal"]
        history.update(sign=int(labels[i,0]),cause=int(labels[i,1]),changed=bool(i%2))
        rows["first"].append(history)
        for role in roles:
            a,b=coach.choose(role,w,models,np.array([s]))
            reply=run(second.params[i],a[0],b[0],view(1))
            rows[role].append(reply)
        if i%12==11 or image:
            print(i,history["seen"],[r[-1]["power"] for r in rows.values()],round(process_time()-t,2),flush=True)
    groups={}
    for group,sign in (("all",None),("toward",1),("opposite",-1),("absent",0)):
        selected=[i for i,r in enumerate(rows["first"]) if sign is None or r["sign"]==sign]
        if selected:
            groups[group]={k:audit.summary([r[j] for j in selected]) for k,r in rows.items()}
    for name,r in groups["all"].items():
        print(name,r["armed"],r["powers"],r["runs"],np.round(r["measured"][2:],2),flush=True)
    paths=pilot.sources()|{Path(__file__),PLAN,coach.OUT,train.BANK,train.LEARN,
              *[train.path(k) for k in train.MODES],
              *[Path(m.__file__) for m in (train,coach,motor,sim,sim.cam,sim.cam.optics,sim.stream,
                                            sim.session,sim.field_vision)]}
    output=dict(summary=groups,rows=rows,cpu=process_time()-t,pins=pilot.pins(paths))
    with (ROOT/f"{kind}-{index}.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(output,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    for arg in sys.argv[2:] or ("0","1"):
        study(sys.argv[1],int(arg))
