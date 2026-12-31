"""CL2073. Responsive projection, actual absolute feedback and paired action replay."""
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import ready_stance73_bank as bank, whole_drive69_live as source
from .ready_stance73_bank import stance,ROOT,practice,delivery,sim,c,lift
from .return_cycle65_live import sample,live

PRACTICE=ROOT/"PRACTICE.md"
MOTOR=practice.bank.prior.previous.MOTOR
s=live.s


class Actor(sample.trial.Session):
    """Run the original rate readout, adding the absolute braking envelope."""
    def infer(self,ref,rate,q,dq,cue):
        u=super().infer(ref,rate,q,dq,cue)
        return stance.rates.bound(u,ref+self.stance,rate)


def player(agent,params,setting):
    side,cues=live.coefficients("side")
    obj=Actor(agent.weights(),side,agent.estimate().values(),cues=cues,empty=None)
    obj.attach(params,0.)
    obj.noise=0.
    obj.stance=np.copy(setting)
    obj.vision=live.replay.Optics("paired")
    return obj


def initialization(target):
    # One hypothetical supervised move from rest. Useful only to account for
    # travel, speed, direction changes and delay. Never use an optical trigger.
    if np.shape(target)!=(3,) or (np.abs(target)>24).any() or np.any(np.rint(target)!=target):
        raise ValueError("invalid target")
    u=np.zeros(3)
    v=np.zeros(3)
    path=[u]
    for _ in range(40):
        # Approach in small continuous steps, allowing the next stop.
        left=target-u
        want=np.sign(left)*np.minimum(3,np.ceil(abs(left)*.4))
        v=np.clip(want,v-2,v+2)
        u=u+v
        path.append(u)
        if np.all(u==target) and not np.any(v):
            return np.array(path)
    raise ValueError("unattainable target")


def play(p,kernel,pair,agent,params,setting):
    learner=player(agent,params,setting)
    world=stance.Court(p,kernel,setting)
    sense=live.replay.Delivery(pair,learner.vision)
    start=world.start[0]
    step=s.session.TICK
    home=p[:5]+np.r_[0.,setting,0.]*step
    feedback=np.r_[0.,world.offset[0],0.]
    u=np.zeros((1,s.STEPS,5))
    ref=home.copy()
    visible=start[None]
    trace=live.guard.Trace()
    log,confirmed,rebounds,blocks=[],[],[],[]
    active=np.zeros((1,s.STEPS),dtype=bool)
    for j in range(s.STEPS):
        frames=sense.step(visible)
        q=p[:5]+np.rint(visible[-1,c.Q]+feedback)*step
        obs=s.stream.Observation(float(visible[-1,c.TIME]),None,tuple(q),tuple(ref),
                    tuple(home),None,sense.blade,frames,False,False,True)
        req,receipt=s.issue(learner,obs)
        if req.confirm:
            confirmed.append(j)
        if req.rebound:
            rebounds.append(j)
        trace.observe(obs,req,receipt)
        log.append([obs.time,list(obs.q),list(obs.ref),obs.blade,[asdict(f) for f in frames],
                        req.enabled,req.ended,req.reason])
        ref=np.asarray(receipt.issued)
        u[0,j]=np.rint((ref-home)/step)
        active[0,j]=req.enabled
        visible=world.step(u[:,j],dense=True)[0]
        blocks.append(visible)
    extra=world.advance(np.repeat(u[:,-1:],15,axis=1))
    dense=np.array(blocks)[None]
    r,=s.audit.measured(dense,u,active,extra)
    reading=trace.reading()
    r.update(command=u[0].astype(int).tolist(),reading=live.records.bank.pack(reading),log=log,
             registered=sense.blade is not None,confirm=confirmed,rebounds=rebounds,
             reason=next((e[-1] for e in log if e[-2]),"timeout" if r["active"] else "waiting"),
             late=bool(r["active"] and r["hits"] and r["start"]/30>=r["hits"][0][3]),
             stance=np.asarray(setting).tolist())
    if r["active"]:
        with patch.object(sample.dev.delivery.sim,"Court",lambda a,b:stance.Court(a,b,setting)):
            sample.dev.audit(p,kernel,r,dense)
    else:
        # A translated but motionless position yields angular roundoff when
        # expressed as a displacement. No comparison to a relative zero.
        assert not u.any() and r["end"]==0
        check=stance.Court(p,kernel,setting)
        np.testing.assert_array_equal(dense,check.advance(u,dense=True))
        assert c.contacts(dense).tolist()==r["hits"]
        q=np.concatenate((np.zeros((1,5)),dense[0,:,-1,c.Q],extra[0,:,c.Q]))
        np.testing.assert_allclose(q,0.,rtol=0.,atol=1.e-10)
        r.update(clearance=[],combined=0,combined50=0,held_axes=[0.]*5,
                 observed_pitch=q[:,1:4].tolist())
    r["small"]=lift.streak(r["hits"][:len(r["clearance"])],r["clearance"],.025)
    return r,reading


def sources():
    return bank.sources()|practice.bank.prior.sources()|{PRACTICE,MOTOR,Path(__file__),
        *(Path(m.__file__) for m in (source,practice,sample,sample.dev,sample.trial,
             practice.bank,live,s,s.audit,live.guard,s.session,s.stream,live.replay,sample.dev.cameras))}


def deflection(log,reading):
    """Use side observations from a completed prefix only, including failed attempts."""
    if reading is None:
        return None
    arc=reading.arcs[0]
    if not arc[2]:
        return None
    t0=arc[3]
    marks=[]
    for t,q,ref,blade,frames,enabled,ended,reason in log:
        if ended:
            break
        if blade is None:
            continue
        for f in frames:
            if f["ball"] is None or f["face"] is None or not f["stamp"]<=f["processed"]<=t:
                continue
            x=(f["ball"][0]-blade[0])*.076/blade[2]
            marks.append((f["stamp"]-t0,x))
    if len(marks)<4:
        return None
    t,x=np.array(marks).T
    def speed(i):
        if i.sum()<2 or np.ptp(t[i])<.023:
            return None
        v=t[i]-t[i].mean()
        return float(x[i]@v/(v@v))
    before=speed((t<-.016)&(t>-.139))
    after=speed((t>.016)&(t<.134))
    if before is None or after is None:
        return None
    return [before,after]


def opportunity(h):
    z=h["combined"]
    return [z,int(len(h["clearance"])>=3 and z>0),h["measured"][2],h["coast"]]
