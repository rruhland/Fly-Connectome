"""Hold the CL2073 player and the external releases fixed across response changes."""
from dataclasses import asdict
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import sys

import numpy as np

from . import joint_clock87 as rig, ready_images78 as study
from .joint_clock87 import ROOT,c,play
from .ready_images78 import delivery,app,ROLES,audit
from .ready_stance73_play import s,live

SETS={"signed":(None,None,"legacy"),"coupled":("coupled",.007602,"legacy"),
      "delayed":("coupled",.018370,"legacy"),"shared":("coupled",.007602,"desk_pitch")}


def settings(name):
    key,delay,tool=SETS[name]
    return dict(law=None if key is None else rig.body.bodies()[key],delay=delay,tool=tool)


def exchange(delay):
    ack=.0075 if delay is None else delay
    def issue(player,obs):
        request=player.predict(obs)
        u=np.rint(np.array(request.change)/s.session.TICK)
        ref=np.asarray(obs.ref)+u*s.session.TICK
        writes=bool(u.any())
        receipt=s.stream.Receipt(tuple(ref),obs.time+ack,writes,not writes,False,False,True)
        player.accept(receipt)
        return request,receipt
    return patch.object(s,"issue",issue)


def grade(world,check,dense,u,active):
    # Full tape reissue from the very start of the unobserved movement.
    reproduced=check.advance(u,dense=True)
    np.testing.assert_array_equal(reproduced,dense)
    extra=world.advance(np.repeat(u[:,-1:],15,axis=1))
    np.testing.assert_array_equal(extra,check.advance(np.repeat(u[:,-1:],15,axis=1)))
    row,=s.audit.measured(dense,u,active,extra)
    end=row["end"]
    hits=c.contacts(dense[:,:end])
    heights=play.lift.common_heights(dense[:,:end],c)
    row["clearance"]=heights
    for k,h in (("combined",.045),("combined50",.050),("small",.025)):
        row[k]=play.lift.streak(hits,heights,h)
    q=np.concatenate((np.zeros((1,5)),dense[0,:,-1,c.Q],extra[0,:,c.Q]))
    held=q[end:end+16]
    row["held_axes"]=np.abs(np.diff(held,axis=0)).sum(axis=0).tolist()
    coast=float(np.linalg.norm(np.diff(held,axis=0),axis=1).sum())
    if row["active"]:
        np.testing.assert_allclose(coast,row["coast"])
        start=row["start"]
        if end-start>=15:
            row["early"]=s.audit.motion(q[None,start:start+16])[0].tolist()
    row.update(coast=coast,observed_pitch=q[:,1:4].tolist())
    prep=world.pre[:,-1]
    row["prep"]=dict(settled=world.offset[0].tolist(),ref=world.neutral.tolist(),
           duration=len(prep)/30.,late_q=np.ptp(prep[-12:,2:5],axis=0).tolist(),
           late_face=float(np.ptp(prep[-12:,8])),
           held_face=float(np.ptp(np.r_[world.start[0,8],dense[0,:min(row["start"],6),:,8].ravel()])))
    return row


def play_one(p,kernel,view,setting,mechanics,actor):
    def world():
        return rig.Court(p,kernel,setting,**mechanics)
    arena=world()
    if mechanics["tool"] not in ("legacy","rigid"):
        spec=mechanics["tool"]
        if spec not in ("desk_pitch","mild","strong"):
            raise ValueError("non-shared moving camera requires independent pose")
        view=rig.Attached(view)
    sense=live.replay.Delivery(view,actor.vision)
    home=p[:5]+np.r_[0.,setting,0.]*s.session.TICK
    ref=home.copy()
    q0=np.r_[0.,arena.offset[0],0.]
    visible=arena.start
    u=np.zeros((1,s.STEPS,5))
    active=np.zeros((1,s.STEPS),dtype=bool)
    trace=live.guard.Trace()
    log,confirmed,rebounds,blocks=[],[],[],[]
    for j in range(s.STEPS):
        frames=sense.step(visible)
        q=p[:5]+np.rint(visible[-1,c.Q]+q0)*s.session.TICK
        obs=s.stream.Observation(float(visible[-1,c.TIME]),None,tuple(q),tuple(ref),
                                 tuple(home),None,sense.blade,frames,False,False,True)
        req,receipt=s.issue(actor,obs)
        if req.confirm:
            confirmed.append(j)
        if req.rebound:
            rebounds.append(j)
        trace.observe(obs,req,receipt)
        log.append([obs.time,list(obs.q),list(obs.ref),obs.blade,[asdict(f) for f in frames],
                    req.enabled,req.ended,req.reason])
        ref=np.asarray(receipt.issued)
        u[0,j]=np.rint((ref-home)/s.session.TICK)
        active[0,j]=req.enabled
        visible=arena.step(u[:,j],dense=True)[0]
        blocks.append(visible)
    r=grade(arena,world(),np.array(blocks)[None],u,active)
    reading=trace.reading()
    r.update(command=u[0].astype(int).tolist(),reading=live.records.bank.pack(reading),log=log,
             registered=sense.blade is not None,confirm=confirmed,rebounds=rebounds,
             reason=next((e[-1] for e in log if e[-2]),"timeout" if r["active"] else "waiting"),
             late=bool(r["active"] and r["hits"] and r["start"]/30>=r["hits"][0][3]),
             stance=np.asarray(setting).tolist())
    return r,reading


def panel(name):
    cfg=settings(name)
    fitted,params=app.weights()
    groups={k:[] for k in ROLES}
    t=process_time()
    n=0
    files=rig.sources()|{Path(__file__),app.learned.OUT,*(Path(m.__file__) for m in
          (study,app,app.memory,app.learned,audit))}
    with exchange(cfg["delay"]):
        for i in range(8):
            controllers={k:app.start(fitted,k) for k in ROLES}
            p,views,kernel=app.setup("desk",i)
            for j,x in enumerate(p):
                cache={}
                for k,(stage,motor) in controllers.items():
                    target=stage.propose()
                    before=motor.save()
                    initial=stage.save()
                    key=tuple(target),json.dumps(before,sort_keys=True)
                    if key not in cache:
                        actor=play.player(motor,params,target)
                        cache[key]=play_one(x,kernel,views(j),target,cfg,actor)
                        n+=1
                    row,reading=cache[key]
                    observed=play.deflection(row["log"],reading)
                    motor.update(reading)
                    stage.receive(observed,target)
                    groups[k].append(dict(row,i=i,j=j,before=before,after=motor.save(),trace=initial,
                        retained=stage.save(),measured_lateral=observed,
                        initial=play.initialization(target).tolist(),applied=None,error=[]))
            print(name,i,n,{k:sum(r["combined"]>=2 for r in v) for k,v in groups.items()},flush=True)
    record=dict(groups=groups,name=name,settings=SETS[name],unique=n,
                cpu=process_time()-t,pins=delivery.pins(files))
    delivery.store(ROOT/f"{name}.json.gz",record)


if __name__=="__main__":
    for mode in sys.argv[1:]:
        panel(mode)
