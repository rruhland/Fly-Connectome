"""Isolate the observation of a rotating grip from the physical blade's response."""
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch

import numpy as np

from . import measured_posture90_panel as panel
from .measured_posture90_panel import bank,play,delivery,trial,queue,c

ROOT=Path("artifacts/cl2093_blade_feedback")
PLAN=ROOT/"PROTOCOL.md"
ORIG=("coupled","shared")
EXTRA={"detached":"desk_pitch","translation":"desk_shift","rigid":"rigid"}
ROLES=("carry","neutral")
rig=trial.rig


def tangent(n):
    x,y,z=n.T
    length=np.hypot(x,z)
    return np.column_stack((-y*x/length,length,-y*z/length))


def rigid_camera(rows,turn):
    """Synthetic sensor only. Reconstruct the corresponding unbent gripper."""
    x=np.copy(rows)
    h=x[:,18,None]
    s=h/.22
    b=np.sqrt(1.-s*s)
    n=x[:,9:12]
    if turn:
        n=n*b+tangent(n)*s
    x[:,6:9]-=n*h+tangent(n)*(.22*(b-1.))
    x[:,9:12]=n
    x[:,18]=0.
    return x


def sensor(camera,turn):
    stream=camera.camera._streams[1]
    if not stream.wrist or stream.full is not None or "_circle" in vars(stream):
        raise ValueError("expected fresh wrist projections")
    native=stream._circle
    stream._circle=lambda rows:native(rigid_camera(rows,turn))
    return camera


def run(name,models):
    t=process_time()
    practice,old,weights=models
    groups={k:[] for k in ROLES}
    tool=EXTRA[name]
    files=bank.sources()|{PLAN,Path(__file__),Path(panel.__file__),panel.fit.OUT,
             Path(panel.reader.__file__),Path(panel.app.memory.__file__),Path(trial.audit.__file__),
             Path(trial.audit.audit.audit.__file__)}
    original=rig.Court
    def world(*args,**kwargs):
        return original(*args,**dict(kwargs,tool=tool))
    for i in range(8):
        p,k,make,cfg=panel.source("shared",i)
        players={role:panel.Agent(role,practice,old) for role in ROLES}
        with (trial.exchange(cfg["delay"]),patch.object(rig,"Court",world),
              patch.object(rig,"Attached",lambda x:sensor(x,name=="detached"))):
            for j,params in enumerate(p):
                for role,h in players.items():
                    target=h.pose.propose()
                    backup=h.motor.save()
                    trace=h.pose.save()
                    r,received=trial.play_one(params,k,make(j),target,cfg,
                                         play.player(h.motor,weights,target))
                    audit,u=trial.audit.audit.audit.reissue(r["log"],play.player(h.motor,weights,target))
                    assert r["command"]==u and audit==received
                    input=h.commit(r,received,target)
                    groups[role].append(dict(r,**input,i=i,j=j,before=backup,trace=trace))
        print(name,i,[sum(r["combined"]>=2 for r in rows) for rows in groups.values()],
              round(process_time()-t,1),flush=True)
    delivery.store(ROOT/(name+".json.gz"),dict(groups=groups,name=name,pins=delivery.pins(files),
                                               cpu=process_time()-t))


if __name__=="__main__":
    models=panel.load()
    for name in EXTRA:
        run(name,models)
