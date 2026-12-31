"""Keep release positions fixed while the camera and joints follow each posture."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np
from . import ready_stance73_fit as learned
from .ready_stance73_fit import ROOT,delivery,memory,practice
from .ready_stance73_acquire import play

ROLES=("carry","legacy","frozen","first","opposite","earlier")
MODES=("desk","novel")


def weights():
    d=json.loads(learned.OUT.read_bytes())
    assert delivery.pins(map(Path,d["pins"]))==d["pins"]
    return d,np.load(play.MOTOR)["params"]


def setup(mode,i):
    if mode=="desk":
        return play.practice.prepare("proxy-same",i)
    if mode!="novel":
        raise ValueError(mode)
    rng=np.random.default_rng(2073800+i)
    read=rng.uniform
    s=play.sample.dev.cameras
    draw=play.practice.bank.generate(2073900+i,1,6,1.,True)
    p=draw.params[0].copy()
    # A persistent within-installation drop bias as well as different releases.
    p[:,116]+=read(-.008,.008)
    p[:,119]+=read(-.047,.047)
    p[:,117]+=read(-.014,.025)
    jitter=read(.0002,.0024)
    lens=replace(s.SIDE,shutter_s=read(.016,.032),age_s=read(.032,.062),
                  process_s=.00481,jitter_s=jitter,skip_probability=read(.04,.18),
                  drop_probability=read(0.,.035),noise_px=read(.3,1.01))
    wrist=replace(s.WRIST,age_s=read(.031,.058),jitter_s=jitter*.85,
                   drop_probability=read(.01,.083))
    rig=replace(s.optics.Rig(),table_f=read(541.,586.),wrist_f=read(231.,265.),
                table_at=(read(.474,.506),read(-.067,-.027),read(.141,.165)))
    def view(j):
        return s.Cameras(2074000+i*6+j,mode="proxy",side=lens,wrist=wrist,rig=rig)
    return p,view,draw.kernels[0]


def start(data,k):
    return memory.Memory(data,k),play.live.prior.player("curve")


def play_offer(stage,controller,params,p,kernel,sense):
    target=stage.propose()
    before=controller.save()
    trace=stage.save()
    initial=play.initialization(target)
    row,received=play.play(p,kernel,sense,controller,params,target)
    measured=play.deflection(row["log"],received)
    controller.update(received)
    stage.receive(measured,target)
    row.update(before=before,after=controller.save(),trace=trace,retained=stage.save(),
               measured_lateral=measured,initial=initial.tolist(),applied=None,error=[])
    return row


def run(mode):
    if mode not in MODES:
        raise ValueError(mode)
    t=process_time()
    files=play.sources()|{Path(__file__),Path(learned.__file__),learned.OUT,learned.PLAN,
                           Path(memory.__file__),Path(practice.__file__)}
    count=8 if mode=="desk" else 24
    data,params=weights()
    groups={k:[] for k in ROLES}
    for i in range(count):
        agents={k:start(data,k) for k in ROLES}
        p,sense,kernel=setup(mode,i)
        for j,a in enumerate(p):
            for k,(stage,controller) in agents.items():
                r=play_offer(stage,controller,params,a,kernel,sense(j))
                r.update(i=i,j=j)
                groups[k].append(r)
                if j==0 and k in ("frozen","first","opposite"):
                    assert groups["carry"][-1]["command"]==r["command"]
        print(mode,i,{k:[sum(r["combined"]>=n for r in rows) for n in (1,2,3)]
                            for k,rows in groups.items()},round(process_time()-t,1),flush=True)
    delivery.store(ROOT/(mode+".json.gz"),dict(groups=groups,rooms=count,pins=delivery.pins(files),
                                               cpu=process_time()-t))


if __name__=="__main__":
    run(sys.argv[1])
