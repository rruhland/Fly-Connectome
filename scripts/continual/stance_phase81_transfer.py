"""Fresh paired simulation. The arm receives no roster labels or venue settings."""
from dataclasses import replace
import json
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import stance_phase81_score as pilot
from .stance_phase81_score import app,phase,delivery,ROOT

PLAN=ROOT/"TRANSFER.md"
OUT=ROOT/"summary.json"
ROOMS=36


def setup(label,i):
    if label!="transfer" or not 0<=i<ROOMS:
        raise ValueError("Unknown simulation")
    rng=np.random.default_rng(2081100+i)
    u=rng.uniform
    optics=phase.sample.dev.cameras
    config=np.tile([40.,1.,u(-3.,6.),u(-18.,18.),i%4,u(.11,.29),u(.59,.67),0.,0.],(8,1))
    # Match the same nuisance draw count for all three families.
    high,damping,recoil=u(.735,.81),u(.22,.42),u(.002,.032)
    if 12<=i<24:
        config[:,7:9]=[damping,recoil]
    if i>=24:
        config[:,6]=high
    config[:,3]+=u(-4.,4.,8)
    sign=np.array([1.,1.,1.,1.,-1.,-1.,1.,1.])
    pos=np.column_stack([u(-.016,.016,8),u(-.023,.023,8)+sign*u(-.009,.009),
                          u(.167,.258,8)])
    vel=np.column_stack([u(-.055,.055,8),u(-.092,.092,8)+sign*u(-.049,.049),
                         np.zeros(8)])
    p=phase.sample.fitted.parameters(config,pos,vel)
    original=phase.bank.prior.kernels()[(i//4)%3]
    held=phase.bank.dynamics.profile(2081200+i,"test")
    kernel=original+u(.42,.93)*(held-original)

    def lens():
        jitter=u(.00025,.002)
        side=replace(optics.SIDE,age_s=u(.030,.060),shutter_s=u(.016,.032),
                     process_s=.00481,jitter_s=jitter,skip_probability=u(.035,.17),
                     drop_probability=u(.0,.034),noise_px=u(.3,.96))
        wrist=replace(optics.WRIST,age_s=u(.029,.057),shutter_s=u(.014,.030),
                      jitter_s=.9*jitter,skip_probability=u(.045,.18),
                      drop_probability=u(.01,.066),noise_px=u(.3,.86))
        rig=replace(optics.optics.Rig(),table_at=(u(.47,.51),u(-.065,-.024),u(.14,.168)),
                    table_f=u(540.,590.),wrist_f=u(230.,266.),
                    wrist_at=(u(-.008,.008),u(-.201,-.178),u(.038,.047)))
        return dict(side=side,wrist=wrist,rig=rig)
    start,changed=lens(),lens()
    def camera(j):
        return optics.Cameras(2081300+8*i+j,mode="proxy",**(changed if j in (4,5) else start))
    return p,camera,kernel


def sources():
    return {Path(__file__),PLAN,pilot.PILOT,*pilot.sources()}


def read_pilot():
    data=json.loads(pilot.PILOT.read_bytes())
    assert delivery.pins(map(Path,data["pins"]))==data["pins"]
    assert pilot.advance(data["panels"])==data["advance"] and any(data["advance"].values())
    return data


def run():
    read_pilot()
    app.run("transfer",ROOMS,setup,sources())


def score():
    t=process_time()
    earlier=read_pilot()
    files=sources()
    result,groups,cpu=pilot.run("transfer",files)
    for key,keep in (("before",lambda r:r["j"]<4),("shift",lambda r:r["j"] in (4,5)),
                    ("restored",lambda r:r["j"]>=6),("soft",lambda r:r["i"]<12),
                    ("damped",lambda r:12<=r["i"]<24),("lively",lambda r:r["i"]>=24)):
        result[key]=pilot.inspect({k:[r for r in rows if keep(r)] for k,rows in groups.items()})["all"]
    tests={}
    for k in ("frozen","earlier"):
        a,b,c=result["all"]["pairs"][k]["combined"][:3]
        tests[k]=b["net"]>=4 and b["omitted"]>0 and a["net"]>=0 and c["net"]>=0
    first=result["later"]["pairs"]["first"]["combined"]
    tests["further_updates"]=first[1]["net"]>0 and first[2]["net"]>=0
    tests["desk"]=earlier["panels"]["desk"]["all"]["pairs"]["earlier"]["combined"][1]["net"]>=0
    candidate,old=[result["all"]["data"][k] for k in ("carry","earlier")]
    tests.update(jerk=candidate["measured"][2]<=1.05*old["measured"][2],
                 turns=candidate["measured"][3]<=1.05*old["measured"][3],
                 travel=candidate["coast"]<=1.05*old["coast"])
    elapsed=cpu+earlier["cpu"]+process_time()-t
    print(tests,elapsed,flush=True)
    with OUT.open("x") as f:
        json.dump(dict(transfer=result,criteria=tests,cpu=elapsed,pins=delivery.pins(files)),
                  f,separators=(",",":"),allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    for arg in sys.argv[1:]:
        {"run":run,"score":score}[arg]()
