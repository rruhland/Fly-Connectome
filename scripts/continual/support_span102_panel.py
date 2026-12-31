"""Locked new installations. Grip moves with the arm and lens, flex after the lens."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import sys

import numpy as np

from . import support_span102 as study, desk_physics_challenge as earlier
from .support_span102 import ROOT, panel, play, delivery, rig, c, bank, pilot

PLAN = ROOT/"TRANSFER.md"
LOCK = ROOT/"manifest.json"
SEED = 210210
NROOMS, NDROPS = 32, 6
ROLES = ("original", "wide", "partial", "ideal", "rigid", "viscous", "minus", "plus",
         "original_frozen", "wide_frozen")
COUNT = {"proxy":(NROOMS,NDROPS,ROLES), "mjpg":(8,3,ROLES[:2])}
camera = play.sample.dev.cameras


@dataclass(frozen=True)
class Gripper(camera.optics.Rig):
    """Render the actual flexed blade but keep the lens before the virtual hinge."""
    def wrist(self, frame):
        x,y,n = frame.rotation.T
        s = frame.flex/.22
        b = np.sqrt(1.-s*s)
        normal = n*b+y*s
        tangent = y*b-n*s
        center = self.face(frame)-normal*frame.flex-tangent*(.22*(b-1.))
        return super().wrist(replace(frame,base=center,rotation=np.column_stack((x,tangent,normal)),
                                     flex=0.))


def installation(i):
    rng = np.random.default_rng([SEED,i])
    u = rng.uniform
    # Cross response, lens speed, recoil, flex and arrival families.
    high = (i//2)%2
    delayed = (i//4)%2
    fast = (i//8)%2
    spin = (i//16)%2
    w = u(18.,24.)
    zeta = u(.08,.14) if high else u(.19,.28)
    mode = [float(w),float(w*zeta/np.sqrt(1.-zeta*zeta)),u(.52,.73) if high else u(.25,.40)]
    clock = study.Clock(u(.0135,.0185) if delayed else u(.0068,.0098),
                        u(.001,.003),int(rng.integers(17)))
    cam = replace(Gripper(),table_at=(u(.471,.507),u(-.067,-.024),u(.138,.174)),
                  table_aim=(-1.,u(-.018,.018),u(-.094,-.065)),table_f=u(543.,583.),
                  wrist_aim=(u(-.027,.027),1.,u(.41,.49)),wrist_f=u(227.,269.))
    side = replace(camera.SIDE,period_s=u(.030,.033) if fast else u(.033,.039),
                   age_s=u(.031,.044) if fast else u(.044,.059),process_s=.00481,
                   jitter_s=u(.0005,.0023),skip_probability=u(.041,.131),
                   drop_probability=u(.003,.036),noise_px=u(.35,.89),
                   shutter_s=u(.017,.031),quality=int(rng.integers(79,92)))
    wrist = replace(camera.WRIST,period_s=u(.031,.037),age_s=u(.031,.06),jitter_s=u(.0005,.0023),
                    skip_probability=u(.037,.116),drop_probability=u(.004,.05),shutter_s=u(.016,.031))
    base = u(-21.,-10.) if spin else u(-7.,8.)
    angle = u(-.7,1.5) if spin else u(1.8,5.7)
    coefficient = u(.565,.68)
    friction = u(.12,.27)
    body = ("coupled","omit_49","omit_50","coupled")[(i+i//4+i//16)%4]
    drops = [dict(position=[u(-.011,.011),u(-.009,.016),u(.175,.263)],
                  velocity=[u(-.04,.04),u(-.147,.022),0.],
                  spin=base+u(-4.,4.),phase=int(rng.integers(17)),seed=SEED*100+10*i+j)
             for j in range(NDROPS)]
    return dict(i=i,mode=mode,clock=asdict(clock),lens=asdict(cam),side=asdict(side),
                wrist=asdict(wrist),angle=angle,e=coefficient,mu=friction,body=body,
                drops=drops,high=high,delayed=delayed,fast=fast,spin=spin)


def view(room,drop,sensor):
    seed = drop["seed"]
    pair = camera.Cameras(seed,mode=sensor,rig=Gripper(**room["lens"]),
                          side=camera.Camera(**room["side"]),wrist=camera.Camera(**room["wrist"]))
    if sensor == "mjpg":
        return panel.queue.Latest(play.sample.reviewed.IMAGES.Render(pair,seed,"drop"))
    return pilot.sensor(panel.queue.Latest(pair),True)


def world(room,speed,drop,role):
    name = role.split("_")[0]
    tilt = room["angle"]+{"minus":-1.,"plus":1.}.get(name,0.)
    law = (("constant","speed"),("disk","both"))[room["i"]%2][speed]
    elastic,damping,recoil = earlier.law_at(law,room["e"])
    xs = np.array([[0.,1.,tilt,drop["spin"],0.,room["mu"],elastic,damping,recoil]])
    p, = play.sample.fitted.parameters(xs,drop["position"],drop["velocity"])
    mode = study.support(room["mode"],"wide" if name in ("minus","plus","viscous") else name,
                         damping_exponent=0. if name == "viscous" else .5)
    clock = replace(study.Clock(**room["clock"]),phase=drop["phase"])
    config = dict(law=bank.ARMS[room["body"]],delay=clock.delay,tool="desk_pitch")
    return study.configure(p,mode,clock), config, clock


def manifest():
    dependencies = study.files()|{PLAN,Path(__file__),Path(earlier.__file__),
                                    Path(camera.__file__).with_name("desk_marks.py"), ROOT/"pilot.json.gz"}
    with LOCK.open("x") as f:
        json.dump(dict(rooms=[installation(i) for i in range(NROOMS)],count=COUNT,
                       pins=delivery.pins(dependencies)),f,indent=1,allow_nan=False)
        f.write("\n")


def run(sensor):
    import cv2
    cv2.setNumThreads(1)
    t = process_time()
    history = json.loads(LOCK.read_bytes())
    assert delivery.pins(map(Path,history["pins"])) == history["pins"]
    assert history["count"] == json.loads(json.dumps(COUNT))
    rooms,n,roles = COUNT[sensor]
    practice,old,weights = panel.load()
    kernel = play.practice.bank.prior.kernels()[0]
    groups = {key:[] for key in roles}
    # Suppress CL2087's shared lens wrapper. Each sensor reverses only the hinge.
    with patch.object(rig,"library",study.library),patch.object(rig,"Attached",lambda view:view):
        for room in history["rooms"][:rooms]:
            i = room["i"]
            for speed in (0,1):
                agents = {key:panel.Agent("carry",practice,old) for key in groups}
                for j,drop in enumerate(room["drops"][:n]):
                    for key,actor in agents.items():
                        p,config,clock = world(room,speed,drop,key)
                        r,commands = study.play_one(actor,weights,key.endswith("frozen"),p,kernel,
                                                    view(room,drop,sensor),config,clock)
                        if key=="original":
                            original = commands,r["stance"],r["end"]
                        fixed = study.rescore(p,kernel,config,*original)
                        if key.endswith("frozen") and j==0:
                            assert r["action"] == groups[key.split("_")[0]][-1]["action"]
                        groups[key].append(dict(r,i=i,j=j,speed=speed,fixed=fixed["score"]))
            print(sensor,i,{key:sum(r["score"]>=2 for r in data) for key,data in groups.items()},
                  round(process_time()-t,2),flush=True)
    delivery.store(ROOT/(sensor+".json.gz"),dict(groups=groups,cpu=process_time()-t,
                                                 pins=delivery.pins({LOCK})))


if __name__=="__main__":
    for option in sys.argv[1:]:
        if option == "lock":
            manifest()
        else:
            run(option)
