"""CL2102. Secondary mechanical counterfactual with a gripper-side wrist camera."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import sys

import numpy as np

from . import support_span102_panel as validation
from .support_span102_panel import ROOT, play, panel, study, camera, delivery, rig

SHIFT = .025
PIVOT = .220
RADIUS = .076
ROLES = ("original","short","original_frozen","short_frozen","unchanged","fixed_drop")
LOCK = ROOT/"overhang_manifest.json"
PLAN = ROOT/"OVERHANG.md"


def response():
    original = PIVOT**2+RADIUS**2/4
    short = (PIVOT-SHIFT)**2+RADIUS**2/4
    return 1./np.sqrt(.30+.70*short/original)


@lru_cache(maxsize=1)
def library():
    compile_cpp = rig.blade.compile_source

    def shorter(code):
        src = rig.earlier.once(code,".220,true,true}",f"{PIVOT-SHIFT:.17g},true,true}}")
        return compile_cpp(src)

    with patch.object(rig.blade,"compile_source",shorter):
        return study.library.__wrapped__()


def slide(room,params,role):
    lens = camera.optics.Rig(**room["lens"])
    if role.startswith("original"):
        return lens,params
    moved = params.copy()
    # Last local +y link in the 13-vector basis. Orientation is unchanged.
    moved[5+2*9] -= SHIFT
    before,normal = play.stance.pose(params[None])
    after,n = play.stance.pose(moved[None])
    np.testing.assert_array_equal(normal,n)
    change = after[0]-before[0]
    frame = camera._rotation(normal[0])
    lens = replace(lens,table_at=tuple(lens.table_at-change),
                   wrist_at=tuple(lens.wrist_at-frame.T@change))
    if role == "fixed_drop":
        moved[115:118] -= change
    if role != "unchanged":
        moved[128:130] *= response()
    return lens,moved


def view(room,drop,lens):
    pair = camera.Cameras(drop["seed"],mode="proxy",rig=lens,side=camera.Camera(**room["side"]),
                          wrist=camera.Camera(**room["wrist"]))
    return panel.queue.Latest(pair)


def manifest():
    rooms = [validation.installation(32+2*j+j%2) for j in range(16)]
    with LOCK.open("x") as f:
        json.dump(dict(rooms=rooms,roles=ROLES,pins=delivery.pins({validation.LOCK,Path(__file__),PLAN})),
                  f,indent=1,allow_nan=False)
        f.write("\n")


def run():
    t = process_time()
    validation_pins = json.loads(validation.LOCK.read_bytes())["pins"]
    assert delivery.pins(map(Path,validation_pins)) == validation_pins
    data = json.loads(LOCK.read_bytes())
    assert delivery.pins(map(Path,data["pins"])) == data["pins"]
    assert data["roles"] == list(ROLES)
    practice,old,weights = panel.load()
    kernel = play.practice.bank.prior.kernels()[0]
    groups = {k:[] for k in ROLES}
    for room in data["rooms"]:
        i = room["i"]
        for speed in (0,1):
            agents = {k:panel.Agent("carry",practice,old) for k in groups}
            for j,drop in enumerate(room["drops"][:4]):
                p,config,clock = validation.world(room,speed,drop,"original")
                for key,actor in agents.items():
                    lens,moved = slide(room,p,key)
                    lib = study.library if key.startswith("original") else library
                    with patch.object(rig,"library",lib):
                        r,commands = study.play_one(actor,weights,key.endswith("frozen"),moved,kernel,
                                                     view(room,drop,lens),config,clock)
                        if key=="original":
                            original = commands,r["stance"],r["end"]
                        fixed = study.rescore(moved,kernel,config,*original)
                    groups[key].append(dict(r,i=i,j=j,speed=speed,fixed=fixed["score"]))
        print("overhang",i,{k:sum(r["score"]>=2 for r in rows) for k,rows in groups.items()},
              round(process_time()-t,2),flush=True)
    delivery.store(ROOT/"overhang.json.gz",dict(groups=groups,cpu=process_time()-t,
                                                 pins=delivery.pins({LOCK})))


if __name__=="__main__":
    for option in sys.argv[1:]:
        if option == "lock":
            manifest()
        elif option == "run":
            run()
        else:
            raise ValueError(option)
