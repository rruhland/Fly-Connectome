"""Post hoc diagnostic. Give the same two settled-angle stresses to the original support."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch


from . import support_span102_panel as validation
from .support_span102_panel import ROOT, play, panel, study, delivery, rig

PLAN = ROOT/"ANGLE.md"


def angle_only(room,drop,speed,role):
    p,config,clock = validation.world(room,speed,drop,role)
    p[128:131] = room["mode"]
    return p,config,clock


def run():
    t = process_time()
    history = json.loads(validation.LOCK.read_bytes())
    assert delivery.pins(map(Path,history["pins"]))==history["pins"]
    practice,old,weights = panel.load()
    kernel = play.practice.bank.prior.kernels()[0]
    groups = {k:[] for k in ("minus","plus")}
    with patch.object(rig,"library",study.library),patch.object(rig,"Attached",lambda view:view):
        for room in history["rooms"]:
            i = room["i"]
            for speed in (0,1):
                agents = {k:panel.Agent("carry",practice,old) for k in groups}
                for j,drop in enumerate(room["drops"]):
                    for key,actor in agents.items():
                        p,config,clock = angle_only(room,drop,speed,key)
                        r,_ = study.play_one(actor,weights,False,p,kernel,
                                             validation.view(room,drop,"proxy"),config,clock)
                        groups[key].append(dict(r,i=i,j=j,speed=speed))
            if i%4==3:
                print("angle",i,{k:sum(r["score"]>=2 for r in rows) for k,rows in groups.items()},
                      round(process_time()-t,2),flush=True)
    delivery.store(ROOT/"angle.json.gz",dict(groups=groups,cpu=process_time()-t,
                   pins=delivery.pins({PLAN,validation.LOCK,Path(__file__)})))


if __name__=="__main__":
    run()
