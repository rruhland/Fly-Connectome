"""Body 13 evaluator only. Reissue archived demo targets and measure descent."""
import argparse
from contextlib import closing
import json

import numpy as np

from .impact_capture import CACHE, PANELS, REPEAT, study
from .profile_score import Profile


def replay(world,model,settings,seed,rows):
    world.reset(seed)
    drive = Profile(world.arena.joints[:5],model.bank.stride)
    def offset():
        return world.arena.ball[:3]-world.arena.paddle[:3]
    before = offset()
    crossings = []
    done = False
    for i,row in enumerate(rows):
        if done or abs(row["sampled"]-i/30)>1.e-9:
            raise ValueError("Unexpected demo timing")
        if i<15:
            continue
        for _ in range(2):
            target = np.asarray(row["issued"][:5])
            u = drive.advance(target,settings.speed_raw,settings.acceleration)
            done = world.step(np.r_[u,0.])
            new = offset()
            if before[2]>.076>=new[2]:
                a = (before[2]-.076)/(before[2]-new[2])
                t = .5+(world.ticks-1+a)/60
                xy = before[:2]+a*(new-before)[:2]
                crossings.append((float(t),xy.tolist()))
            before = new
            if done:
                break
    events = world.record()["events"]
    hits = {e["index"]:e["time"]+.5 for e in events if e["kind"]=="contact"}
    scored = [[hits[e["index"]],e["rise"]] for e in events if e["kind"]=="bounce"]
    labels = []
    for t,_ in scored:
        stop = min((h for h in hits.values() if h>t),default=float("inf"))
        result = next(([s,p] for s,p in crossings if t<s<stop),None)
        if result:
            labels.append([t,result])
    return scored,labels


def collect(panel,model,settings,*,repeat=False,root=CACHE):
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    params = study.bench.PANELS["lag"][1] if panel=="lag" else study.PANELS[panel][1]
    first = (REPEAT if repeat else PANELS)[panel]
    destination = root/"return_truth"
    destination.mkdir(exist_ok=True)
    with closing(WristWorld(physics=params)) as world:
        for seed in range(first,first+(4 if panel=="dev" else 6)):
            for role in (("fresh",) if panel=="dev" else ("fresh","carry")):
                name = f"{role}-{seed}.json"
                data = json.loads((root/"public"/name).read_bytes())
                scored,labels = replay(world,model,settings,seed,data["exchanges"])
                if scored!=json.loads((root/"evaluator"/name).read_bytes()):
                    raise ValueError(f"Reissue diverged for {name}")
                (destination/name).write_text(json.dumps(labels,allow_nan=False),encoding="utf8")
                print(name,len(scored),len(labels),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=(*PANELS,"repeat"))
    args = parser.parse_args()
    model = study.bench.CL694()
    _,_,settings = study.bench.fake()
    for name in args.panels:
        if name=="repeat":
            for panel in REPEAT:
                collect(panel,model,settings,repeat=True)
        else:
            collect(name,model,settings)
