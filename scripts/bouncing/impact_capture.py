"""Body 11. Render once and separate numeric observations from evaluator output."""
import argparse
from contextlib import closing
import json
from pathlib import Path

from . import pan_score as study

CACHE = Path("runs/body11")
PANELS = {"dev":473,"nominal":15901,"load":16001,"mixed":16101}
REPEAT = {"nominal":16201,"load":16301,"mixed":16401,"lag":16501}


def collect(panel,model,root=CACHE,*,panels=PANELS):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    bench = study.bench
    roles = ("fresh",) if panel=="dev" else ("fresh","carry")
    params = bench.PANELS["lag"][1] if panel=="lag" else study.PANELS[panel][1]
    with closing(WristWorld(physics=params)) as world:
        bench.move_cameras(physics,world)
        policy,_ = bench.build(model,bench.encoder(world),"reset")
        rig = bench.register(world,policy.motor.__self__.player.arm)
        memory = None
        for j in range(4 if panel=="dev" else 6):
            seed = panels[panel]+j
            skew = (1,-1)[j%2]
            degrees = ((3,7),(-2,-6),(1,-9),(-3,8))[j%4]
            for role in roles:
                trials = []
                def factory(*args):
                    return bench.Attempt(*args,memory=memory if role=="carry" else None)
                with study.change_view(world,physics,degrees):
                    result = bench.play(world,model,rig,seed,"pan",skew,
                                        audit=trials.append,factory=factory)
                trial = trials[0]
                if role=="carry":
                    memory = trial.drop.learner.export()
                # The learner only gets the numeric public record below.
                rows = [{k:r[k] for k in ("sampled","ack","q","ref","issued","late")}
                        for r in trial.session.log]
                times = {r["sampled"] for r in rows}
                data = dict(roll=trial.views.roll,exchanges=rows,home=trial.home.tolist(),
                            active=trial.active,samples=[r for r in trial.samples if r["sampled"] in times])
                events = world.record()["events"]
                contact = {e["index"]:e["time"]+.5 for e in events if e["kind"]=="contact"}
                scored = [[contact[e["index"]],e["rise"]] for e in events if e["kind"]=="bounce"]
                assert len(scored)==result["score"]
                print(panel,seed,role,len(rows),len(scored),flush=True)
                for folder,payload in (("public",data),("evaluator",scored)):
                    path = root/folder/f"{role}-{seed}.json"
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_text(json.dumps(payload,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=(*PANELS,"repeat"))
    panels = parser.parse_args().panels
    table = study.bench.CL694()
    for panel in panels:
        if panel=="repeat":
            for name in REPEAT:
                collect(name,table,panels=REPEAT)
        else:
            collect(panel,table)
