"""Body 13. Collect changed-physics sequences with two independent motor histories."""
import argparse
from contextlib import closing
import json

from .impact_capture import CACHE, study
from .return_truth import replay

ORDERS = dict(a=(17501,("nominal","mixed","load","nominal")),
              b=(17601,("load","lag","nominal","load")),
              c=(17701,("mixed","nominal","lag","mixed")))


def collect(key,model,settings,root=CACHE):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    bench = study.bench
    first,order = ORDERS[key]
    memory = None
    for block,regime in enumerate(order):
        parameters = bench.PANELS["lag"][1] if regime=="lag" else study.PANELS[regime][1]
        with closing(WristWorld(physics=parameters)) as world:
            bench.move_cameras(physics,world)
            policy,_ = bench.build(model,bench.encoder(world),"reset")
            rig = bench.register(world,policy.motor.__self__.player.arm)
            for j in range(block*2,block*2+2):
                seed = first+j
                degrees = ((3,7),(-2,-6),(1,-9),(-3,8))[j%4]
                for role in ("fresh","carry"):
                    def factory(*args):
                        return bench.Attempt(*args,memory=memory if role=="carry" else None)
                    trials = []
                    with study.change_view(world,physics,degrees):
                        result = bench.play(world,model,rig,seed,"pan",(1,-1)[j%2],
                                            audit=trials.append,factory=factory)
                    trial = trials[0]
                    if role=="carry":
                        memory = trial.drop.learner.export()
                    rows = [{k:r[k] for k in ("sampled","ack","q","ref","issued","late")}
                            for r in trial.session.log]
                    times = {r["sampled"] for r in rows}
                    data = dict(roll=trial.views.roll,exchanges=rows,home=trial.home.tolist(),
                                active=trial.active,samples=[r for r in trial.samples if r["sampled"] in times])
                    events = world.record()["events"]
                    times = {e["index"]:e["time"]+.5 for e in events if e["kind"]=="contact"}
                    reference = [[times[e["index"]],e["rise"]] for e in events if e["kind"]=="bounce"]
                    scored,labels = replay(world,model,settings,seed,rows)
                    assert reference==scored and result["score"]==len(scored)
                    for folder,payload in (("public",data),("evaluator",scored),("return_truth",labels)):
                        path = root/folder/f"{role}-{seed}.json"
                        path.parent.mkdir(parents=True,exist_ok=True)
                        path.write_text(json.dumps(payload,allow_nan=False),encoding="utf8")
                    print(seed,regime,role,len(scored),len(labels),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences",nargs="+",choices=ORDERS)
    args = parser.parse_args()
    model = study.bench.CL694()
    _,_,settings = study.bench.fake()
    for key in args.sequences:
        collect(key,model,settings)
