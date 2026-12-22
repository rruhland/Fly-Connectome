"""Control 12. The optional fixed-camera trigger exists only in this evaluator."""
import argparse
from contextlib import closing
import json
from pathlib import Path

from scripts.continual.bounce_release import Descent
from .attempt import Attempt
from .attempt_score import play,register
from .control_score import PANELS,build,panel_scores
from .learner import CL694
from .survey_score import move_cameras
from .wrist_score import encoder

ROOT = Path("artifacts/real_bouncing/control12")
SEEDS = dict(dev=473,nominal=12601,load=12701,lag=12801)


class Earlier(Attempt):
    def __init__(self,*args):
        super().__init__(*args)
        self.onset = Descent(self.views.fit.fixed,self.center)

    def release(self,t,point):
        super().release(t,point)
        mark = next(row["ball"] for row in self.data["table"] if row["stamp"]==t)
        if self.onset.observe(t,mark):
            self.active = self.session.last


def run(model,panel):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    rows = []
    with closing(WristWorld(physics=PANELS[panel][1])) as world:
        move_cameras(physics,world)
        policy,_ = build(model,encoder(world),"reset")
        rig = register(world,policy.motor.__self__.player.arm)
        for j in range(2 if panel=="dev" else 4):
            seed = SEEDS[panel]+j
            skew = (0,1)[j%2] if panel=="dev" else (1,-1)[j%2]
            roles = {}
            for name in ("standard","compete","reset","frozen","hold","cold"):
                role = "compete" if name=="standard" else name
                factory = Attempt if name=="standard" else Earlier
                roles[name] = play(world,model,rig,seed,role,skew,factory=factory)
            print(seed,roles["standard"]["trigger_ms"],roles["compete"]["trigger_ms"],
                  [r["score"] for r in roles.values()],flush=True)
            rows.append(dict(seed=seed,skew=skew,roles=roles))
    result = dict(rows=rows,scores=panel_scores(rows))
    (ROOT/f"{panel}.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=SEEDS)
    args = parser.parse_args()
    model = CL694()
    for name in args.panels:
        run(model,name)
