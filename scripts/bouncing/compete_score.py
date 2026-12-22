"""Control 10. Does body learning earn transfer to a subsequent drop?"""
import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_compete import Competitive
from .control_score import PANELS, build, panel_scores
from .learner import CL694
from .profile_score import play
from .rig_score import survey
from .survey_score import move_cameras
from .wrist_score import encoder

ROOT = Path("artifacts/real_bouncing/control10")
SEEDS = dict(dev=468, nominal=12001, load=12101, lag=12201)
ROLES = ("reset","cold","frozen","issued","compete","carry","rotated")


def run(panel,model):
    from scripts.experimental import tt1060_bounce_world as physics
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    rows = []
    memories = {}
    with closing(WristWorld(physics=PANELS[panel][1])) as world:
        move_cameras(physics,world)
        data = survey(world)
        policy,_ = build(model,encoder(world),"reset")
        arm = policy.motor.__self__.player.arm
        rig = data.refine(arm,data.fit(arm))
        if panel=="dev":
            past = json.loads((ROOT.parent/"control09/nominal.json").read_text())
            check = past["rows"][0]
            actual = play(world,model,arm,rig,check["seed"],"frozen",profile=(35,100))
            if actual != check["roles"]["frozen"]:
                raise AssertionError("Control 09 diverged")
        for i in range(SEEDS[panel], SEEDS[panel]+(2 if panel=="dev" else 4)):
            entries, actions = {}, {}
            for role in ROLES:
                extra = {}
                def audit(drop, log):
                    actions[role] = np.array([row["issued"][:5] for row in log])
                    learner = drop.learner
                    if isinstance(learner,Competitive):
                        extra["weights"] = learner.weights().round(4).tolist()
                        if role in ("carry","rotated"):
                            memories[role] = learner.export()
                result = play(world,model,arm,rig,i,role,profile=(35,100),
                              memory=memories.get(role),audit=audit)
                entries[role] = dict(result,**extra)
            for name,tape in actions.items():
                for reference in ("frozen","compete"):
                    base = actions[reference]
                    n = min(len(base),len(tape))
                    at = np.flatnonzero(np.any(abs(base[:n]-tape[:n])>1.e-9,axis=1))
                    entries[name]["first_change_vs_"+reference] = int(at[0]) if len(at) else None
            print(i,{k:v["score"] for k,v in entries.items()},flush=True)
            rows.append(dict(seed=i,roles=entries))
    report = dict(rows=rows,scores=panel_scores(rows))
    (ROOT/f"{panel}.json").write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=SEEDS)
    model = CL694()
    for panel in parser.parse_args().panels:
        run(panel,model)
