"""Evaluate lateral effects after complete Control 21 trials. No labels enter play."""
import argparse
import json

import numpy as np

from .center_score import ROOT, SCREEN, run, study
from .return_truth import replay


def audit_panel(panel,model):
    _,_,settings = study.bench.fake()
    archived = {}
    def audit(world,policy,seed,role,trial,result):
        log = trial.session.log
        events,crossings = replay(world,policy,settings,seed,log)
        assert [h for _,h in events]==result["rises"]
        turns = [] if role=="fresh" else [dict(contact=t.contact,start=t.start,cue=t.cue.tolist())
                                          for t in trial.steering.turns if np.any(t.cue)]
        archived.setdefault(seed,{})[role] = dict(turns=turns,crossings=crossings,
            first_change=result["first_change"],rises=result["score"])
    run(panel,model,audit=audit)
    destination = ROOT/"audit"
    destination.mkdir(exist_ok=True)
    (destination/f"{panel}.json").write_bytes((json.dumps(archived,indent=2,allow_nan=False)+"\n").encode())
    return archived


def report(archived):
    for seed,roles in archived.items():
        for role,entry in roles.items():
            xy = [np.linalg.norm(p)*1000 for _,(_,p) in entry["crossings"]]
            print(seed,role,len(xy),round(float(np.mean(xy)),2),round(max(xy),2))
        turns = roles["online"]["turns"]
        if not turns:
            continue
        turn = turns[0]
        when = turn["contact"]
        cue = np.asarray(turn["cue"])
        effects = []
        for role,entry in roles.items():
            nearest = min(entry["crossings"],key=lambda x:abs(x[0]-when),default=None)
            if nearest is None or abs(nearest[0]-when)>.045:
                effects.append(None)
            else:
                v = np.array(nearest[1][1])*1000
                effects.append([round(float(np.linalg.norm(v)),2),round(float(v@cue/np.linalg.norm(cue)),2)])
        print("first intervention",seed,round(when,3),effects)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=SCREEN)
    args = parser.parse_args()
    model = study.bench.CL694()
    for panel in args.panels:
        report(audit_panel(panel,model))
