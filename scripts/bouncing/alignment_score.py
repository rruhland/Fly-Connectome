"""Control 19. Does matching motor update inputs to issued exchanges help?"""
import argparse
from pathlib import Path

from scripts.continual.bounce_alignment import Alignment
from .transfer_score import factory_for, report, run, study

ROOT = Path("artifacts/real_bouncing/control19")
PANELS = dict(mixed=14001,nominal=15601,load=15701,switch=15801)
ROLES = ("fresh","carry","send","aligned","frozen")


def make(bench,role,memory,traces):
    mode = role if role in ("aligned","send") else "audit"
    base = role if mode=="audit" else "carry"
    build = factory_for(bench,base,memory,traces)
    def factory(*args):
        trial = build(*args)
        if role!="frozen":
            trial.alignment = Alignment(trial.drop.learner,trial.drop.policy.motor.__self__,mode)
        return trial
    return factory


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=PANELS)
    model = study.bench.CL694()
    report([row for panel in parser.parse_args().panels for row in run(panel,model,panels=PANELS,
            roles=ROLES,root=ROOT,make=make)])
