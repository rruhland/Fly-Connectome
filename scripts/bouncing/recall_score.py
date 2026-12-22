"""Control 20. Recheck saved motion on every release before blending it in."""
import argparse
from pathlib import Path

from scripts.continual.bounce_compete import Competitive
from scripts.continual.bounce_recall import Recall
from .transfer_score import Trace, factory_for, report, run, study

ROOT = Path("artifacts/real_bouncing/control20")
PANELS = dict(mixed=14001,nominal=17201,load=17301,switch=17401)
ROLES = ("fresh","carry","recall","shift","frozen","cold","cl694")


def make(bench,role,memory,traces):
    if role not in ("recall","shift","cold"):
        return factory_for(bench,role,memory,traces)

    def factory(*args):
        # The alternate player supplies just a fresh table model. Neither
        # the simulator nor the bus is stepped for a second policy.
        cold = role=="cold"
        trial = bench.Attempt(*args,memory=None if cold else memory)
        other = bench.Attempt(*args)
        carry = Competitive(trial.drop.player,memory) if cold else trial.drop.learner
        fresh = Competitive(other.drop.player) if cold else other.drop.learner
        recall = Recall(carry,fresh,displaced=role=="shift")
        trial.drop.learner = recall
        # Transfer runner stores the carried fit trace and a separate readout.
        trial.alignment = recall
        traces.append(Trace(carry))
        return trial
    return factory


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=PANELS)
    args = parser.parse_args()
    model = study.bench.CL694()
    report([row for panel in args.panels for row in run(panel,model,panels=PANELS,
            roles=ROLES,root=ROOT,make=make)])
