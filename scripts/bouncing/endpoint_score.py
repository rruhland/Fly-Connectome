"""Control 23. Evaluate saved movement against measured goal errors."""
import argparse
from pathlib import Path

from scripts.continual.bounce_compete import Competitive
from scripts.continual.bounce_endpoint import Endpoint
from .transfer_score import Trace, factory_for, report, run, study

ROOT = Path("artifacts/real_bouncing/control23")
PANELS = dict(mixed=14001,nominal=19001,load=19101,switch=19201)
ROLES = ("fresh","carry","goal","reverse","frozen","cold","cl694")


def make(bench,role,memory,traces):
    if role in ("frozen","cl694"):
        return factory_for(bench,role,memory,traces)

    def factory(*args):
        # Even the fresh control maintains a passive saved fit to compare
        # on its own movements. Only the selected readout drives the bus.
        cold = role=="cold"
        trial = bench.Attempt(*args,memory=None if cold else memory)
        other = bench.Attempt(*args)
        carry = Competitive(trial.drop.player,memory) if cold else trial.drop.learner
        fresh = Competitive(other.drop.player) if cold else other.drop.learner
        motor = Endpoint(carry,fresh,trial.drop.policy.motor.__self__,"goal" if cold else role)
        trial.drop.learner = trial.alignment = motor
        traces.append(Trace(carry))
        return trial
    return factory


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=PANELS)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True)
    model = study.bench.CL694()
    report([row for panel in args.panels for row in run(panel,model,panels=PANELS,
            roles=ROLES,root=ROOT,make=make)])
