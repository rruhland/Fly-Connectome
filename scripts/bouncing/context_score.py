"""Control 15. Compare pooled, aligned and swapped evidence before each command."""
import argparse
from pathlib import Path

from scripts.continual.bounce_context import MoveEvidence
from . import fault_score as study
from .fault_repeat import Challenge

ROOT = Path("artifacts/real_bouncing/control15")
PANELS = dict(dev=(473,{}),standard=(14701,{}),loaded=(14801,study.BASE["load"][1]),
              mixed=(14901,study.BASE["mixed"][1]))
ROLES = dict(last="sense_last",frozen="sense_last_frozen",short="short",
             split="split",swapped="swapped",cold="cold")


class Context(study.Evaluate):
    def __init__(self,session,views,model,role,start):
        base = {"short":"sense_last","split":"sense_last","swapped":"sense_last",
                "cold":"sense_last_cold"}.get(role,role)
        super().__init__(session,views,model,base,start)
        if role!=base:
            learner = self.drop.learner
            learner.selector = MoveEvidence(learner.horizons,"split" if role=="cold" else role)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",nargs="+",choices=PANELS)
    args = parser.parse_args()
    model = study.bench.CL694()
    study.report([row for panel in args.panels for row in study.run(panel,model,
        panels=PANELS,roles=ROLES,disturbance=Challenge,factory=Context,root=ROOT)],ROLES)
