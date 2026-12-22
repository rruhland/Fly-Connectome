"""Read-only evidence from verified practice replay, grouped by preceding command."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_alignment import Alignment
from scripts.continual.bounce_compete import Competitive
from scripts.continual.bounce_context import MoveEvidence
from .practice import CL694, replay


class Report:
    def __init__(self,*,alignment=False):
        self.groups = None
        self.alignment = alignment

    def __call__(self,trial):
        learner = trial.drop.learner
        if not isinstance(learner,Competitive):
            raise ValueError("Expected a competitive inverse trial")
        if self.groups is None:
            self.groups = MoveEvidence(learner.horizons,"split")
            # The first replay callback precedes any completed motor pair.
            # Restored evidence must not be credited to this drop's first step.
            self.previous = learner.evidence.copy()
            if self.alignment:
                self.audit = Alignment(learner,trial.drop.policy.motor.__self__)
        n = len(learner.history)
        if n:
            starts = np.stack(list(reversed(learner.history)))
            delta = learner.evidence-self.previous
            self.groups.update(starts[:,4],delta[:n],learner.pairs.any(axis=1))
            self.previous = learner.evidence.copy()

    def summary(self):
        result = {}
        for key,lo,hi in (("33-233ms",0,7),("267-400ms",7,12),("433-733ms",12,22)):
            bucket = {}
            for i,label in enumerate(("after_hold","after_motion")):
                n = int(self.groups.count[i,lo:hi].sum())
                total = self.groups.evidence[i,lo:hi].sum()
                bucket[label] = dict(n=n,advantage=round(float(total/n),5) if n else None)
            result[key] = bucket
        return result


def analyze(model,path):
    report = Report(alignment=True)
    checked = replay(model,path,audit=report)
    return dict(demo=checked["demo"],role=checked["role"],exchanges=checked["verified"],
                updates=checked["updates"],evidence=report.summary(),readouts=report.audit.summary())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records",type=Path,nargs="+")
    files = parser.parse_args().records
    model = CL694()
    for file in files:
        print(json.dumps(analyze(model,file),allow_nan=False,indent=2))
