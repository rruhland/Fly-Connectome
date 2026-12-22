"""Audit motor transfer from a verified PAN or SWEEP log, without a motor bus."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_recall import Recall
from .encounter import Encounter
from .practice import CL694, replay


class Audit:
    def __init__(self,model):
        self.model = model
        self.learner = None

    def __call__(self,trial):
        if trial.drop.role not in ("pan","sweep"):
            raise ValueError("Expected PAN or SWEEP practice")
        row = trial.last_feedback
        if row is None:
            return
        actual = trial.drop.learner
        if self.learner is None:
            full = Encounter(self.model,trial.home,"pan",memory=trial.initial_memory)
            fresh = Encounter(self.model,trial.home,"pan")
            self.learner = Recall(full.learner,fresh.learner)
            self.initial = full.learner.model.n
        else:
            # Replay checks continuity against the preceding issued target.
            # Commit the saved action before revealing the next endpoint.
            self.learner.acknowledge(actual.expected)
        self.learner.observe(actual.tick,row["q"],row["ref"])
        self.actual = actual

    def result(self):
        if self.learner is None:
            return None
        full = self.learner.export()
        for k,value in vars(self.actual.export()).items():
            np.testing.assert_array_equal(value,getattr(full,k))
        if self.learner.count.sum()!=full.updates-self.initial:
            raise ValueError("Incomplete pair accounting")
        return dict(starting_updates=self.initial,total_updates=full.updates,**self.learner.errors())


def audit(model,path):
    shadow = Audit(model)
    checked = replay(model,path,audit=shadow)
    return dict(demo=checked["demo"],role=checked["role"],exchanges=checked["verified"],
                comparison=shadow.result())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths",nargs="+",type=Path)
    args = parser.parse_args()
    model = CL694()
    for path in args.paths:
        print(json.dumps(audit(model,path),allow_nan=False))
