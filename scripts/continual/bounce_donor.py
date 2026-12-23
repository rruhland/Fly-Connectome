"""Offline matched-history interventions for the acknowledged joint inverse."""
from dataclasses import replace

import numpy as np


def unscored(memory):
    return replace(memory,evidence=np.zeros_like(memory.evidence),count=np.zeros_like(memory.count))


class Donor:
    """Only the reference arm may teach these counterfactual histories."""
    def __init__(self):
        self.older = self.single = self.rotated = None

    def alternatives(self,prior):
        result = dict(older=self.older,single=self.single,rotated=self.rotated,unscored=None)
        if prior is not None:
            if self.rotated is None or self.rotated.updates!=prior.updates:
                raise ValueError("Missing matched donor intervals")
            # Keep the actual confidence and endpoints. Change only the command
            # labels in historical RHS moments, never in the current drop.
            result["rotated"] = replace(prior,rhs=self.rotated.rhs)
            result["unscored"] = unscored(prior)
        return result

    def watch(self,learner,make):
        """Refit just this drop and rotate cumulative labels on identical input."""
        before = learner.export()
        single = make(None,False)
        rotated = make(self.rotated,True)
        observe,ack,reset = learner.observe,learner.acknowledge,learner.reset

        def sample(tick,q,reference,*,valid=None):
            for method in (observe,single.observe,rotated.observe):
                method(tick,q,reference,valid=valid)

        def issued(reference):
            for method in (ack,single.acknowledge,rotated.acknowledge):
                method(reference)

        def clear():
            for method in (reset,single.reset,rotated.reset):
                method()

        def finish():
            actual = learner.export()
            if (not np.array_equal(actual.gram,rotated.model.gram) or
                    not np.array_equal(actual.count,rotated.count) or
                    actual.updates-before.updates!=single.model.n):
                raise ValueError("Unmatched donor intervals")
            self.rotated = rotated.export()
            if single.model.n:
                self.older,self.single = before,single.export()

        learner.observe,learner.acknowledge,learner.reset = sample,issued,clear
        return finish
