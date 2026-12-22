"""Separate the inverse fit from evidence about when to use it across drops."""
from dataclasses import replace

import numpy as np


def transfer(memory,part):
    """For a new encounter only. Never mutate a saved memory."""
    if part not in ("fresh","carry","fit","confidence"):
        raise ValueError("Unknown transfer component")
    if memory is None or part=="fresh":
        return None
    if part=="carry":
        return memory
    if part=="fit":
        return replace(memory,evidence=np.zeros_like(memory.evidence),
                       count=np.zeros_like(memory.count))
    # The confidence control uses fresh table statistics and restores only
    # its own evidence accumulated on previous releases in this condition.
    return None


def confidence(learner,memory,part):
    if part=="confidence" and memory is not None:
        if learner.model.n or learner.history:
            raise ValueError("Restore confidence before the first exchange")
        learner.evidence[:] = memory.evidence
        learner.count[:] = memory.count
