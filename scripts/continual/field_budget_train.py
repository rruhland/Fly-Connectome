"""CL1975. Matched direct practice, reconstruction and motion costs."""
from contextlib import contextmanager
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch

import numpy as np
from . import field_budget as model, field_rates_score as audit
from .field_rates_score import c,d,train,motor

ROOT = Path("artifacts/cl1975_field_budget")
PLAN = ROOT/"PROTOCOL.md"
SEED = 197501
GROUPS = tuple(model.GROUPS)


@contextmanager
def use(group):
    budget = model.bounds(group)
    def change(*args):
        return model.move(*args,budget)
    with patch.object(motor,"rates",change):
        yield


def path(group):
    return ROOT/f"{group}.npz"


def practice(group):
    assert group in GROUPS
    w0 = np.load(audit.MOTORS["desk"])["weights"]
    with use(group):
        fit = train.train(SEED,"desk",180,count=24,steps=42,start_from=w0,size=24)
    with path(group).open("xb") as f:
        np.savez_compressed(f,**fit)


if __name__=="__main__":
    for arg in sys.argv[1:] or GROUPS:
        practice(arg)
