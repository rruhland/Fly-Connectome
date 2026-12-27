"""CL1869. Supply CL1863's required fit before the ordinary-actor override."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys

from . import cycle_entry as study


@contextmanager
def configured():
    original = study.fresh.config
    inputs = study.inputs
    fit = study.governor.screen.weights()

    def config(i,mode,unused):
        return original(i,mode,fit)

    def source():
        return [*inputs(),Path(__file__)]

    with patch.object(study.fresh,"config",config),patch.object(study,"inputs",source):
        yield


if __name__=="__main__":
    with configured():
        if sys.argv[1:]==["score"]:
            from . import cycle_entry_score
            cycle_entry_score.main()
        else:
            study.generate()
