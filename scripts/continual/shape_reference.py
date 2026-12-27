"""CL1758. Extra coupled references using the original and complete priors."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

from . import shape_trial as trial


LOCK = "582aa970e8877c15f67e31dbe23f799d9ca60bb3d79fa10617afe56871bb4ab7"
MODES = ("prior", "table")


def state(initial, mode):
    assert mode in MODES
    return trial.previous.state(initial, mode, trial.run.start(1)[0], trial.previous.learned())


def generate(mode):
    protocol = trial.ROOT / "REFERENCES.md"
    assert sha256(protocol.read_bytes()).hexdigest() == LOCK
    assert mode in MODES
    files = [*trial.sources(), Path(__file__), protocol]
    pins = trial.base.src.pins(files)
    with patch.multiple(trial, state=state, MODES=MODES):
        for i in range(12):
            trial.generate(i, mode, pins)


if __name__ == "__main__":
    generate(sys.argv[1])
