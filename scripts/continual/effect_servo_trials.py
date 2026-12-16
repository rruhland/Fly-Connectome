"""CL320. Reuse the CL310 native runner and provide the optical calibration."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import continual_arrival_trials as runner, effect_servo as actor,signed_gap as calibration
from .continual_arrival_trials import base,motor,digest,_read,_write

ROOT = Path('artifacts/cl320_effect_servo')


def dependencies():
    return {Path(runner.__file__),Path(__file__),Path(actor.prior.__file__),calibration.DATA}


def run(slot):
    with np.load(calibration.DATA) as z:
        shift = z['shift']

    def save(path,data):
        data['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in dependencies()})
        _write(path,data)

    def decisions(*args):
        return actor.commands(*args,shift)

    with (patch.object(runner,'ROOT',ROOT),patch.object(runner,'actor',actor),
          patch.object(actor,'decisions',decisions,create=True),patch.object(runner,'_write',save)):
        runner.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
